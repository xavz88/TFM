from __future__ import annotations

import json
import unittest
from datetime import date
from typing import Any
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from pydantic import SecretStr

from hotel_assistant.core.tool_registry import ToolExecutionError, tool_arguments_schema
from hotel_assistant.core.tools import build_tools
from hotel_assistant.reservations.availability import (
    AvailabilityArgs,
    ExtraBedPricing,
    check_room_availability,
    rate_kind,
)
from hotel_assistant.reservations.cloudbeds import CloudbedsClient
from tests.test_cloudbeds_client import FakeResponse

# More than 14 days before the 10 December test stays, so flexible rates are offered.
TODAY = date(2026, 11, 1)

AVAILABILITY_RESPONSE: dict[str, Any] = {
    "success": True,
    "data": [
        {
            "propertyID": "311025",
            "propertyCurrency": [
                {"currencyCode": "EUR", "currencySymbol": "€", "currencyPosition": "after"}
            ],
            "propertyRooms": [
                {
                    "roomTypeID": "1",
                    "roomTypeName": "Standard Double",
                    "roomTypeDescription": "Long marketing text",
                    "roomTypePhotos": [{"thumb": "t", "image": "i"}],
                    "maxGuests": 2,
                    "roomRate": 270,
                    "roomRateID": "R-1",
                    "ratePlanNamePrivate": "INTERNAL-PLAN",
                    "roomsAvailable": 2,
                    "roomRateDetailed": [
                        {"date": "2026-12-10", "rate": 135},
                        {"date": "2026-12-11", "rate": 135},
                    ],
                },
                {
                    "roomTypeID": "2",
                    "roomTypeName": "Junior Suite",
                    "maxGuests": 3,
                    "roomRate": 500,
                    "roomsAvailable": 0,
                },
                {
                    "roomTypeID": "3",
                    "roomTypeName": "Bungalow with Patio",
                    "maxGuests": 1,
                    "roomRate": 300,
                    "roomsAvailable": 1,
                },
            ],
        }
    ],
}


class FakeAvailabilityCloudbeds(CloudbedsClient):
    def __init__(self, records: list[dict[str, Any]]) -> None:
        super().__init__(None, None, None)
        self.records = records
        self.calls: list[tuple[date, date, int, int, int]] = []

    def get_available_room_types(
        self, start_date: date, end_date: date, *, adults: int, children: int = 0, rooms: int = 1
    ) -> list[dict[str, Any]]:
        self.calls.append((start_date, end_date, adults, children, rooms))
        return self.records


class MinimumStayCloudbeds(CloudbedsClient):
    """Returns nothing for stays shorter than a minimum (None: always sold out)."""

    def __init__(self, minimum_nights: int | None) -> None:
        super().__init__(None, None, None)
        self.minimum_nights = minimum_nights
        self.requested_nights: list[int] = []

    def get_available_room_types(
        self, start_date: date, end_date: date, *, adults: int, children: int = 0, rooms: int = 1
    ) -> list[dict[str, Any]]:
        nights = (end_date - start_date).days
        self.requested_nights.append(nights)
        if self.minimum_nights is None or nights < self.minimum_nights:
            return []
        return [
            {
                "propertyCurrency": [{"currencyCode": "EUR"}],
                "propertyRooms": [
                    {
                        "roomTypeName": "Standard Double",
                        "maxGuests": "2",
                        "roomsAvailable": 1,
                        "ratePlanNamePublic": "default",
                        "rateBasis": "base_rate",
                        "roomRate": 150.0 * nights,
                    }
                ],
            }
        ]


class CloudbedsAvailabilityRequestTests(unittest.TestCase):
    def test_get_available_room_types_sends_stay_query(self) -> None:
        client = CloudbedsClient("https://api.cloudbeds.com", SecretStr("api-key"), "311025")
        body = json.dumps(AVAILABILITY_RESPONSE).encode("utf-8")
        with patch(
            "hotel_assistant.reservations.cloudbeds.urlopen", return_value=FakeResponse(body)
        ) as open_url:
            records = client.get_available_room_types(
                date(2026, 12, 10), date(2026, 12, 12), adults=2, children=1, rooms=1
            )

        request = open_url.call_args.args[0]
        url = urlparse(request.full_url)
        query = {key: values[0] for key, values in parse_qs(url.query).items()}
        self.assertEqual(url.path, "/api/v1.3/getAvailableRoomTypes")
        self.assertEqual(request.get_method(), "GET")
        self.assertEqual(
            query,
            {
                "startDate": "2026-12-10",
                "endDate": "2026-12-12",
                "adults": "2",
                "children": "1",
                "rooms": "1",
                "detailedRates": "true",
                "pageSize": "100",
                "propertyIDs": "311025",
                "propertyID": "311025",
            },
        )
        self.assertEqual(records[0]["propertyID"], "311025")

    def test_failed_availability_request_is_a_tool_error(self) -> None:
        client = CloudbedsClient("https://api.cloudbeds.com", SecretStr("api-key"), None)
        body = b'{"success":false,"message":"Insufficient scope"}'
        with patch(
            "hotel_assistant.reservations.cloudbeds.urlopen", return_value=FakeResponse(body)
        ):
            with self.assertRaises(ToolExecutionError):
                client.get_available_room_types(date(2026, 12, 10), date(2026, 12, 12), adults=2)


def _room(
    name: str, available: int, nightly: float, rate_name: str = "Flexible", max_guests: int = 2
) -> dict[str, Any]:
    return {
        "roomTypeName": name,
        "maxGuests": max_guests,
        "roomsAvailable": available,
        "ratePlanNamePublic": rate_name,
        "roomRate": nightly * 2,
        "roomRateDetailed": [
            {"date": "2026-12-10", "rate": nightly},
            {"date": "2026-12-11", "rate": nightly},
        ],
    }


def _records(*rooms: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "propertyID": "311025",
            "propertyCurrency": [{"currencyCode": "EUR"}],
            "propertyRooms": list(rooms),
        }
    ]


def _without_labels(options: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{key: value for key, value in option.items() if key != "label"} for option in options]


PRICING = ExtraBedPricing(adult_per_night=50, child_per_night=25)
STAY = {"check_in": "2026-12-10", "check_out": "2026-12-12"}
FLEXIBLE_BREAKFAST = {"breakfast_included": True, "cancellation": "flexible"}


class RateKindTests(unittest.TestCase):
    def test_rate_name_tags_follow_the_official_document(self) -> None:
        cases = {
            "Flexible": (True, "flexible"),
            "default": (True, "flexible"),
            "Standard rate": (True, "flexible"),
            "": (True, "flexible"),
            "Flexible - Room Only": (False, "flexible"),
            "Rate without breakfast": (False, "flexible"),
            "Non-refundable": (True, "non-refundable"),
            "NON REFUNDABLE - ROOM ONLY": (False, "non-refundable"),
        }
        for name, expected in cases.items():
            with self.subTest(name=name):
                self.assertEqual(rate_kind(name), expected)


class CheckRoomAvailabilityTests(unittest.TestCase):
    def _check(
        self,
        cloudbeds: FakeAvailabilityCloudbeds,
        pricing: ExtraBedPricing | None = PRICING,
        **values: Any,
    ) -> dict[str, Any]:
        return check_room_availability(
            cloudbeds, AvailabilityArgs.model_validate(values), extra_beds=pricing, today=TODAY
        )

    def test_couple_gets_one_room_per_free_type_without_hidden_fields(self) -> None:
        cloudbeds = FakeAvailabilityCloudbeds(AVAILABILITY_RESPONSE["data"])
        result = self._check(cloudbeds, adults=2, **STAY)

        self.assertEqual(cloudbeds.calls, [(date(2026, 12, 10), date(2026, 12, 12), 2, 0, 1)])
        self.assertTrue(result["available"])
        self.assertEqual(result["nights"], 2)
        self.assertEqual(result["currency"], "EUR")
        self.assertNotIn("which one they prefer", result["instruction"])
        self.assertNotIn("assumed", result)
        self.assertEqual(
            _without_labels(result["options"]),
            [
                {
                    "strategy": "single_room",
                    "rooms": [{"room_type": "Standard Double", "count": 1}],
                    "rates": [{**FLEXIBLE_BREAKFAST, "total_price": 270.0}],
                }
            ],
        )
        serialized = json.dumps(result)
        for hidden in ("INTERNAL-PLAN", "Long marketing text", "image"):
            self.assertNotIn(hidden, serialized)

    def test_rate_plans_of_one_room_type_become_rates_with_breakfast_and_cancellation(
        self,
    ) -> None:
        cloudbeds = FakeAvailabilityCloudbeds(
            _records(
                _room("Standard Double", 2, 135, "Flexible"),
                _room("Standard Double", 2, 120, "Non-refundable - Room Only"),
                _room("Superior Double", 1, 160, "Flexible"),
            )
        )
        result = self._check(cloudbeds, adults=2, **STAY)

        self.assertEqual(
            _without_labels(result["options"])[0],
            {
                "strategy": "single_room",
                "rooms": [{"room_type": "Standard Double", "count": 1}],
                "rates": [
                    {"breakfast_included": False, "cancellation": "non-refundable",
                     "total_price": 240.0},
                    {**FLEXIBLE_BREAKFAST, "total_price": 270.0},
                ],
            },
        )
        self.assertEqual(result["options"][1]["rooms"][0]["room_type"], "Superior Double")
        self.assertNotIn("Room Only", json.dumps(result))

    def test_party_of_three_gets_two_rooms_or_one_room_with_extra_bed(self) -> None:
        cloudbeds = FakeAvailabilityCloudbeds(_records(_room("Standard Double", 2, 135)))
        result = self._check(cloudbeds, adults=2, children=1, **STAY)

        # A room costs the same for 1 or 2 guests: Cloudbeds is queried at standard occupancy.
        self.assertEqual(cloudbeds.calls[0][2:], (2, 0, 1))
        by_strategy = {option["strategy"]: option for option in result["options"]}
        self.assertEqual(set(by_strategy), {"separate_rooms", "rooms_with_extra_beds"})
        two_rooms = by_strategy["separate_rooms"]
        self.assertEqual(two_rooms["rooms"], [{"room_type": "Standard Double", "count": 2}])
        self.assertEqual(two_rooms["rates"], [{**FLEXIBLE_BREAKFAST, "total_price": 540.0}])
        extra_bed = by_strategy["rooms_with_extra_beds"]
        self.assertEqual(extra_bed["rooms"], [{"room_type": "Standard Double", "count": 1}])
        self.assertEqual(extra_bed["extra_beds"], {"adult": 0, "child": 1})
        self.assertEqual(extra_bed["extra_bed_supplement"], 50.0)  # 2 nights x 25
        self.assertEqual(
            extra_bed["rates"],
            [{**FLEXIBLE_BREAKFAST, "room_price": 270.0, "total_price": 320.0}],
        )
        self.assertIn("ask the guest which one they prefer", result["instruction"])

    def test_three_adults_with_one_free_room_only_get_the_extra_bed_option(self) -> None:
        cloudbeds = FakeAvailabilityCloudbeds(_records(_room("Standard Double", 1, 135)))
        result = self._check(cloudbeds, adults=3, **STAY)

        self.assertEqual(len(result["options"]), 1)
        option = result["options"][0]
        self.assertEqual(option["strategy"], "rooms_with_extra_beds")
        self.assertEqual(option["extra_beds"], {"adult": 1, "child": 0})
        self.assertEqual(option["rates"][0]["total_price"], 370.0)  # 270 + 2 nights x 50
        self.assertNotIn("which one they prefer", result["instruction"])

    def test_large_party_combines_cheapest_room_types_when_one_type_is_not_enough(self) -> None:
        cloudbeds = FakeAvailabilityCloudbeds(
            _records(
                _room("Standard Double", 1, 135),
                _room("Superior Double", 1, 160),
                _room("Junior Suite", 1, 240),
            )
        )
        result = self._check(cloudbeds, adults=5, **STAY)

        by_strategy = {option["strategy"]: option for option in result["options"]}
        separate = by_strategy["separate_rooms"]
        self.assertEqual(
            [room["room_type"] for room in separate["rooms"]],
            ["Standard Double", "Superior Double", "Junior Suite"],
        )
        self.assertEqual(separate["rates"][0]["total_price"], 1070.0)
        extra = by_strategy["rooms_with_extra_beds"]
        self.assertEqual(
            [room["room_type"] for room in extra["rooms"]], ["Standard Double", "Superior Double"]
        )
        self.assertEqual(extra["extra_beds"], {"adult": 1, "child": 0})
        self.assertEqual(extra["rates"][0]["total_price"], 690.0)  # 270 + 320 + 2 x 50

    def test_combined_option_only_offers_rates_every_room_has(self) -> None:
        cloudbeds = FakeAvailabilityCloudbeds(
            _records(
                _room("Standard Double", 1, 135, "Flexible"),
                _room("Standard Double", 1, 120, "Non-refundable"),
                _room("Superior Double", 1, 160, "Flexible"),
            )
        )
        result = self._check(cloudbeds, pricing=None, adults=4, **STAY)

        self.assertEqual(len(result["options"]), 1)
        self.assertEqual(
            result["options"][0]["rates"], [{**FLEXIBLE_BREAKFAST, "total_price": 590.0}]
        )

    def test_without_extra_bed_pricing_only_separate_rooms_are_offered(self) -> None:
        cloudbeds = FakeAvailabilityCloudbeds(_records(_room("Standard Double", 2, 135)))
        result = self._check(cloudbeds, pricing=None, adults=3, **STAY)

        self.assertEqual([option["strategy"] for option in result["options"]], ["separate_rooms"])

    def test_arrival_within_14_days_offers_only_non_refundable_rates(self) -> None:
        cloudbeds = FakeAvailabilityCloudbeds(
            _records(
                _room("Standard Double", 1, 135, "Flexible"),
                _room("Standard Double", 1, 120, "Non-refundable"),
                _room("Superior Double", 1, 160, "Flexible"),
            )
        )
        thirteen_days = check_room_availability(
            cloudbeds,
            AvailabilityArgs.model_validate({"adults": 2, **STAY}),
            today=date(2026, 11, 27),
        )
        fourteen_days = check_room_availability(
            cloudbeds,
            AvailabilityArgs.model_validate({"adults": 2, **STAY}),
            today=date(2026, 11, 26),
        )

        # Superior has only a flexible rate, so it is not offered 13 days before arrival.
        self.assertEqual(
            _without_labels(thirteen_days["options"]),
            [
                {
                    "strategy": "single_room",
                    "rooms": [{"room_type": "Standard Double", "count": 1}],
                    "rates": [
                        {"breakfast_included": True, "cancellation": "non-refundable",
                         "total_price": 240.0}
                    ],
                }
            ],
        )
        self.assertIn("only non-refundable rates", thirteen_days["rates_note"])
        self.assertEqual(len(fourteen_days["options"]), 2)
        self.assertNotIn("rates_note", fourteen_days)

    def test_extra_bed_rates_show_room_price_and_total_with_supplement(self) -> None:
        one_night = _room("Superior Double", 1, 124.1, "Non-refundable - Room only")
        one_night["roomRate"] = 124.1
        one_night["roomRateDetailed"] = [{"date": "2026-11-28", "rate": 124.1}]
        cloudbeds = FakeAvailabilityCloudbeds(_records(one_night))
        result = check_room_availability(
            cloudbeds,
            AvailabilityArgs.model_validate({"adults": 3, "check_in": "2026-11-28"}),
            extra_beds=PRICING,
            today=date(2026, 11, 28),
        )

        option = result["options"][0]
        self.assertEqual(option["extra_bed_supplement"], 50.0)
        self.assertEqual(
            option["label"],
            "1 Superior Double with extra bed: 1 for an adult (€50.00/night); prices include "
            "the extra-bed supplement",
        )
        # Rendered in code with the currency, so the model only copies it.
        self.assertEqual(
            result["options_text"],
            "1 Superior Double with extra bed: 1 for an adult (€50.00/night); prices include "
            "the extra-bed supplement:\n- Room only, non-refundable: €174.10",
        )
        self.assertIn("Include options_text exactly", result["instruction"])
        self.assertIn("already include the extra-bed supplement", result["instruction"])
        self.assertIn("only non-refundable rates", result["instruction"])
        self.assertEqual(
            option["rates"],
            [
                {"breakfast_included": False, "cancellation": "non-refundable",
                 "room_price": 124.1, "total_price": 174.1}
            ],
        )

    def test_no_dates_and_no_guest_count_means_tonight_for_two_adults(self) -> None:
        cloudbeds = FakeAvailabilityCloudbeds(
            _records(_room("Standard Double", 1, 135, "Non-refundable"))
        )
        result = self._check(cloudbeds)

        self.assertEqual(cloudbeds.calls, [(TODAY, date(2026, 11, 2), 2, 0, 1)])
        self.assertEqual(result["nights"], 1)
        self.assertEqual(result["adults"], 2)
        self.assertIn("tonight", result["assumed"])
        self.assertIn("2 adults", result["assumed"])

    def test_only_arrival_date_means_one_night(self) -> None:
        cloudbeds = FakeAvailabilityCloudbeds(_records(_room("Standard Double", 1, 135)))
        result = self._check(cloudbeds, adults=2, check_in="2026-12-10")

        self.assertEqual(cloudbeds.calls[0][:2], (date(2026, 12, 10), date(2026, 12, 11)))
        self.assertEqual(result["assumed"], "no departure date was given, so this is for one night")

    def test_no_qualifying_room_reports_unavailable(self) -> None:
        cloudbeds = FakeAvailabilityCloudbeds(_records(_room("Standard Double", 1, 135)))
        result = self._check(cloudbeds, adults=4, **STAY)

        self.assertFalse(result["available"])
        self.assertEqual(result["options"], [])

    def test_invalid_stays_are_rejected_without_calling_cloudbeds(self) -> None:
        cloudbeds = FakeAvailabilityCloudbeds([])
        invalid = [
            {"check_in": "2026-10-20", "check_out": "2026-10-22", "adults": 2},
            {"check_in": "2026-12-12", "check_out": "2026-12-12", "adults": 2},
            {"check_in": "2026-12-01", "check_out": "2027-01-15", "adults": 2},
        ]
        for values in invalid:
            with self.subTest(values=values), self.assertRaises(ToolExecutionError):
                self._check(cloudbeds, **values)
        self.assertEqual(cloudbeds.calls, [])

    def test_booking_engine_url_is_returned_when_configured(self) -> None:
        cloudbeds = FakeAvailabilityCloudbeds(_records(_room("Standard Double", 1, 135)))
        url = "https://www.savallvalldemossa.es/bookings"
        with_url = check_room_availability(
            cloudbeds,
            AvailabilityArgs.model_validate({"adults": 2, **STAY}),
            booking_url=url,
            today=TODAY,
        )
        without_url = self._check(cloudbeds, adults=2, **STAY)

        self.assertEqual(with_url["booking_url"], url)
        self.assertNotIn("booking_url", without_url)

    def test_default_base_rate_is_flexible_with_breakfast(self) -> None:
        base = _room("Standard Double", 3, 189, "default")
        base["rateBasis"] = "base_rate"
        cloudbeds = FakeAvailabilityCloudbeds(
            _records(base, _room("Standard Double", 3, 138, "Non-refundable - Room only"))
        )
        result = self._check(cloudbeds, adults=2, **STAY)

        self.assertEqual(
            result["options"][0]["rates"],
            [
                {"breakfast_included": False, "cancellation": "non-refundable",
                 "total_price": 276.0},
                {**FLEXIBLE_BREAKFAST, "total_price": 378.0},
            ],
        )

    def test_empty_short_stay_reports_the_minimum_stay_with_its_options(self) -> None:
        cloudbeds = MinimumStayCloudbeds(minimum_nights=3)
        result = self._check(cloudbeds, adults=2, check_in="2027-05-18", check_out="2027-05-20")

        # Requested 2 nights, then the 7-night probe, then 3 nights.
        self.assertEqual(cloudbeds.requested_nights, [2, 7, 3])
        self.assertFalse(result["available"])
        self.assertEqual(result["options"], [])
        minimum = result["minimum_stay"]
        self.assertEqual(minimum["nights"], 3)
        self.assertEqual(minimum["check_out"], "2027-05-21")
        self.assertEqual(minimum["options"][0]["rates"][0]["total_price"], 3 * 150.0)
        self.assertNotIn("currency", minimum)
        self.assertEqual(result["currency"], "EUR")
        self.assertIn("minimum stay of 3 nights", result["instruction"])

    def test_sold_out_dates_cost_only_one_extra_probe(self) -> None:
        cloudbeds = MinimumStayCloudbeds(minimum_nights=None)
        result = self._check(cloudbeds, adults=2, check_in="2027-05-18", check_out="2027-05-20")

        self.assertEqual(cloudbeds.requested_nights, [2, 7])
        self.assertFalse(result["available"])
        self.assertNotIn("minimum_stay", result)

    def test_tool_is_registered_without_identity_arguments(self) -> None:
        cloudbeds = FakeAvailabilityCloudbeds(_records(_room("Standard Double", 2, 135)))
        with patch("hotel_assistant.core.tools.IdentityService"), patch(
            "hotel_assistant.core.tools.ExtraService"
        ):
            tools = build_tools(
                database=None,  # type: ignore[arg-type]
                session_id="s1",
                sender_phone="+34000000000",
                current_message="Any room from 10 to 12 December for 3 adults?",
                cloudbeds=cloudbeds,
                retriever=None,
                extra_bed_pricing=PRICING,
            )
        tool = tools["check_room_availability"]
        properties = tool_arguments_schema(tool)["properties"]
        self.assertEqual(set(properties), {"check_in", "check_out", "adults", "children"})
        result = tool.invoke({"check_in": "2030-12-10", "check_out": "2030-12-12", "adults": 3})
        self.assertIn(
            "rooms_with_extra_beds", {option["strategy"] for option in result["options"]}
        )


if __name__ == "__main__":
    unittest.main()
