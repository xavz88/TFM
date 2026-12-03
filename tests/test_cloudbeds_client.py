from __future__ import annotations

import json
import unittest
from typing import Self
from unittest.mock import patch

from pydantic import SecretStr

from hotel_assistant.core.tool_registry import ToolExecutionError
from hotel_assistant.reservations.cloudbeds import CloudbedsClient


class FakeResponse:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.body


class CloudbedsClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = CloudbedsClient(
            "https://api.cloudbeds.com",
            SecretStr("api-key"),
            None,
        )

    def test_post_item_uses_v1_form_request_without_payment_fields(self) -> None:
        response = FakeResponse(b'{"success":true,"data":{"soldProductID":"S1"}}')
        with patch("hotel_assistant.reservations.cloudbeds.urlopen", return_value=response) as open_url:
            result = self.client.add_item("R1", "1051504", 2)

        request = open_url.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.cloudbeds.com/api/v1.3/postItem")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(
            request.get_header("Content-type"), "application/x-www-form-urlencoded"
        )
        self.assertEqual(request.get_header("X-api-key"), "api-key")
        self.assertIsNone(request.get_header("Authorization"))
        self.assertEqual(request.data, b"reservationID=R1&itemID=1051504&itemQuantity=2")
        self.assertNotIn(b"itemPaid", request.data)
        self.assertNotIn(b"payments", request.data)
        self.assertTrue(result["success"])

    def test_catalog_uses_v1_get_items(self) -> None:
        response = FakeResponse(
            b'{"success":true,"data":[{"itemID":"1051504","name":"RED WINE","price":20}]}'
        )
        with patch("hotel_assistant.reservations.cloudbeds.urlopen", return_value=response) as open_url:
            items = self.client.list_items()

        self.assertEqual(
            open_url.call_args.args[0].full_url,
            "https://api.cloudbeds.com/api/v1.3/getItems",
        )
        self.assertEqual(items, [{"itemID": "1051504", "name": "RED WINE", "price": 20}])

    def test_reservation_note_posts_form_encoded_v1_request(self) -> None:
        response = FakeResponse(b'{"success":true}')
        with patch("hotel_assistant.reservations.cloudbeds.urlopen", return_value=response) as open_url:
            result = self.client.add_reservation_note("R1", "[WhatsApp extra request] 1 wine")

        request = open_url.call_args.args[0]
        self.assertEqual(
            request.full_url, "https://api.cloudbeds.com/api/v1.3/postReservationNote"
        )
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(
            request.get_header("Content-type"), "application/x-www-form-urlencoded"
        )
        self.assertEqual(request.get_header("X-api-key"), "api-key")
        self.assertEqual(
            request.data,
            b"reservationID=R1&reservationNote=%5BWhatsApp+extra+request%5D+1+wine",
        )
        self.assertTrue(result["success"])

    def test_v1_request_uses_api_key_without_property(self) -> None:
        response = FakeResponse(b'{"data":{"reservationID":"R1"}}')
        with patch("hotel_assistant.reservations.cloudbeds.urlopen", return_value=response) as open_url:
            self.client.get_reservation("R1")

        request = open_url.call_args.args[0]
        self.assertEqual(request.get_header("X-api-key"), "api-key")
        self.assertIsNone(request.get_header("Authorization"))
        self.assertNotIn("propertyID=", request.full_url)

    def test_rate_details_uses_reservation_id_and_returns_matching_record(self) -> None:
        response = FakeResponse(
            b'{"success":true,"data":[{"reservationID":"R1","mealPlans":"Breakfast Included",'
            b'"rooms":[{"ratePlanName":"Flexible Breakfast","detailedRoomRates":{"2026-12-01":125}}]}]}'
        )
        with patch("hotel_assistant.reservations.cloudbeds.urlopen", return_value=response) as open_url:
            details = self.client.get_reservation_rate_details("R1")

        request = open_url.call_args.args[0]
        self.assertEqual(
            request.full_url,
            "https://api.cloudbeds.com/api/v1.3/getReservationsWithRateDetails?reservationID=R1",
        )
        self.assertEqual(details["mealPlans"], "Breakfast Included")
        self.assertEqual(details["rooms"][0]["ratePlanName"], "Flexible Breakfast")

    def test_rate_details_rejects_missing_reservation_record(self) -> None:
        response = FakeResponse(b'{"success":true,"data":[]}')
        with (
            patch("hotel_assistant.reservations.cloudbeds.urlopen", return_value=response),
            self.assertRaisesRegex(ToolExecutionError, "no rate details"),
        ):
            self.client.get_reservation_rate_details("R1")

    def test_optional_property_id_is_sent_when_configured(self) -> None:
        client = CloudbedsClient(None, SecretStr("api-key"), "123")
        response = FakeResponse(b'{"success":true}')
        with patch("hotel_assistant.reservations.cloudbeds.urlopen", return_value=response) as open_url:
            client.add_item("R1", "I1", 1)

        self.assertEqual(open_url.call_args.args[0].get_header("X-property-id"), "123")

    def test_missing_api_key_fails_before_network_request(self) -> None:
        client = CloudbedsClient(None, None, None)
        with (
            patch("hotel_assistant.reservations.cloudbeds.urlopen") as open_url,
            self.assertRaisesRegex(ToolExecutionError, "API key"),
        ):
            client.get_reservation("R1")
        open_url.assert_not_called()

    def test_provider_http_failure_becomes_safe_domain_error(self) -> None:
        from urllib.error import URLError

        with (
            patch(
                "hotel_assistant.reservations.cloudbeds.urlopen",
                side_effect=URLError("private network detail"),
            ),
            self.assertRaisesRegex(ToolExecutionError, "temporarily unavailable"),
        ):
            self.client.get_reservation("R1")

    def test_verify_reservation_identity_accepts_last_name_or_full_name(self) -> None:
        payload = json.dumps(
            {
                "data": {
                    "reservationID": "R1",
                    "guestID": "G1",
                    "guestList": {
                        "G1": {
                            "guestFirstName": "María",
                            "guestLastName": "García",
                            "guestEmail": "maria@example.com",
                        }
                    },
                }
            }
        ).encode("utf-8")
        with patch(
            "hotel_assistant.reservations.cloudbeds.urlopen",
            side_effect=lambda *_args, **_kwargs: FakeResponse(payload),
        ):
            self.assertTrue(
                self.client.verify_reservation_identity("R1", last_name="García", email=None)
            )
            self.assertTrue(
                self.client.verify_reservation_identity("R1", last_name="garcia", email=None)
            )
            self.assertTrue(
                self.client.verify_reservation_identity("R1", last_name="María García", email=None)
            )
            self.assertFalse(
                self.client.verify_reservation_identity("R1", last_name="Pedro García", email=None)
            )


    def test_guest_name_matches_when_every_given_word_is_in_the_registered_name(self) -> None:
        guest = {"guestFirstName": "Rafael", "guestLastName": "Sosa gonzalez celis"}
        for name in (
            "Rafael Sosa Gonzalez",  # second surname omitted
            "Sosa Gonzalez",
            "sosa",
            "Celis",
            "  RAFAEL   sosa gonzalez celis ",
            "Gonzalez Sosa",
        ):
            with self.subTest(name=name):
                self.assertTrue(CloudbedsClient._matches_guest_name(guest, name))
        for name in ("Rafael", "Pedro Sosa", "Sosa Martinez", "Rafa Sosa", ""):
            with self.subTest(name=name):
                self.assertFalse(CloudbedsClient._matches_guest_name(guest, name))

    def test_guest_name_uses_combined_name_when_last_name_is_missing(self) -> None:
        guest = {"guestName": "Rafael Sosa Gonzalez Celis"}
        self.assertTrue(CloudbedsClient._matches_guest_name(guest, "Rafael Sosa"))
        self.assertFalse(CloudbedsClient._matches_guest_name(guest, "Rafael"))


if __name__ == "__main__":
    unittest.main()
