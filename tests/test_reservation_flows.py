from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

from hotel_assistant.core.tool_registry import ToolExecutionError
from hotel_assistant.core.tools import build_tools
from hotel_assistant.persistence.database import Database
from hotel_assistant.reservations.extras import AddExtraArgs, ExtraService
from hotel_assistant.reservations.identity import (
    FindReservationArgs,
    IdentityService,
    normalize_phone,
)


class FakeCloudbeds:
    def __init__(self) -> None:
        self.matches: list[dict[str, Any]] = []
        self.added: list[tuple[str, str, float]] = []
        self.notes: list[tuple[str, str]] = []
        self.fail_add = False
        self.rate_details = {
            "reservationID": "R1",
            "mealPlans": "Breakfast Included",
            "source": {"paymentCollect": "hotel"},
            "rooms": [
                {
                    "roomTypeName": "Deluxe",
                    "ratePlanName": "Flexible Breakfast",
                    "rateID": "RATE1",
                    "detailedRoomRates": {"2026-12-01": 125.0},
                    "detailedRoomRateNames": {"2026-12-01": "Flexible Breakfast"},
                }
            ],
            "total": 250.0,
            "balance": 100.0,
        }
        self.items = [
            {"itemId": "breakfast", "name": "Breakfast", "price": 12.5, "currency": "EUR"}
        ]

    def find_reservations(self, phone: str) -> list[dict[str, Any]]:
        return self.matches

    def verify_reservation_identity(
        self, reservation_id: str, *, last_name: str | None, email: str | None
    ) -> bool:
        return reservation_id == "R1" and (last_name == "Guest" or email == "guest@example.com")

    def matches_guest_name(self, reservation: dict[str, Any], guest_name: str) -> bool:
        guest = next(iter(reservation.get("guestList", {}).values()), {})
        return str(guest.get("guestLastName", "")).casefold() == guest_name.casefold()

    def get_reservation(self, reservation_id: str) -> dict[str, Any]:
        return {
            "startDate": "2026-12-01",
            "endDate": "2026-12-03",
            "status": "confirmed",
            "adults": 2,
            "children": 0,
            "total": 250.0,
            "balance": 100.0,
            "guestList": {
                "g1": {
                    "guestLastName": "Guest",
                    "roomName": "101",
                    "roomTypeName": "Deluxe",
                }
            },
        }

    def get_reservation_rate_details(self, reservation_id: str) -> dict[str, Any]:
        return self.rate_details

    def list_items(self) -> list[dict[str, Any]]:
        return self.items

    def add_item(self, reservation_id: str, item_id: str, quantity: float) -> dict[str, Any]:
        if self.fail_add:
            raise ToolExecutionError("Cloudbeds is temporarily unavailable.")
        self.added.append((reservation_id, item_id, quantity))
        return {"success": True}

    def add_reservation_note(self, reservation_id: str, note: str) -> dict[str, Any]:
        self.notes.append((reservation_id, note))
        return {"success": True}


class ReservationFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Database(Path(self.temp_dir.name) / "test.sqlite3")
        self.session = self.database.get_or_create_session("+34910000000")
        self.cloudbeds = FakeCloudbeds()
        self.identity = IdentityService(self.database, self.cloudbeds)  # type: ignore[arg-type]
        self.matcher_prompts: list[str] = []
        self.matcher_answer = '{"name": null}'
        self.extras = ExtraService(
            self.database,
            self.cloudbeds,  # type: ignore[arg-type]
            self.identity,
            self.fake_matcher,
        )

    def fake_matcher(self, prompt: str) -> str:
        self.matcher_prompts.append(prompt)
        return self.matcher_answer

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_phone_normalization_and_identity_challenge(self) -> None:
        self.assertEqual(normalize_phone("whatsapp:+34 910 000 000"), "+34910000000")
        response = self.identity.find_and_verify(
            self.session["session_id"],
            "+34910000000",
            FindReservationArgs(),
        )
        self.assertIn("reservation ID", response["message"])

        verified = self.identity.find_and_verify(
            self.session["session_id"],
            "+34910000000",
            FindReservationArgs(reservation_id="R1", last_name="Guest"),
        )
        self.assertTrue(verified["verified"])

    def test_multiple_matches_only_disclose_safe_ids_and_allow_selection(self) -> None:
        self.cloudbeds.matches = [
            {"reservationID": "R1", "startDate": "2026-12-01", "guestName": "Private Name"},
            {"reservationID": "R2", "startDate": "2026-12-10", "guestName": "Private Name"},
        ]
        matches = self.identity.find_and_verify(
            self.session["session_id"],
            "+34910000000",
            FindReservationArgs(),
        )
        self.assertEqual(
            matches["multiple_matches"],
            [
                {"reservation_id": "R1", "check_in": "2026-12-01"},
                {"reservation_id": "R2", "check_in": "2026-12-10"},
            ],
        )
        self.assertNotIn("guestName", str(matches))
        selected = self.identity.find_and_verify(
            self.session["session_id"],
            "+34910000000",
            FindReservationArgs(reservation_id="R2"),
        )
        self.assertTrue(selected["verified"])

    def test_extra_is_added_directly_without_confirmation(self) -> None:
        self.database.verify_reservation(
            self.session["session_id"], "R1", time.time()
        )
        added = self.extras.handle(
            self.session["session_id"],
            AddExtraArgs(reservation_id="R1", item_id="breakfast", quantity=2),
            "Please add two breakfasts",
        )
        self.assertTrue(added["added"])
        self.assertEqual(added["total"], 25.0)
        self.assertEqual(self.cloudbeds.added, [("R1", "breakfast", 2.0)])

    def test_cloudbeds_add_item_failure_raises_error(self) -> None:
        self.database.verify_reservation(
            self.session["session_id"], "R1", time.time()
        )
        self.cloudbeds.fail_add = True
        with self.assertRaises(ToolExecutionError):
            self.extras.handle(
                self.session["session_id"],
                AddExtraArgs(reservation_id="R1", item_id="breakfast", quantity=1),
                "One breakfast",
            )
        self.assertEqual(self.cloudbeds.added, [])

    def test_verified_name_and_reservation_persist_for_phone_across_subsequent_calls(self) -> None:
        verified = self.identity.find_and_verify(
            self.session["session_id"],
            "+34910000000",
            FindReservationArgs(reservation_id="R1", last_name="Guest"),
        )
        self.assertTrue(verified["verified"])

        rechecked_empty = self.identity.find_and_verify(
            self.session["session_id"],
            "+34910000000",
            FindReservationArgs(),
        )
        self.assertEqual(
            rechecked_empty,
            {"verified": True, "reservation_id": "R1", "last_name": "Guest"},
        )

        rechecked_id_only = self.identity.find_and_verify(
            self.session["session_id"],
            "+34910000000",
            FindReservationArgs(reservation_id="R1"),
        )
        self.assertEqual(rechecked_id_only, {"verified": True, "reservation_id": "R1"})

        tools = build_tools(
            database=self.database,
            session_id=self.session["session_id"],
            sender_phone="+34910000000",
            current_message="What are my booking details?",
            cloudbeds=self.cloudbeds,  # type: ignore[arg-type]
            retriever=None,
        )
        details = tools["get_reservation_details"].invoke({})
        self.assertEqual(details["reservation_id"], "R1")
        self.assertEqual(details["room_type"], "Deluxe")

        rate_details = tools["get_reservation_rate_details"].invoke({})
        self.assertEqual(rate_details["reservation_id"], "R1")
        self.assertEqual(rate_details["meal_plans"], "Breakfast Included")
        self.assertEqual(rate_details["payment_collect"], "hotel")
        self.assertEqual(rate_details["rate_name"], "Flexible Breakfast")
        self.assertEqual(rate_details["rate_rooms"][0]["rate_name"], "Flexible Breakfast")

        items = tools["get_available_extras"].invoke({})
        self.assertEqual(items["reservation_id"], "R1")
        self.assertEqual(len(items["items"]), 1)

        added = tools["manage_reservation_extra"].invoke(
            {"item_name": "Breakfast", "quantity": 2}
        )
        self.assertTrue(added["added"])
        self.assertEqual(added["total"], 25.0)
        self.assertEqual(self.cloudbeds.added, [("R1", "breakfast", 2.0)])

        other_session = self.database.get_or_create_session("+34910000001")
        other_tools = build_tools(
            database=self.database,
            session_id=other_session["session_id"],
            sender_phone="+34910000001",
            current_message="What are my booking details?",
            cloudbeds=self.cloudbeds,  # type: ignore[arg-type]
            retriever=None,
        )
        with self.assertRaises(ToolExecutionError):
            other_tools["get_reservation_details"].invoke({})

    def test_extras_require_a_verified_reservation(self) -> None:
        sid = self.session["session_id"]
        with self.assertRaises(ToolExecutionError):
            self.extras.handle(
                sid,
                AddExtraArgs(reservation_id="OTHER", item_id="breakfast", quantity=1),
                "Add breakfast",
            )
        with self.assertRaises(ToolExecutionError):
            self.extras.handle(
                sid,
                AddExtraArgs(reservation_id="OTHER", request="bottle of wine", quantity=1),
                "Add a bottle of wine",
            )
        self.assertEqual(self.cloudbeds.added, [])
        self.assertEqual(self.cloudbeds.notes, [])
        self.assertEqual(self.matcher_prompts, [])

    def test_matching_request_posts_directly_without_confirmation(self) -> None:
        sid = self.session["session_id"]
        self.cloudbeds.items = [
            {"itemID": "1051504", "name": "RED WINE", "price": 20},
            {"itemID": "1135516", "name": "BREAKFAST", "price": 15},
        ]
        self.matcher_answer = '{"name": "red wine"}'
        self.database.verify_reservation(sid, "R1", time.time())

        added = self.extras.handle(
            sid,
            AddExtraArgs(request="bottle of wine", quantity=2),
            "I want 2 bottles of wine",
        )
        self.assertTrue(added["added"])
        self.assertEqual(added["item"], "RED WINE")
        self.assertEqual(added["total"], 40.0)
        self.assertIn("RED WINE", self.matcher_prompts[0])
        self.assertIn("bottle of wine", self.matcher_prompts[0])
        self.assertEqual(self.cloudbeds.added, [("R1", "1051504", 2.0)])
        self.assertEqual(self.cloudbeds.notes, [])

    def test_extra_request_verifies_and_matches_from_single_message(self) -> None:
        sid = self.session["session_id"]
        self.cloudbeds.items = [
            {"itemID": "wine", "name": "RED WINE"},
            {"itemID": "breakfast", "name": "BREAKFAST"},
        ]
        self.matcher_answer = '{"name": "RED WINE"}'
        tools = build_tools(
            database=self.database,
            session_id=sid,
            sender_phone="+34910000000",
            current_message=(
                "Hello my name is Guest, my reservation number is R1. "
                "Can you add a bottle of red wine to my reservation? Thank you"
            ),
            cloudbeds=self.cloudbeds,  # type: ignore[arg-type]
            retriever=None,
            item_matcher=self.fake_matcher,
        )
        # The LLM passes the identifiers it read in the message (FR-07).
        result = tools["manage_reservation_extra"].invoke(
            {
                "reservation_id": "R1",
                "last_name": "Guest",
                "request": "bottle of red wine",
                "quantity": 1,
            }
        )
        self.assertTrue(result["added"])
        self.assertTrue(self.database.is_verified(sid, "R1", time.time()))
        self.assertEqual(self.cloudbeds.added, [("R1", "wine", 1.0)])
        self.assertEqual(self.cloudbeds.notes, [])

    def test_unmatched_request_saves_a_formatted_sanitized_note_without_charging(self) -> None:
        sid = self.session["session_id"]
        self.database.verify_reservation(sid, "R1", time.time())
        result = self.extras.handle(
            sid,
            AddExtraArgs(request="  surf\nboard   rental\x00 ", quantity=1),
            "I want to rent a surfboard",
        )
        self.assertTrue(result["note_added"])
        self.assertIn("confirm it later", result["message"])
        self.assertEqual(
            self.cloudbeds.notes,
            [
                (
                    "R1",
                    (
                        "[WhatsApp extra request - pending confirmation] "
                        "surf board rental (quantity: 1)"
                    ),
                )
            ],
        )
        self.assertEqual(self.cloudbeds.added, [])

        long_note = self.extras.handle(
            sid, AddExtraArgs(request="x" * 1000, quantity=3), "Please add this"
        )
        self.assertLessEqual(len(long_note["request"]), 300 + len(" (quantity: 3)"))

    def test_invalid_matcher_answers_never_charge_or_create_a_note(self) -> None:
        sid = self.session["session_id"]
        self.database.verify_reservation(sid, "R1", time.time())
        for answer in (
            '{"name": "NOT IN THE CATALOG"}',
            '{"request": "bottle of wine", "catalog": ["Breakfast"]}',
            '{"name": 123}',
            '{"name": ""}',
            "not json",
        ):
            with self.subTest(answer=answer):
                self.matcher_answer = answer
                with self.assertRaises(ToolExecutionError):
                    self.extras.handle(
                        sid, AddExtraArgs(request="bottle of wine", quantity=1),
                        "A bottle of wine",
                    )
        self.assertEqual(self.cloudbeds.added, [])
        self.assertEqual(self.cloudbeds.notes, [])

    def test_missing_quantity_defaults_to_one(self) -> None:
        sid = self.session["session_id"]
        self.cloudbeds.items = [{"itemID": "1051504", "name": "RED WINE", "price": 20}]
        self.matcher_answer = '{"name": "RED WINE"}'
        self.database.verify_reservation(sid, "R1", time.time())
        result = self.extras.handle(
            sid, AddExtraArgs(request="bottle of wine"), "I want a bottle of wine"
        )
        self.assertTrue(result["added"])
        self.assertEqual(result["quantity"], 1)
        self.assertEqual(self.cloudbeds.added, [("R1", "1051504", 1.0)])
        self.assertEqual(self.cloudbeds.notes, [])

    def test_catalog_without_prices_posts_directly_without_total(
        self,
    ) -> None:
        sid = self.session["session_id"]
        self.cloudbeds.items = [{"id": "624871", "name": "Room Upgrade"}]
        self.database.verify_reservation(sid, "R1", time.time())
        added = self.extras.handle(
            sid, AddExtraArgs(item_id="624871", quantity=1), "Upgrade my room"
        )
        self.assertTrue(added["added"])
        self.assertNotIn("total", added)
        self.assertEqual(self.cloudbeds.added, [("R1", "624871", 1.0)])

    def test_extra_tools_verify_the_llm_provided_guest_name_before_writing(self) -> None:
        sid = self.session["session_id"]
        self.database.save_turn(
            sid,
            "+34910000000",
            "My last name is Guest and my reservation ID is R1.",
            "How can I help?",
            True,
        )
        tools = build_tools(
            database=self.database,
            session_id=sid,
            sender_phone="+34910000000",
            current_message="I want to add a surfboard rental",
            cloudbeds=self.cloudbeds,  # type: ignore[arg-type]
            retriever=None,
            item_matcher=self.fake_matcher,
        )
        catalog = tools["get_available_extras"].invoke({})
        self.assertEqual(catalog["items"], [
            {"item_id": "breakfast", "name": "Breakfast", "unit_price": 12.5}
        ])
        with self.assertRaises(ToolExecutionError):
            # No regex extraction from the conversation: without the name nothing is written.
            tools["manage_reservation_extra"].invoke({"request": "surfboard rental", "quantity": 1})
        note = tools["manage_reservation_extra"].invoke(
            {
                "reservation_id": "R1",
                "last_name": "Guest",
                "request": "surfboard rental",
                "quantity": 1,
            }
        )
        self.assertTrue(note["note_added"])
        self.assertTrue(self.database.is_verified(sid, "R1", time.time()))
        self.assertEqual(
            self.cloudbeds.notes,
            [
                (
                    "R1",
                    (
                        "[WhatsApp extra request - pending confirmation] "
                        "surfboard rental (quantity: 1)"
                    ),
                )
            ],
        )

        wrong_name_tools = build_tools(
            database=self.database,
            session_id=self.database.get_or_create_session("+34910000009")["session_id"],
            sender_phone="+34910000009",
            current_message="My last name is Intruder and my reservation ID is R1. Add 1 breakfast",
            cloudbeds=self.cloudbeds,  # type: ignore[arg-type]
            retriever=None,
        )
        with self.assertRaises(ToolExecutionError):
            wrong_name_tools["manage_reservation_extra"].invoke(
                {
                    "reservation_id": "R1",
                    "last_name": "Intruder",
                    "item_id": "breakfast",
                    "quantity": 1,
                }
            )
        self.assertEqual(self.cloudbeds.added, [])


if __name__ == "__main__":
    unittest.main()
    
