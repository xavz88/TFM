"""Multi-intent evaluation: one guest message with two or more requests, real local LLM.

Runs the real agent graph, local model, RAG index, and extra matcher against a simulated
Cloudbeds (no network, no writes to real reservations) and checks every case automatically:
tools called, required and forbidden answer content, and Cloudbeds writes (extras, notes).

    python -m tests.evaluate_multi_intent [--cases PATH ...] [--case ID ...] [--output results.jsonl]

``--cases tests/fixtures/general_cases.json`` runs the general hotel questions (one fact each,
with content checks), which measure the fine-tuned model's knowledge in the real graph.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from hotel_assistant.config import Settings
from hotel_assistant.core.mode import RuntimeComponents
from hotel_assistant.core.response_limit import MAX_RESPONSE_CHARS, limit_response
from hotel_assistant.core.tools import build_tools
from hotel_assistant.persistence.database import Database
from hotel_assistant.rag.retriever import RagRetriever
from hotel_assistant.reservations.availability import ExtraBedPricing
from hotel_assistant.reservations.cloudbeds import CloudbedsClient
from hotel_assistant.reservations.extras import ItemMatch
from tests.evaluate_llm import EvaluationGraph, local_settings

CASES_PATH = Path(__file__).parent / "fixtures" / "multi_intent_cases.json"
GENERAL_CASES_PATH = Path(__file__).parent / "fixtures" / "general_cases.json"
PHONE = "+34600000001"
RESERVATION_ID = "3301413412637"
LAST_NAME = "Garcia"
# Arrival 20 December 2026: more than 14 days after the evaluation date, so flexible
# availability rates are offered for those dates.
CHECK_IN, CHECK_OUT = "2026-12-20", "2026-12-22"
RESERVATION_RATE = "Free Cancellation Until 14 days prior to arrival - Room Only"
CATALOG = [
    {"itemID": "1001", "name": "BREAKFAST", "price": 15},
    {"itemID": "1002", "name": "RED WINE", "price": 20},
    {"itemID": "1003", "name": "LATE CHECK-OUT", "price": 30},
    {"itemID": "1004", "name": "AIRPORT SHUTTLE", "price": 50},
]
# (room type, rooms free, nightly price of the default rate); other rates derive from it.
ROOM_TYPES = [
    ("Standard Double Room", 3, 160.0),
    ("Superior Double with terrace", 3, 190.0),
    ("Junior Suite with Terrace", 1, 230.0),
]
RATE_PLANS = [
    ("Non-refundable - Room only", "rate_plan", 0.73),
    ("Free Cancellation Until 14 days prior to arrival - Room Only", "rate_plan", 0.84),
    ("Non-refundable - Breakfast Included", "rate_plan", 0.9),
    ("default", "base_rate", 1.0),
]


class MultiIntentCase(BaseModel):
    id: str
    message: str
    verified: bool = False
    required_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    # Every group must match: at least one alternative of the group appears in the answer.
    must_contain: list[list[str]] = Field(default_factory=list)
    must_not_contain: list[str] = Field(default_factory=list)
    expected_items: list[tuple[str, float]] = Field(default_factory=list)
    expected_notes: list[str] = Field(default_factory=list)


class SimulatedCloudbeds(CloudbedsClient):
    """Deterministic Cloudbeds double; records writes instead of sending them."""

    def __init__(self) -> None:
        super().__init__(None, None, None)
        self.added_items: list[tuple[str, str, float]] = []
        self.notes: list[tuple[str, str]] = []

    def _request(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("The evaluation must not call the real Cloudbeds API.")

    def find_reservations(self, phone: str) -> list[dict[str, Any]]:
        return []

    def get_reservation(self, reservation_id: str) -> dict[str, Any]:
        if reservation_id != RESERVATION_ID:
            from hotel_assistant.core.tool_registry import ToolExecutionError

            raise ToolExecutionError("Cloudbeds could not complete the request.")
        return {
            "reservationID": RESERVATION_ID,
            "status": "confirmed",
            "startDate": CHECK_IN,
            "endDate": CHECK_OUT,
            "adults": "2",
            "children": "0",
            "total": 270.0,
            "balance": 270.0,
            "guestID": "g1",
            "guestList": {
                "g1": {
                    "guestFirstName": "Ana",
                    "guestLastName": LAST_NAME,
                    "isMainGuest": True,
                    "roomName": "AMAPOLA",
                    "roomTypeName": "Standard Double Room",
                }
            },
        }

    def get_reservation_rate_details(self, reservation_id: str) -> dict[str, Any]:
        return {
            "reservationID": reservation_id,
            "reservationCheckIn": CHECK_IN,
            "reservationCheckOut": CHECK_OUT,
            "rooms": [
                {"roomTypeName": "Standard Double Room", "rateName": RESERVATION_RATE,
                 "rateID": "3306360"}
            ],
            "mealPlans": None,
            "source": {"paymentCollect": "hotel", "name": "Website/Booking Engine"},
            "total": 270.0,
            "balance": 270.0,
        }

    def list_items(self) -> list[dict[str, Any]]:
        return [dict(item) for item in CATALOG]

    def add_item(self, reservation_id: str, item_id: str, quantity: float) -> dict[str, Any]:
        name = next(item["name"] for item in CATALOG if item["itemID"] == item_id)
        self.added_items.append((reservation_id, str(name), quantity))
        return {"success": True, "data": {"soldProductID": f"S{len(self.added_items)}"}}

    def add_reservation_note(self, reservation_id: str, note: str) -> dict[str, Any]:
        self.notes.append((reservation_id, note))
        return {"success": True}

    def get_available_room_types(
        self, start_date: date, end_date: date, *, adults: int, children: int = 0, rooms: int = 1
    ) -> list[dict[str, Any]]:
        nights = (end_date - start_date).days
        if start_date.month == 5 and nights < 3:
            return []  # Minimum stay of 3 nights in May, as in the real property.
        entries = []
        for room_type, free, default_price in ROOM_TYPES:
            for rate_name, basis, factor in RATE_PLANS:
                nightly = round(default_price * factor, 2)
                entries.append({
                    "roomTypeName": room_type,
                    "maxGuests": "2",
                    "roomsAvailable": free,
                    "ratePlanNamePublic": rate_name,
                    "rateBasis": basis,
                    "roomRate": round(nightly * nights, 2),
                    "roomRateDetailed": [
                        {"date": (start_date + timedelta(days=night)).isoformat(),
                         "rate": nightly}
                        for night in range(nights)
                    ],
                })
        return [{"propertyCurrency": {"currencyCode": "EUR"}, "propertyRooms": entries}]


_DOCUMENT_TOOL = "search_hotel_document"
_RATE_TOOL = "get_reservation_rate_details"


def required_tools(case: MultiIntentCase, use_rag: bool) -> list[str]:
    """Tools a case needs in the evaluated mode.

    Fine-tuned mode answers general hotel questions from its training (FR-06): the document
    is only required to interpret the booked rate, so a case needs it only together with the
    rate tool. The answer content checks still apply in both modes.
    """
    if use_rag or _RATE_TOOL in case.required_tools:
        return list(case.required_tools)
    return [tool for tool in case.required_tools if tool != _DOCUMENT_TOOL]


def check_case(
    case: MultiIntentCase,
    answer: str,
    tool_calls: list[str],
    cloudbeds: SimulatedCloudbeds,
    *,
    use_rag: bool = True,
) -> list[str]:
    """Return the failed checks of one case (empty when it passed)."""
    failures = []
    lowered = answer.casefold()
    for tool in required_tools(case, use_rag):
        if tool not in tool_calls:
            failures.append(f"tool not called: {tool}")
    for tool in case.forbidden_tools:
        if tool in tool_calls:
            failures.append(f"forbidden tool called: {tool}")
    for group in case.must_contain:
        if not any(option.casefold() in lowered for option in group):
            failures.append(f"answer lacks one of {group}")
    for text in case.must_not_contain:
        if text.casefold() in lowered:
            failures.append(f"answer contains forbidden text: {text!r}")
    added = sorted((name, float(quantity)) for _, name, quantity in cloudbeds.added_items)
    expected = sorted((name, float(quantity)) for name, quantity in case.expected_items)
    if added != expected:
        failures.append(f"items added {added}, expected {expected}")
    for fragment in case.expected_notes:
        if not any(fragment.casefold() in note.casefold() for _, note in cloudbeds.notes):
            failures.append(f"no reservation note mentioning {fragment!r}")
    if not case.expected_notes and cloudbeds.notes:
        failures.append(f"unexpected reservation notes: {cloudbeds.notes}")
    return failures


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases", type=Path, action="append", help=f"case file (default: {CASES_PATH.name})"
    )
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    raw = [
        item
        for path in args.cases or [CASES_PATH]
        for item in json.loads(path.read_text(encoding="utf-8"))
    ]
    cases = [MultiIntentCase.model_validate(item) for item in raw]
    if args.case:
        cases = [case for case in cases if case.id in set(args.case)]
    settings = local_settings(Settings())
    pricing = ExtraBedPricing(
        settings.extra_bed_adult_price_per_night, settings.extra_bed_child_price_per_night
    )
    passed = 0
    with tempfile.TemporaryDirectory(prefix="multi-intent-eval-") as directory:
        template = Path(directory) / "template.sqlite3"
        template_db = Database(template)
        components = RuntimeComponents(settings, template_db, SimulatedCloudbeds())
        if components.indexer is not None:
            components.indexer.reindex_if_changed()
        output = args.output.open("w", encoding="utf-8") if args.output else None
        for number, case in enumerate(cases):
            path = Path(directory) / f"case-{number}.sqlite3"
            shutil.copyfile(template, path)
            database = Database(path)
            cloudbeds = SimulatedCloudbeds()
            session_id = str(database.get_or_create_session(PHONE)["session_id"])
            tools_context: dict[str, Any] | None = None
            if case.verified:
                database.verify_reservation(
                    session_id, RESERVATION_ID, time.time(), guest_name=LAST_NAME
                )
                tools_context = {
                    "verified_for_phone": True,
                    "reservation_id": RESERVATION_ID,
                    "last_name": LAST_NAME,
                }
            retriever = (
                RagRetriever(database, components.embedder)
                if components.embedder is not None else None
            )
            tools = build_tools(
                database=database,
                session_id=session_id,
                sender_phone=PHONE,
                current_message=case.message,
                cloudbeds=cloudbeds,
                retriever=retriever,
                item_matcher=lambda prompt: components.runner.complete_with_schema(
                    prompt, ItemMatch.model_json_schema()
                ),
                extra_bed_pricing=pricing,
                booking_engine_url=settings.booking_engine_url,
                use_rag=settings.use_rag,
            )
            agent = EvaluationGraph(
                components.runner,
                tools,
                front_desk_contact=settings.front_desk_contact or "the hotel front desk",
                booking_engine_url=settings.booking_engine_url,
            )
            started = time.monotonic()
            try:
                raw_answer = agent.invoke(
                    session_id=session_id,
                    sender_phone=PHONE,
                    user_input=case.message,
                    history=[],
                    use_rag=settings.use_rag,
                    tools_context=tools_context,
                )
            except (RuntimeError, ValueError) as exc:
                raw_answer = f"<agent error: {type(exc).__name__}: {exc}>"
            # The worker sends the answer cut to the WhatsApp limit; check what the guest gets.
            answer = limit_response(raw_answer)
            failures = check_case(
                case, answer, agent.tool_calls, cloudbeds, use_rag=settings.use_rag
            )
            if len(raw_answer) > MAX_RESPONSE_CHARS:
                failures.append(
                    f"answer is {len(raw_answer)} chars and was cut to {MAX_RESPONSE_CHARS}"
                )
            passed += not failures
            result = {
                "case": case.id,
                "passed": not failures,
                "failures": failures,
                "tool_calls": agent.tool_calls,
                "items_added": [[name, quantity] for _, name, quantity in cloudbeds.added_items],
                "notes": [note for _, note in cloudbeds.notes],
                "seconds": round(time.monotonic() - started, 1),
                "message": case.message,
                "answer": answer,
            }
            line = json.dumps(result, ensure_ascii=False)
            print(line, flush=True)
            if output:
                output.write(line + "\n")
                output.flush()
        if output:
            output.close()
    print(json.dumps({"passed": passed, "total": len(cases)}), flush=True)


if __name__ == "__main__":
    run()
