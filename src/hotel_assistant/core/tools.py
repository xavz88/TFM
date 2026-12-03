"""Build per-turn LangChain tools with session-scoped authorization context."""

from __future__ import annotations

import time
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from hotel_assistant.core.tool_registry import INTERNAL_ARGUMENT, ToolExecutionError, ToolSpec
from hotel_assistant.persistence.database import Database
from hotel_assistant.rag.retriever import RagRetriever
from hotel_assistant.reservations.availability import (
    AvailabilityArgs,
    ExtraBedPricing,
    check_room_availability,
    rate_kind,
)
from hotel_assistant.reservations.cloudbeds import CloudbedsClient
from hotel_assistant.reservations.extras import (
    AddExtraArgs,
    ExtraService,
    ItemMatcher,
    item_identifier,
)
from hotel_assistant.reservations.identity import (
    GetItemsArgs,
    GetReservationArgs,
    IdentityService,
)


# FR-07: the LLM extracts the identifiers from the conversation; no regex extraction.
_IDENTITY_ARGS = (
    " Pass reservation_id and last_name (the primary guest's name exactly as the guest wrote "
    "it, full or partial) from the current or earlier messages; omit them only when the "
    "reservation is already in the known guest/reservation context."
)


class RetrieveArgs(BaseModel):
    query: str = Field(description="Hotel information to retrieve.")
    seen_chunk_ids: list[str] = Field(
        default_factory=list, json_schema_extra={INTERNAL_ARGUMENT: True}
    )


def build_tools(
    *,
    database: Database,
    session_id: str,
    sender_phone: str,
    current_message: str,
    cloudbeds: CloudbedsClient,
    retriever: RagRetriever | None,
    item_matcher: ItemMatcher | None = None,
    extra_bed_pricing: ExtraBedPricing | None = None,
    booking_engine_url: str | None = None,
    use_rag: bool = True,
) -> dict[str, StructuredTool]:
    """Build the agent tools. In fine-tuned mode (use_rag=False) the document search is
    described only as the interpreter of the booked rate (FR-06, FR-08)."""
    identity = IdentityService(database, cloudbeds)
    extras = ExtraService(database, cloudbeds, identity, item_matcher)
    specs: list[ToolSpec] = [
        ToolSpec(
            name="get_reservation_details",
            description=(
                "Get check-in/check-out dates, room_type (room category), room_name "
                "(exact assigned room name or number), status, guest count, and balance "
                "of a reservation."
                + _IDENTITY_ARGS
            ),
            args_schema=GetReservationArgs,
            function=lambda reservation_id=None, last_name=None: _get_reservation(
                database,
                cloudbeds,
                session_id,
                reservation_id,
                last_name,
            ),
        ),
        ToolSpec(
            name="get_reservation_rate_details",
            description=(
                "Get the verified reservation's booked rate details: rate name, meal plan "
                "(including whether breakfast is included), payment collection source, daily "
                "rate breakdown, total, balance, and suggested deposit. Use this for questions "
                "about when or how the reservation is charged, the booked rate, or whether "
                "this reservation includes breakfast. The rate_name/rateName is the key for "
                "interpreting the hotel's payment, cancellation, and meal policy, but the rules "
                "that interpret it are in the official hotel document. This tool reports "
                "reservation facts, not general hotel policies or inclusions such as airport "
                "transfers. After using it, always call search_hotel_document for the applicable "
                "policy before giving a final answer. A payment collection "
                "source such as 'hotel' or 'collect' identifies who collects payment, not when "
                "it is due; never infer a payment date or deadline from it. A missing airport "
                "transfer or other service in this result does not prove that it is excluded. "
                "An empty or missing meal_plans value does not mean breakfast is excluded; "
                "determine breakfast from rate_name/rateName and the official hotel policy. "
                "Do not treat the balance as the answer to when payment is due. Do not use it "
                "for general hotel breakfast hours or the list of available extras."
                + _IDENTITY_ARGS
            ),
            args_schema=GetReservationArgs,
            function=lambda reservation_id=None, last_name=None: _get_reservation_rate_details(
                database,
                cloudbeds,
                session_id,
                reservation_id,
                last_name,
            ),
        ),
        ToolSpec(
            name="check_room_availability",
            description=(
                "Check free rooms for a new stay (not the guest's existing booking) and get "
                "priced stay options for the whole party: one room, several separate rooms, or "
                "fewer rooms with an extra bed for a third guest. Each option lists its rates "
                "with breakfast_included, cancellation policy and total price. Use it when the "
                "guest asks about availability, a free room, or a price. Pass check_in and "
                "check_out as YYYY-MM-DD only if the guest gave them (no dates means tonight; no "
                "departure means one night), and adults and children only as the guest said "
                "(no count means 2 adults). No reservation or identity is needed. It does not "
                "describe room features"
                + ("; use search_hotel_document for those." if use_rag else ".")
            ),
            args_schema=AvailabilityArgs,
            function=lambda **kwargs: check_room_availability(
                cloudbeds,
                AvailabilityArgs.model_validate(kwargs),
                extra_beds=extra_bed_pricing,
                booking_url=booking_engine_url,
            ),
        ),
        ToolSpec(
            name="get_available_extras",
            description=(
                "List the catalog of extra services (item_id, name, unit_price). Use it only "
                "when the guest asks which extras exist; to add one use manage_reservation_extra."
            ),
            args_schema=GetItemsArgs,
            function=lambda reservation_id=None: _get_items(
                database, cloudbeds, session_id, reservation_id
            ),
        ),
        ToolSpec(
            name="manage_reservation_extra",
            description=(
                "Add an extra to the reservation. Pass the guest's request in their own words "
                "(for example 'bottle of wine') and the quantity; if the quantity is missing assume that is 1. "
                "The system matches the request against the hotel catalog: when a match happens it adds the extra to the reservation, "
                "and if nothing matches it saves a note on the reservation for the hotel to "
                "confirm later."
                + _IDENTITY_ARGS
            ),
            args_schema=AddExtraArgs,
            function=lambda **kwargs: _manage_extra(
                extras, database, cloudbeds, session_id, current_message, kwargs
            ),
        ),
    ]
    if retriever is not None:
        specs.append(
            ToolSpec(
                name="search_hotel_document",
                description=(
                    (
                        "Search the official hotel document. It covers the hotel's location, "
                        "directions and how to arrive (by car, parking access, on foot, Google "
                        "Maps pins), rooms and their features, rates, cancellation and meal "
                        "policies, check-in/check-out times, self check-in, breakfast hours, "
                        "honesty bar, parking, airport shuttle, pets, extra beds and online "
                        "check-in. Use it for any general hotel question; pass a short English "
                        "search query. Use it at most twice for the same user question."
                    )
                    if use_rag
                    else (
                        "Search the official hotel document for the policy that interprets "
                        "the guest's booked rate name (breakfast inclusion, payment, "
                        "cancellation). Use it only after get_reservation_rate_details, never "
                        "for other hotel questions; pass a short English query about the rate "
                        "name and the policy asked."
                    )
                ),
                args_schema=RetrieveArgs,
                function=lambda query, seen_chunk_ids=None: retriever.retrieve_next(
                    query, seen_chunk_ids or []
                ),
            )
        )
    return {spec.name: spec.as_langchain_tool() for spec in specs}


def _verify_reservation(
    database: Database,
    cloudbeds: CloudbedsClient,
    session_id: str,
    reservation_id: str | None,
    last_name: str | None,
    *,
    need_record: bool,
) -> tuple[str, dict[str, Any] | None]:
    """Resolve the reservation and verify the guest's name against Cloudbeds' response.

    The reservation ID and name are extracted by the LLM as tool arguments (FR-07); the only
    other source is a reservation this session already verified."""
    now = time.time()
    verified = database.get_verified_reservations(session_id, now)

    resolved_id = (reservation_id or "").strip()
    if not resolved_id and verified:
        resolved_id = str(verified[0]["reservation_id"])
    if not resolved_id:
        raise ToolExecutionError("Please provide your reservation ID and last name.")

    already_verified = any(str(item["reservation_id"]) == resolved_id for item in verified)
    if already_verified and not need_record:
        return resolved_id, None

    record = cloudbeds.get_reservation(resolved_id)
    if already_verified:
        # FR-07: the verification lasts 24 hours; the name is not checked again.
        return resolved_id, record

    candidate_name = (last_name or "").strip()
    if not candidate_name:
        raise ToolExecutionError(
            "Please provide the primary guest's full name or last name for this reservation."
        )
    if not cloudbeds.matches_guest_name(record, candidate_name):
        raise ToolExecutionError(
            "The guest name does not match this reservation. Please provide your full name or last name."
        )

    database.verify_reservation(session_id, resolved_id, now, guest_name=candidate_name)
    return resolved_id, record


def _manage_extra(
    extras: ExtraService,
    database: Database,
    cloudbeds: CloudbedsClient,
    session_id: str,
    current_message: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    args = AddExtraArgs.model_validate(arguments)
    reservation_id, _ = _verify_reservation(
        database, cloudbeds, session_id, args.reservation_id, args.last_name,
        need_record=False,
    )
    return extras.handle(
        session_id, args.model_copy(update={"reservation_id": reservation_id}), current_message
    )


def _get_reservation(
    database: Database,
    cloudbeds: CloudbedsClient,
    session_id: str,
    reservation_id: str | None,
    last_name: str | None,
) -> dict[str, Any]:
    resolved_id, record = _verify_reservation(
        database, cloudbeds, session_id, reservation_id, last_name,
        need_record=True,
    )
    assert record is not None
    guests = record.get("guestList", {})
    guest: dict[str, Any] = {}
    if isinstance(guests, dict) and guests:
        guest = next(
            (
                value
                for value in guests.values()
                if isinstance(value, dict) and value.get("isMainGuest")
            ),
            next((value for value in guests.values() if isinstance(value, dict)), {}),
        )
    rooms_name = guest.get("roomName", [])
    room_type = guest.get("roomTypeName", [])
    return {
        "reservation_id": resolved_id,
        "check_in": record.get("startDate"),
        "check_out": record.get("endDate"),
        "room_type": room_type,
        "room_name": rooms_name,
        "assigned_room_name": rooms_name,
        "status": record.get("status"),
        "guest_count": {
            "adults": record.get("adults"),
            "children": record.get("children"),
        },
        "total_balance": record.get("total", record.get("totalAmount")),
        "pending_balance": record.get("balance"),
    }


def _get_items(
    database: Database,
    cloudbeds: CloudbedsClient,
    session_id: str,
    reservation_id: str | None,
) -> dict[str, Any]:
    resolved_id = (reservation_id or "").strip()
    if not resolved_id:
        verified = database.get_verified_reservations(session_id, time.time())
        if verified:
            resolved_id = str(verified[0]["reservation_id"])
    items = cloudbeds.list_items()
    safe_items = []
    for item in items:
        entry = {
            "item_id": item_identifier(item),
            "name": str(item.get("name", "")).strip() or None,
            "unit_price": item.get("price", item.get("amount")),
        }
        safe_items.append({key: value for key, value in entry.items() if value is not None})
    result: dict[str, Any] = {"items": safe_items}
    if resolved_id:
        result["reservation_id"] = resolved_id
    return result


def _rate_policy(rate_name: str) -> dict[str, Any]:
    breakfast_included, cancellation = rate_kind(rate_name)
    return {"breakfast_included": breakfast_included, "cancellation": cancellation}


def _get_reservation_rate_details(
    database: Database,
    cloudbeds: CloudbedsClient,
    session_id: str,
    reservation_id: str | None,
    last_name: str | None,
) -> dict[str, Any]:
    resolved_id, _ = _verify_reservation(
        database, cloudbeds, session_id, reservation_id, last_name,
        need_record=False,
    )
    record = cloudbeds.get_reservation_rate_details(resolved_id)
    source = record.get("source")
    source_data = source if isinstance(source, dict) else {}
    rooms = record.get("rooms")
    rate_rooms: list[dict[str, Any]] = []
    if isinstance(rooms, list):
        for room in rooms:
            if not isinstance(room, dict):
                continue
            rate_room = {
                "room_type": room.get("roomTypeName"),
                "rate_name": room.get("rateName", room.get("ratePlanName")),
                "rate_id": room.get("rateID"),
                "daily_rates": room.get("detailedRoomRates"),
                "daily_rate_names": room.get("detailedRoomRateNames"),
            }
            rate_rooms.append(
                {key: value for key, value in rate_room.items() if value is not None}
            )
    balance_details = record.get("balanceDetailed")
    rate_names = [
        str(room["rate_name"])
        for room in rate_rooms
        if isinstance(room.get("rate_name"), str) and room["rate_name"].strip()
    ]
    return {
        "reservation_id": resolved_id,
        "check_in": record.get("reservationCheckIn"),
        "check_out": record.get("reservationCheckOut"),
        "rate_name": rate_names[0] if rate_names else None,
        "rate_names": rate_names,
        # The official document's rate-name rules applied in code, so the model states the
        # policy instead of interpreting tags itself.
        "rate_policy": _rate_policy(rate_names[0]) if rate_names else None,
        "rate_rooms": rate_rooms,
        "meal_plans": record.get("mealPlans"),
        "payment_collect": source_data.get("paymentCollect"),
        "source_name": source_data.get("name", record.get("sourceName")),
        "total": record.get("total"),
        "balance": record.get("balance"),
        "balance_detailed": balance_details,
    }

