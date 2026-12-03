"""Persistent quote, confirmation, and mutation workflow for reservation extras."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from hotel_assistant.core.tool_registry import ToolExecutionError
from hotel_assistant.persistence.database import Database
from hotel_assistant.reservations.cloudbeds import CloudbedsClient
from hotel_assistant.reservations.identity import IdentityService, _coerce_reservation_id

EXTRA_REQUEST_NOTE_TEMPLATE = "[WhatsApp extra request - pending confirmation] {request}"
MAX_EXTRA_REQUEST_LENGTH = 300

# Receives a prompt and returns the model's JSON text.
ItemMatcher = Callable[[str], str]

MATCH_PROMPT = (
    "You match a hotel guest's request to one item of the hotel's catalog.\n"
    "Answer with an item only if it is the same product or service the guest asked for (any "
    "language, ignoring case and quantity). If the catalog has no item that is the same thing, "
    "answer null; a guess or a loosely related item is wrong.\n"
    'Examples with a different catalog ["PIZZA", "HOUSE BEER", "PARKING"]:\n'
    '- request "a cold beer" -> {{"name": "HOUSE BEER"}}\n'
    '- request "car parking for 2 days" -> {{"name": "PARKING"}}\n'
    '- request "a bicycle" -> {{"name": null}}\n'
    '- request "massage" -> {{"name": null}}\n'
   
    "Now the real catalog item names:\n{names}\n\n"
    "Guest request: {request}\n"
    'Reply only with JSON: {{"name": "<name copied exactly from the list>"}} or '
    '{{"name": null}}.'
)


def item_identifier(item: dict[str, Any]) -> str:
    """Catalog item identifier; getItems returns `itemID`."""
    for key in ("itemID", "itemId", "id"):
        value = item.get(key)
        if value not in (None, ""):
            return str(value)
    return ""


class AddExtraArgs(BaseModel):
    reservation_id: str | None = None
    last_name: str | None = Field(
        default=None,
        description="Primary guest's name as the guest wrote it (full name or last name).",
    )
    request: str | None = Field(
        default=None,
        description="What the guest asked for in their own words, without the quantity "
        "(for example 'bottle of wine').",
    )
    item_id: str | None = None
    item_name: str | None = None
    quantity: float | None = None

    @field_validator("reservation_id", mode="before")
    @classmethod
    def coerce_reservation_id(cls, value: object) -> object:
        return _coerce_reservation_id(value)


class ItemMatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None


class ExtraService:
    def __init__(
        self,
        database: Database,
        cloudbeds: CloudbedsClient,
        identity: IdentityService,
        matcher: ItemMatcher | None = None,
    ) -> None:
        self.database = database
        self.cloudbeds = cloudbeds
        self.identity = identity
        self.matcher = matcher

    def handle(
        self, session_id: str, args: AddExtraArgs, current_message: str
    ) -> dict[str, Any]:
        reservation_id = self.identity.resolve_verified_reservation(
            session_id, args.reservation_id
        )

        if args.quantity is None:
            args.quantity = 1
        if args.quantity <= 0:
            raise ValueError("Quantity must be greater than zero.")
        if not args.quantity.is_integer():
            raise ValueError("Quantity must be a whole number.")
        request = _clean_request(args.request or "")
        if not args.item_id and not args.item_name and not request:
            return {"needs_item": True, "message": "What extra would you like to add?"}

        items = self.cloudbeds.list_items()
        if args.item_id or args.item_name:
            item = _find_item(items, args.item_id, args.item_name)
            if item is None:
                return {"available": False, "message": "That extra is not currently available."}
        else:
            item = self._match_item(items, request)
            if item is None:
                return self._leave_note(reservation_id, request, int(args.quantity))
        return self._add_item(reservation_id, item, args.quantity)

    def _match_item(self, items: list[dict[str, Any]], request: str) -> dict[str, Any] | None:
        if self.matcher is None:
            raise ToolExecutionError("Extra matching is not available.")
        by_name = {
            str(item.get("name", "")).strip().casefold(): item
            for item in reversed(items)
            if item_identifier(item) and str(item.get("name", "")).strip()
        }
        if not by_name:
            return None
        names = [
            str(item.get("name", "")).strip()
            for item in items
            if item_identifier(item) and str(item.get("name", "")).strip()
        ]
        prompt = MATCH_PROMPT.format(
            names=json.dumps(names, ensure_ascii=False), request=request
        )
        try:
            answer = ItemMatch.model_validate_json(self.matcher(prompt))
        except RuntimeError as exc:
            raise ToolExecutionError("Extra matching is temporarily unavailable.") from exc
        except ValidationError as exc:
            raise ToolExecutionError("Extra matching returned an invalid answer.") from exc
        if answer.name is None:
            return None
        chosen = by_name.get(answer.name.strip().casefold())
        if chosen is None:
            raise ToolExecutionError("Extra matching returned a name outside the catalog.")
        return chosen

    def _leave_note(self, reservation_id: str, request: str, quantity: int) -> dict[str, Any]:
        text = f"{request} (quantity: {quantity})"
        self.cloudbeds.add_reservation_note(
            reservation_id, EXTRA_REQUEST_NOTE_TEMPLATE.format(request=text)
        )
        return {
            "note_added": True,
            "reservation_id": reservation_id,
            "request": text,
            "message": (
                "No catalog item matches this request, so it was saved as a note on the "
                "reservation. Tell the guest the hotel will confirm it later."
            ),
        }

    def _add_item(
        self, reservation_id: str, item: dict[str, Any], quantity: float
    ) -> dict[str, Any]:
        item_id = item_identifier(item)
        name = str(item.get("name", "")).strip()
        if not item_id or not name:
            raise ToolExecutionError("Cloudbeds returned malformed catalog data.")
        self.cloudbeds.add_item(reservation_id, item_id, quantity)
        added: dict[str, Any] = {
            "added": True,
            "item": name,
            "quantity": quantity,
            "reservation_id": reservation_id,
            "message": "The extra was successfully added.",
        }
        price = item.get("price", item.get("amount"))
        if price is not None:
            added.update(unit_price=float(price), total=float(price) * quantity)
        return added


def _find_item(
    items: list[dict[str, Any]], item_id: str | None, item_name: str | None
) -> dict[str, Any] | None:
    return next(
        (
            candidate
            for candidate in items
            if (item_id and item_identifier(candidate) == item_id)
            or (
                item_name
                and str(candidate.get("name", "")).strip().casefold()
                == item_name.strip().casefold()
            )
        ),
        None,
    )


def _clean_request(text: str) -> str:
    printable = "".join(char for char in text if char.isprintable() or char.isspace())
    return " ".join(printable.split())[:MAX_EXTRA_REQUEST_LENGTH]

