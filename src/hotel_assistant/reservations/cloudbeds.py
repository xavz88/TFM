"""Cloudbeds HTTP boundary and normalized reservation operations."""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import date
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from pydantic import SecretStr

from hotel_assistant.core.tool_registry import ToolExecutionError


class CloudbedsClient:
    """Small synchronous client; invoke it from the durable background worker."""

    def __init__(
        self,
        base_url: str | None,
        api_key: SecretStr | None,
        property_id: str | None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.base_url = (base_url or "https://api.cloudbeds.com").rstrip("/")
        self.api_key = api_key
        self.property_id = property_id
        self.timeout_seconds = timeout_seconds

    def _request(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, str] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise ToolExecutionError("Cloudbeds API key is not configured.")
        url = f"{self.base_url}{path}"
        params = dict(query or {})
        version_two = path.startswith("/item/")
        if not version_two and self.property_id:
            params.setdefault("propertyID", self.property_id)
        if params:
            url = f"{url}?{urlencode(params)}"
        data = None
        content_type = "application/x-www-form-urlencoded"
        if payload is not None:
            if version_two:
                data = json.dumps(payload).encode("utf-8")
                content_type = "application/json"
            else:
                data = urlencode(payload).encode("utf-8")
        headers = {
            "Accept": "application/json",
            "Content-Type": content_type,
            "x-api-key": self.api_key.get_secret_value(),
        }
        if self.property_id:
            headers["x-property-id"] = self.property_id
        request = Request(
            url,
            data=data,
            method=method,
            headers=headers,
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                body = response.read().decode("utf-8")
        except (HTTPError, URLError, TimeoutError) as exc:
            raise ToolExecutionError("Cloudbeds is temporarily unavailable.") from exc
        try:
            value = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ToolExecutionError("Cloudbeds returned malformed data.") from exc
        if not isinstance(value, dict):
            raise ToolExecutionError("Cloudbeds returned malformed data.")
        if value.get("success") is False:
            raise ToolExecutionError("Cloudbeds could not complete the request.")
        return value

    def find_reservations(self, phone: str) -> list[dict[str, Any]]:
        matches: list[dict[str, Any]] = []
        for status in ("confirmed", "checked_in"):
            response = self._request(
                "GET",
                "/api/v1.3/getReservations",
                query={"status": status, "includeGuestsDetails": "true"},
            )
            records = response.get("data", response.get("reservations", []))
            if not isinstance(records, list):
                raise ToolExecutionError("Cloudbeds returned malformed reservation data.")
            for record in records:
                if not isinstance(record, dict):
                    continue
                guest_phone = self._phone_from_record(record)
                if not guest_phone or self._normalize_phone(guest_phone) != self._normalize_phone(phone):
                    continue
                if record.get("status") == "checked_in" or str(record.get("endDate", "")) >= date.today().isoformat():
                    matches.append(record)
        return matches

    def get_reservation(self, reservation_id: str) -> dict[str, Any]:
        response = self._request(
            "GET",
            "/api/v1.3/getReservation",
                query={
                "reservationID": reservation_id,
                "includeGuestsDetails": "true",
                "includeAllRooms": "true",
            },
        )
        reservation = response.get("data", response)
        if not isinstance(reservation, dict):
            raise ToolExecutionError("Cloudbeds returned malformed reservation data.")
        return reservation

    def get_reservation_rate_details(self, reservation_id: str) -> dict[str, Any]:
        response = self._request(
            "GET",
            "/api/v1.3/getReservationsWithRateDetails",
            query={"reservationID": reservation_id},
        )
        records = response.get("data", [])
        if not isinstance(records, list):
            raise ToolExecutionError("Cloudbeds returned malformed rate details.")
        for record in records:
            if isinstance(record, dict) and str(
                record.get("reservationID", record.get("reservationId", ""))
            ) == reservation_id:
                return record
        raise ToolExecutionError("Cloudbeds returned no rate details for this reservation.")

    def get_available_room_types(
        self,
        start_date: date,
        end_date: date,
        *,
        adults: int,
        children: int = 0,
        rooms: int = 1,
    ) -> list[dict[str, Any]]:
        """GET /getAvailableRoomTypes (scope read:room) for this property's stay."""
        query = {
            "startDate": start_date.isoformat(),
            "endDate": end_date.isoformat(),
            "adults": str(adults),
            "children": str(children),
            "rooms": str(rooms),
            "detailedRates": "true",
            "pageSize": "100",
        }
        if self.property_id:
            query["propertyIDs"] = self.property_id
        response = self._request("GET", "/api/v1.3/getAvailableRoomTypes", query=query)
        records = response.get("data", [])
        if not isinstance(records, list):
            raise ToolExecutionError("Cloudbeds returned malformed availability data.")
        return [record for record in records if isinstance(record, dict)]

    def verify_reservation_identity(
        self, reservation_id: str, *, last_name: str | None, email: str | None
    ) -> bool:
        reservation = self.get_reservation(reservation_id)
        if last_name:
            return self.matches_guest_name(reservation, last_name)
        primary_guest = self._extract_primary_guest(reservation)
        if email:
            guest_email = primary_guest.get(
                "guestEmail",
                primary_guest.get("email", reservation.get("guestEmail", "")),
            )
            return str(guest_email or "").casefold() == email.casefold()
        return False

    def matches_guest_name(self, reservation: dict[str, Any], guest_name: str) -> bool:
        primary_guest = self._extract_primary_guest(reservation)
        return self._matches_guest_name(primary_guest, guest_name)

    @staticmethod
    def _extract_primary_guest(reservation: dict[str, Any]) -> dict[str, Any]:
        guest_id = str(reservation.get("guestID") or "")
        guest_list = reservation.get("guestList")
        if not isinstance(guest_list, dict):
            nested = reservation.get("guest") or reservation.get("guestDetails")
            if isinstance(nested, dict) and isinstance(nested.get("guestList"), dict):
                guest_list = nested["guestList"]
        if isinstance(guest_list, dict) and guest_list:
            if guest_id and isinstance(guest_list.get(guest_id), dict):
                return guest_list[guest_id]
            for candidate in guest_list.values():
                if isinstance(candidate, dict) and candidate.get("isMainGuest"):
                    return candidate
            first_guest = next(iter(guest_list.values()), None)
            if isinstance(first_guest, dict):
                return first_guest
        for key in ("guest", "guestDetails"):
            candidate = reservation.get(key)
            if isinstance(candidate, dict):
                return candidate
        return reservation

    @classmethod
    def _matches_guest_name(cls, primary_guest: dict[str, Any], provided_name: str) -> bool:
        provided = cls._normalize_name(provided_name)
        if not provided:
            return False
        guest_first = cls._normalize_name(
            str(primary_guest.get("guestFirstName", primary_guest.get("firstName", "")))
        )
        guest_last = cls._normalize_name(
            str(primary_guest.get("guestLastName", primary_guest.get("lastName", "")))
        )
        guest_full = cls._normalize_name(
            str(primary_guest.get("guestName", primary_guest.get("name", "")))
        )
        combined_full = " ".join(part for part in (guest_first, guest_last) if part)
        if guest_last and provided == guest_last:
            return True
        if combined_full and provided == combined_full:
            return True
        if guest_full and provided == guest_full:
            return True
        if guest_last and " " in provided and provided.endswith(f" {guest_last}"):
            if not guest_first:
                return True
            prefix = provided[: -(len(guest_last) + 1)].strip()
            return prefix == guest_first or prefix.split()[0] == guest_first.split()[0]
        return False

    @staticmethod
    def _normalize_name(value: str) -> str:
        folded = unicodedata.normalize("NFKD", value.strip().casefold())
        without_accents = "".join(char for char in folded if not unicodedata.combining(char))
        return " ".join(without_accents.split())

    def list_items(self) -> list[dict[str, Any]]:
        response = self._request("GET", "/api/v1.3/getItems")
        records = response.get("data", response.get("items", []))
        if not isinstance(records, list):
            raise ToolExecutionError("Cloudbeds returned malformed catalog data.")
        return [record for record in records if isinstance(record, dict)]

    def add_item(
        self, reservation_id: str, item_id: str, quantity: float
    ) -> dict[str, Any]:
        # itemPaid/payments are intentionally never sent: Cloudbeds would register a cash payment.
        return self._request(
            "POST",
            "/api/v1.3/postItem",
            payload={
                "reservationID": reservation_id,
                "itemID": item_id,
                "itemQuantity": int(quantity),
            },
        )

    def add_reservation_note(self, reservation_id: str, note: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1.3/postReservationNote",
            payload={"reservationID": reservation_id, "reservationNote": note},
        )

    @staticmethod
    def _phone_from_record(record: dict[str, Any]) -> str:
        guest_list = record.get("guestList")
        if isinstance(guest_list, dict):
            guest_id = str(record.get("guestID", ""))
            guest = guest_list.get(guest_id)
            if isinstance(guest, dict):
                value = guest.get("guestPhone", guest.get("guestCellPhone", ""))
                if value:
                    return str(value)
        guest = record.get("guest", record.get("guestDetails", {}))
        if isinstance(guest, dict):
            value = guest.get(
                "guestPhone", guest.get("guestCellPhone", guest.get("phone", guest.get("phoneNumber", "")))
            )
            return str(value)
        return ""

    @staticmethod
    def _normalize_phone(value: str) -> str:
        digits = re.sub(r"\D", "", value.removeprefix("whatsapp:"))
        return f"+{digits}" if digits else ""

