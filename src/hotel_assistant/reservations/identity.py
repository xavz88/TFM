"""Guest phone normalization and verified reservation flow."""

from __future__ import annotations

import re
import time
from typing import Any

from pydantic import BaseModel, Field, field_validator

from hotel_assistant.core.tool_registry import ToolExecutionError
from hotel_assistant.persistence.database import Database
from hotel_assistant.reservations.cloudbeds import CloudbedsClient


def _coerce_reservation_id(value: object) -> object:
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return value


class FindReservationArgs(BaseModel):
    reservation_id: str | None = None
    last_name: str | None = Field(
        default=None,
        description="Primary guest's full name or last name.",
    )
    email: str | None = None

    @field_validator("reservation_id", mode="before")
    @classmethod
    def coerce_reservation_id(cls, value: object) -> object:
        return _coerce_reservation_id(value)


class GetReservationArgs(BaseModel):
    reservation_id: str | None = None
    last_name: str | None = Field(
        default=None,
        description="Primary guest's name as the guest wrote it (full name or last name).",
    )

    @field_validator("reservation_id", mode="before")
    @classmethod
    def coerce_reservation_id(cls, value: object) -> object:
        return _coerce_reservation_id(value)


class GetItemsArgs(BaseModel):
    reservation_id: str | None = None

    @field_validator("reservation_id", mode="before")
    @classmethod
    def coerce_reservation_id(cls, value: object) -> object:
        return _coerce_reservation_id(value)


def normalize_phone(value: str) -> str:
    """Normalize a WhatsApp address to a leading-plus international number."""
    number = value.removeprefix("whatsapp:").strip()
    digits = re.sub(r"\D", "", number)
    if not digits:
        raise ValueError("The sender phone number is invalid.")
    return f"+{digits}"


class IdentityService:
    def __init__(self, database: Database, cloudbeds: CloudbedsClient) -> None:
        self.database = database
        self.cloudbeds = cloudbeds

    def find_and_verify(
        self,
        session_id: str,
        sender_phone: str,
        args: FindReservationArgs,
    ) -> dict[str, Any]:
        now = time.time()
        provided_name = args.last_name
        if args.reservation_id:
            if self.database.is_verified(session_id, args.reservation_id, now):
                return {"verified": True, "reservation_id": args.reservation_id}
            if self.database.is_identity_candidate(session_id, args.reservation_id, now):
                self.database.verify_reservation(
                    session_id, args.reservation_id, now, guest_name=provided_name
                )
                self.database.clear_identity_candidates(session_id)
                return {"verified": True, "reservation_id": args.reservation_id}
            if not provided_name and not args.email:
                return {
                    "verified": False,
                    "message": "Please provide the primary guest's full name, last name, or email address.",
                }
            verified = self.cloudbeds.verify_reservation_identity(
                args.reservation_id, last_name=provided_name, email=args.email
            )
            if not verified:
                return {"verified": False, "message": "Details did not match. Please try again."}
            self.database.verify_reservation(
                session_id, args.reservation_id, time.time(), guest_name=provided_name
            )
            return {"verified": True, "reservation_id": args.reservation_id}

        verified_reservations = self.database.get_verified_reservations(session_id, now)
        if verified_reservations:
            primary = verified_reservations[0]
            result: dict[str, Any] = {
                "verified": True,
                "reservation_id": str(primary["reservation_id"]),
            }
            if primary.get("guest_name"):
                result["last_name"] = str(primary["guest_name"])
            if len(verified_reservations) > 1:
                result["verified_reservations"] = [
                    str(item["reservation_id"]) for item in verified_reservations
                ]
            return result

        matches = self.cloudbeds.find_reservations(sender_phone)
        if len(matches) == 1:
            reservation_id = str(matches[0].get("reservationID", matches[0].get("reservationId", "")))
            if not reservation_id:
                raise ToolExecutionError("Cloudbeds returned malformed reservation data.")
            self.database.verify_reservation(session_id, reservation_id, time.time())
            return {"verified": True, "reservation_id": reservation_id}
        if len(matches) > 1:
            identifiers = []
            for record in matches:
                candidate_id = record.get("reservationID", record.get("reservationId"))
                check_in = record.get("startDate", record.get("checkIn", ""))
                if candidate_id:
                    identifiers.append(
                        {"reservation_id": str(candidate_id), "check_in": str(check_in)}
                    )
            if identifiers:
                self.database.save_identity_candidates(session_id, identifiers, time.time())
            return {"verified": False, "multiple_matches": identifiers}
        return {
            "verified": False,
            "message": "Please provide your reservation ID and the primary guest's last name or email.",
        }

    def require_verified(self, session_id: str, reservation_id: str) -> None:
        if not self.database.is_verified(session_id, reservation_id, time.time()):
            raise ToolExecutionError("Verify the reservation holder before accessing this reservation.")

    def resolve_verified_reservation(
        self, session_id: str, reservation_id: str | None = None
    ) -> str:
        candidate = reservation_id.strip() if reservation_id else ""
        if candidate:
            self.require_verified(session_id, candidate)
            return candidate
        verified = self.database.get_verified_reservations(session_id, time.time())
        if not verified:
            raise ToolExecutionError("Verify the reservation holder before accessing this reservation.")
        return str(verified[0]["reservation_id"])

