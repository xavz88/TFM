"""Durable background processing for coalesced inbound messages."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections.abc import Callable

from twilio.base.exceptions import TwilioRestException

from hotel_assistant.config import Settings
from hotel_assistant.core.mode import RuntimeComponents
from hotel_assistant.core.response_limit import limit_response
from hotel_assistant.persistence.database import Database

LOGGER = logging.getLogger(__name__)


class MessageWorker:
    def __init__(
        self,
        settings: Settings,
        database: Database,
        components: RuntimeComponents,
        send_message: Callable[[str, str], str],
        *,
        poll_interval: float = 0.25,
    ) -> None:
        self.settings = settings
        self.database = database
        self.components = components
        self.send_message = send_message
        self.poll_interval = poll_interval
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        while not self._stop.is_set():
            if self.components.indexer is not None:
                try:
                    self.components.indexer.reindex_if_changed()
                except (OSError, RuntimeError, ValueError):
                    LOGGER.exception("Official document indexing failed")
            batch = self.database.claim_due_batch(time.time())
            if batch is None:
                self._stop.wait(self.poll_interval)
                continue
            sender, messages = batch
            LOGGER.info("Message batch dequeued: messages=%d", len(messages))
            message_sids = [str(message["message_sid"]) for message in messages]
            try:
                self._process(sender, messages)
            except (RuntimeError, ValueError, OSError, sqlite3.Error, TwilioRestException) as exc:
                LOGGER.error("Inbound message processing failed: error_type=%s", type(exc).__name__)
                self.database.finish_batch(message_sids, "processing_failed")

    def _process(self, sender: str, messages: list[dict[str, object]]) -> None:
        combined_input = "\n".join(str(message["body"]) for message in messages).strip()
        if not combined_input:
            LOGGER.info("Empty message batch discarded")
            self.database.finish_batch([str(message["message_sid"]) for message in messages])
            return
        normalized_sender = sender.removeprefix("whatsapp:")
        session = self.database.get_or_create_session(normalized_sender)
        history = self.database.recent_messages(session["session_id"], 8)
        LOGGER.info(
            "Agent processing started: session=%s messages=%d history=%d mode=%s",
            session["session_id"],
            len(messages),
            len(history),
            "rag" if self.settings.use_rag else "fine-tuned",
        )
        verified = self.database.get_verified_reservations(session["session_id"], time.time())
        tools_context: dict[str, object] | None = None
        if verified:
            primary = verified[0]
            tools_context = {
                "verified_for_phone": True,
                "reservation_id": str(primary["reservation_id"]),
            }
            if primary.get("guest_name"):
                tools_context["last_name"] = str(primary["guest_name"])
            if len(verified) > 1:
                tools_context["verified_reservations"] = [
                    str(item["reservation_id"]) for item in verified
                ]
        try:
            agent = self.components.create_agent(
                session["session_id"], normalized_sender, combined_input
            )
            response = agent.invoke(
                session_id=session["session_id"],
                sender_phone=normalized_sender,
                user_input=combined_input,
                history=history,
                use_rag=self.settings.use_rag,
                tools_context=tools_context
               # useOldMessages=self.settings.use_old_messages,
            )
        except (RuntimeError, ValueError) as exc:
            LOGGER.error(
                "Local agent invocation failed: session=%s error_type=%s",
                session["session_id"],
                type(exc).__name__,
            )
            response = _runtime_fallback(self.settings.front_desk_contact)
        response = limit_response(response)
        self.database.save_turn(
            session["session_id"],
            normalized_sender,
            combined_input,
            response,
            self.settings.use_rag,
        )
        LOGGER.info("Response persisted: session=%s", session["session_id"])
        LOGGER.info("Sending WhatsApp response: session=%s", session["session_id"])
        self.send_message(sender, response)
        LOGGER.info("WhatsApp response sent: session=%s", session["session_id"])
        self.database.finish_batch([str(message["message_sid"]) for message in messages])
        LOGGER.info("Message batch completed: session=%s", session["session_id"])


def _runtime_fallback(contact: str | None) -> str:
    desk = contact or "the hotel front desk"
    return f"The assistant is temporarily unavailable. Please contact the front desk: {desk}"

