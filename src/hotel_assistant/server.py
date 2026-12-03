"""Webhook server lifecycle."""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import Callable

import uvicorn

from hotel_assistant.application import build_cloudbeds, build_database, build_runtime
from hotel_assistant.channel.sender import TwilioSender
from hotel_assistant.channel.webhook import create_webhook_app
from hotel_assistant.config import Settings
from hotel_assistant.persistence.database import Database
from hotel_assistant.worker import MessageWorker

LOGGER = logging.getLogger(__name__)


def serve(settings: Settings) -> None:
    settings.validate_for_service()
    database = build_database(settings)
    discarded_messages = database.discard_unprocessed_messages()
    if discarded_messages:
        LOGGER.info("Discarded stale inbound messages: count=%d", discarded_messages)
    cloudbeds = build_cloudbeds(settings)
    components = build_runtime(settings, database, cloudbeds)
    if components.indexer is not None:
        components.indexer.reindex_if_changed()
        if not database.get_rag_chunks():
            raise RuntimeError("The official hotel document has no indexable content.")
    send_message: Callable[[str, str], str]
    if settings.test_mode:
        def send_test_message(_recipient: str, body: str) -> str:
            print(json.dumps({"from": "assistant", "body": body}), flush=True)
            return f"test-{uuid.uuid4()}"

        send_message = send_test_message
    else:
        token = settings.twilio_auth_token
        if (
            token is None
            or settings.twilio_account_sid is None
            or settings.twilio_whatsapp_from is None
        ):
            raise ValueError("Twilio sender configuration is incomplete.")
        send_message = TwilioSender(
            settings.twilio_account_sid, token, settings.twilio_whatsapp_from
        ).send
    worker = MessageWorker(settings, database, components, send_message)
    worker_thread = threading.Thread(target=worker.run, name="message-worker", daemon=True)
    worker_thread.start()
    LOGGER.info(
        "Hotel assistant started mode=%s listener=%s:%s",
        "test" if settings.test_mode else ("rag" if settings.use_rag else "fine-tuned"),
        settings.host,
        settings.port,
    )
    if settings.test_mode:
        print(json.dumps({"status": "started", "mode": "test"}), flush=True)
        try:
            _run_terminal_input(settings, database)
        finally:
            worker.stop()
            worker_thread.join(timeout=5)
        return
    app = create_webhook_app(settings, database)
    print(
        json.dumps(
            {
                "status": "started",
                "mode": "rag" if settings.use_rag else "fine_tuned",
                "listener": f"{settings.host}:{settings.port}",
            }
        ),
        flush=True,
    )
    try:
        uvicorn.run(
            app,
            host=settings.host,
            port=settings.port,
            proxy_headers=True,
            forwarded_allow_ips=settings.trusted_proxy_ips,
            log_config=None,
        )
    finally:
        worker.stop()
        worker_thread.join(timeout=5)


def _run_terminal_input(settings: Settings, database: Database) -> None:
    print("Test mode ready. Type a message and press Enter (Ctrl+Z, Enter to stop).", flush=True)
    while True:
        try:
            body = input("> ").strip()
        except EOFError:
            return
        if not body:
            continue
        now = time.time()
        message_sid = f"test-{uuid.uuid4()}"
        database.enqueue_message(
            message_sid,
            settings.test_phone,
            body,
            now,
            now + settings.message_buffer_seconds,
        )
        _wait_for_message(database, message_sid)


def _wait_for_message(database: Database, message_sid: str, poll_interval: float = 0.25) -> None:
    """Block until the worker finishes the message so the prompt reappears after the reply."""
    while database.get_message_status(message_sid) in ("pending", "processing"):
        time.sleep(poll_interval)

