"""FastAPI webhook adapter limited to authentication, parsing, and durable enqueue."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
from urllib.parse import parse_qs

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from twilio.request_validator import RequestValidator

from hotel_assistant.config import Settings
from hotel_assistant.persistence.database import Database

LOGGER = logging.getLogger(__name__)
WEBHOOK_PATH = "/webhook/whatsapp"


def create_webhook_app(settings: Settings, database: Database) -> FastAPI:
    token = settings.twilio_auth_token
    if not token:
        raise ValueError("Twilio auth token must be configured.")
    validator = RequestValidator(token.get_secret_value())

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://([a-zA-Z0-9-]+\.)?(ngrok-free\.app|ngrok\.io)$",
        allow_credentials=False,
        allow_methods=["POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Twilio-Signature"],
    )

    @app.post(WEBHOOK_PATH)
    async def receive_webhook(request: Request) -> JSONResponse:
        LOGGER.info("Webhook request received")
        content_length = request.headers.get("content-length")
        try:
            length = int(content_length or "0")
        except ValueError:
            LOGGER.warning("Webhook rejected: invalid content length")
            return JSONResponse({"error": "invalid_content_length"}, status_code=400)
        if length <= 0 or length > 65536:
            LOGGER.warning("Webhook rejected: invalid request size")
            return JSONResponse({"error": "invalid_request_size"}, status_code=400)

        try:
            raw_body = await request.body()
            fields = parse_qs(raw_body.decode("utf-8"), keep_blank_values=True)
        except (UnicodeDecodeError, ValueError):
            LOGGER.warning("Webhook rejected: invalid form body")
            return JSONResponse({"error": "invalid_form_body"}, status_code=400)
        params = {key: values[-1] for key, values in fields.items()}
        signature = request.headers.get("x-twilio-signature", "")
        request_url = _public_request_url(settings, request)
        if not signature or not validator.validate(request_url, params, signature):
            LOGGER.warning("Webhook rejected: invalid or missing Twilio signature")
            return JSONResponse({"error": "invalid_signature"}, status_code=403)

        message_sid = params.get("MessageSid", "")
        sender = params.get("From", "")
        body = params.get("Body", "")
        if not message_sid or not sender or not body:
            LOGGER.warning("Webhook rejected: missing message fields")
            return JSONResponse({"error": "missing_message_fields"}, status_code=400)

        now = time.time()
        try:
            enqueued = await asyncio.to_thread(
                database.enqueue_message,
                message_sid,
                sender,
                body,
                now,
                now + settings.message_buffer_seconds,
            )
        except sqlite3.Error:
            LOGGER.exception("Could not durably enqueue inbound webhook")
            return JSONResponse({"error": "temporarily_unavailable"}, status_code=503)
        if enqueued:
            LOGGER.info(
                "Twilio signature validated; message queued with %.1fs buffer",
                settings.message_buffer_seconds,
            )
        else:
            LOGGER.info("Twilio signature validated; duplicate message already queued")
        return JSONResponse({"status": "accepted"}, status_code=200)

    return app


def _public_request_url(settings: Settings, request: Request) -> str:
    suffix = request.url.path
    if request.url.query:
        suffix = f"{suffix}?{request.url.query}"
    if settings.public_base_url:
        return f"{settings.public_base_url.rstrip('/')}{suffix}"
    return str(request.url)

