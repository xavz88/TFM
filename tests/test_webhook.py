from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from urllib.parse import urlencode

import httpx
from pydantic import SecretStr
from twilio.request_validator import RequestValidator

from hotel_assistant.channel.webhook import create_webhook_app
from hotel_assistant.config import Settings
from hotel_assistant.persistence.database import Database


class WebhookTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Database(Path(self.temp_dir.name) / "webhook.sqlite3")
        self.settings = Settings(
            _env_file=None,
            twilio_auth_token=SecretStr("twilio-test-token"),
            public_base_url="https://hotel.ngrok-free.app",
            message_buffer_seconds=1,
        )
        self.app = create_webhook_app(self.settings, self.database)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_valid_twilio_request_is_durably_enqueued_before_ack(self) -> None:
        async def send() -> httpx.Response:
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url="https://testserver") as client:
                body = {
                    "MessageSid": "SM-test",
                    "From": "whatsapp:+34910000000",
                    "Body": "Hello",
                }
                signature = RequestValidator("twilio-test-token").compute_signature(
                    "https://hotel.ngrok-free.app/webhook/whatsapp", body
                )
                return await client.post(
                    "/webhook/whatsapp",
                    content=urlencode(body),
                    headers={
                        "Content-Type": "application/x-www-form-urlencoded",
                        "X-Twilio-Signature": signature,
                    },
                )

        with self.assertLogs("hotel_assistant.channel.webhook", level="INFO") as logs:
            response = asyncio.run(send())
        self.assertEqual(response.status_code, 200)
        self.assertIn("Webhook request received", "\n".join(logs.output))
        self.assertIn("message queued", "\n".join(logs.output))
        self.assertNotIn("+34910000000", "\n".join(logs.output))
        self.assertNotIn("Hello", "\n".join(logs.output))
        batch = self.database.claim_due_batch(float("inf"))
        self.assertIsNotNone(batch)
        self.assertEqual(batch[1][0]["message_sid"], "SM-test")

    def test_invalid_or_missing_signature_does_not_enqueue(self) -> None:
        async def send() -> tuple[httpx.Response, httpx.Response]:
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url="https://testserver") as client:
                body = urlencode(
                    {
                        "MessageSid": "SM-invalid",
                        "From": "whatsapp:+34910000000",
                        "Body": "Hello",
                    }
                )
                invalid_signature = await client.post(
                    "/webhook/whatsapp",
                    content=body,
                    headers={
                        "Content-Type": "application/x-www-form-urlencoded",
                        "X-Twilio-Signature": "invalid",
                    },
                )
                missing_signature = await client.post(
                    "/webhook/whatsapp",
                    content=body,
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
                return invalid_signature, missing_signature

        invalid_signature, missing_signature = asyncio.run(send())
        self.assertEqual(invalid_signature.status_code, 403)
        self.assertEqual(missing_signature.status_code, 403)
        self.assertIsNone(self.database.claim_due_batch(float("inf")))

    def test_empty_auth_token_cannot_authenticate_requests(self) -> None:
        settings = Settings(_env_file=None, twilio_auth_token=SecretStr(""))
        with self.assertRaisesRegex(ValueError, "Twilio auth token"):
            create_webhook_app(settings, self.database)

    def test_modified_message_with_original_signature_is_rejected(self) -> None:
        async def send() -> httpx.Response:
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url="https://testserver") as client:
                body = {
                    "MessageSid": "SM-tampered",
                    "From": "whatsapp:+34910000000",
                    "Body": "Original",
                }
                signature = RequestValidator("twilio-test-token").compute_signature(
                    "https://hotel.ngrok-free.app/webhook/whatsapp", body
                )
                body["Body"] = "Modified"
                return await client.post(
                    "/webhook/whatsapp",
                    content=urlencode(body),
                    headers={
                        "Content-Type": "application/x-www-form-urlencoded",
                        "X-Twilio-Signature": signature,
                    },
                )

        self.assertEqual(asyncio.run(send()).status_code, 403)
        self.assertIsNone(self.database.claim_due_batch(float("inf")))


if __name__ == "__main__":
    unittest.main()
