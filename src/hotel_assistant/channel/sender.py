"""Twilio outbound messaging adapter."""

from __future__ import annotations

from pydantic import SecretStr
from twilio.rest import Client


class TwilioSender:
    def __init__(
        self, account_sid: str, auth_token: SecretStr, whatsapp_from: str
    ) -> None:
        self._client = Client(account_sid, auth_token.get_secret_value())
        self._whatsapp_from = whatsapp_from if whatsapp_from.startswith("whatsapp:") else f"whatsapp:{whatsapp_from}"

    def send(self, recipient: str, body: str) -> str:
        destination = recipient if recipient.startswith("whatsapp:") else f"whatsapp:{recipient}"
        message = self._client.messages.create(
            from_=self._whatsapp_from,
            to=destination,
            body=body,
        )
        return str(message.sid)

