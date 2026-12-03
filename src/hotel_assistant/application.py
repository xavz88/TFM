"""Application composition root."""

from __future__ import annotations

from hotel_assistant.config import Settings
from hotel_assistant.core.mode import RuntimeComponents
from hotel_assistant.persistence.database import Database
from hotel_assistant.reservations.cloudbeds import CloudbedsClient


def build_database(settings: Settings) -> Database:
    return Database(settings.database_path)


def build_cloudbeds(settings: Settings) -> CloudbedsClient:
    return CloudbedsClient(
        settings.cloudbeds_base_url,
        settings.cloudbeds_api_key,
        settings.cloudbeds_property_id,
        settings.request_timeout_seconds,
    )


def build_runtime(
    settings: Settings,
    database: Database,
    cloudbeds: CloudbedsClient,
) -> RuntimeComponents:
    return RuntimeComponents(settings, database, cloudbeds)

