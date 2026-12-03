"""Operator CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from hotel_assistant.application import build_database
from hotel_assistant.audit.review import ReviewService
from hotel_assistant.config import Settings, get_settings
from hotel_assistant.models.runtime import LlamaCppEmbedder
from hotel_assistant.rag.indexer import RagIndexer
from hotel_assistant.server import serve

LOGGER = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hotel-assistant")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("serve")
    commands.add_parser("index")
    commands.add_parser("status")

    conversations = commands.add_parser("conversations")
    conversation_commands = conversations.add_subparsers(
        dest="conversation_command", required=True
    )
    list_command = conversation_commands.add_parser("list")
    list_command.add_argument("--limit", type=int, default=50)
    show_command = conversation_commands.add_parser("show")
    show_command.add_argument("turn_id")

    review = commands.add_parser("review")
    review.add_argument("turn_id")
    review.add_argument("--correct", choices=("true", "false"), required=True)

    dataset = commands.add_parser("dataset")
    dataset_commands = dataset.add_subparsers(dest="dataset_command", required=True)
    export = dataset_commands.add_parser("export")
    export.add_argument("--output", type=Path, required=True)
    return parser


def _print_json(value: object, stream: TextIO = sys.stdout) -> None:
    print(json.dumps(value, ensure_ascii=False), file=stream)


def _index(settings: Settings) -> dict[str, object]:
    if settings.embedding_model_path is None:
        raise ValueError("EMBEDDING_MODEL_PATH is required for indexing.")
    database = build_database(settings)
    embedder = LlamaCppEmbedder(settings.embedding_model_path)
    indexer = RagIndexer(settings.official_source_path, database, embedder)
    count = indexer.reindex()
    chunks = database.get_rag_chunks()
    return {
        "status": "indexed",
        "source_revision": chunks[0]["source_revision"] if chunks else None,
        "chunk_count": count,
    }


def _status(settings: Settings) -> dict[str, object]:
    database = build_database(settings)
    chunks = database.get_rag_chunks()
    source_exists = settings.official_source_path.is_file()
    if source_exists:
        revision = hashlib.sha256(settings.official_source_path.read_bytes()).hexdigest()
        index_status = (
            "current"
            if chunks and chunks[0]["source_revision"] == revision
            else "stale_or_missing"
        )
    else:
        index_status = "missing_source"

    model_path = settings.base_model_path if settings.use_rag else settings.finetuned_model_path
    model_download_configured = settings.downloads_base_model
    checks = {
        "model_file": model_path is not None and model_path.is_file(),
        "twilio": bool(
            settings.twilio_account_sid
            and settings.twilio_auth_token
            and settings.twilio_whatsapp_from
        ),
        "webhook_auth": bool(settings.twilio_auth_token),
        "cloudbeds": bool(settings.cloudbeds_api_key),
        "front_desk_contact": bool(settings.front_desk_contact),
    }
    # The document search tool is available in both modes, so its inputs are always checked.
    checks["embedding_model_file"] = (
        settings.embedding_model_path is not None
        and settings.embedding_model_path.is_file()
    )
    checks["official_source"] = source_exists
    checks["index_current"] = index_status == "current"
    configured = all(
        value for key, value in checks.items() if key != "model_file"
    ) and (checks["model_file"] or model_download_configured)
    return {
        "status": "configuration_ready" if configured else "configuration_incomplete",
        "mode": "rag" if settings.use_rag else "fine_tuned",
        "checks": checks,
        "model_download_configured": model_download_configured,
        "index_status": index_status,
        "chunk_count": len(chunks),
    }


def _dispatch(args: argparse.Namespace, settings: Settings) -> object:
    if args.command == "serve":
        serve(settings)
        return {"status": "stopped"}
    if args.command == "index":
        return _index(settings)
    if args.command == "status":
        return _status(settings)

    database = build_database(settings)
    if args.command == "conversations":
        if args.conversation_command == "list":
            return {"turns": database.list_turns(args.limit)}
        turn = database.get_turn(args.turn_id)
        if turn is None:
            raise KeyError(f"Unknown turn ID: {args.turn_id}")
        return turn
    if args.command == "review":
        service = ReviewService(database)
        return service.review(args.turn_id, args.correct == "true")
    if args.command == "dataset" and args.dataset_command == "export":
        count = ReviewService(database).export(args.output)
        return {"count": count, "destination": str(args.output)}
    raise ValueError("Unsupported command.")


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parser().parse_args(argv)
    try:
        settings = get_settings()
        result = _dispatch(args, settings)
        if args.command != "serve":
            _print_json(result)
        return 0
    except (ValueError, KeyError) as exc:
        _print_json({"error": "invalid_input", "message": str(exc)}, sys.stderr)
        return 2
    except sqlite3.Error:
        LOGGER.exception("Local database operation failed")
        _print_json({"error": "persistence_failure", "message": "A local database operation failed."}, sys.stderr)
        return 4
    except (OSError, RuntimeError) as exc:
        LOGGER.exception("Operation could not be completed")
        _print_json({"error": "operation_failed", "message": str(exc)}, sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())

