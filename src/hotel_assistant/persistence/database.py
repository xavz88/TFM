"""Versioned SQLite persistence for conversations and durable runtime state."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 2


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class Database:
    """SQLite source of truth; each operation gets its own connection."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.connection() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            row = connection.execute(
                "SELECT value FROM metadata WHERE key = 'schema_version'"
            ).fetchone()
            if row is not None and int(row["value"]) not in {1, SCHEMA_VERSION}:
                raise RuntimeError(
                    f"Unsupported database schema version {row['value']}; "
                    f"expected 1 or {SCHEMA_VERSION}."
                )
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    sender_phone TEXT NOT NULL UNIQUE,
                    language TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS turns (
                    turn_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id),
                    sender_phone TEXT NOT NULL,
                    input_message TEXT NOT NULL,
                    assistant_response TEXT NOT NULL,
                    use_rag INTEGER NOT NULL CHECK (use_rag IN (0, 1)),
                    timestamp TEXT NOT NULL,
                    is_correct_answer INTEGER NULL CHECK (is_correct_answer IN (0, 1))
                );
                CREATE INDEX IF NOT EXISTS turns_session_time
                    ON turns(session_id, timestamp);
                CREATE TABLE IF NOT EXISTS inbound_messages (
                    message_sid TEXT PRIMARY KEY,
                    sender_phone TEXT NOT NULL,
                    body TEXT NOT NULL,
                    received_at REAL NOT NULL,
                    process_after REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending', 'processing', 'done', 'failed')),
                    error TEXT
                );
                CREATE INDEX IF NOT EXISTS inbound_due
                    ON inbound_messages(status, process_after, sender_phone);
                CREATE TABLE IF NOT EXISTS verifications (
                    session_id TEXT NOT NULL REFERENCES sessions(session_id),
                    reservation_id TEXT NOT NULL,
                    guest_name TEXT,
                    verified_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    PRIMARY KEY(session_id, reservation_id)
                );
                CREATE TABLE IF NOT EXISTS identity_candidates (
                    session_id TEXT NOT NULL REFERENCES sessions(session_id),
                    reservation_id TEXT NOT NULL,
                    check_in TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    PRIMARY KEY(session_id, reservation_id)
                );
                CREATE TABLE IF NOT EXISTS rag_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    source_revision TEXT NOT NULL,
                    heading_path TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    embedding_version TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS curated_pairs (
                    turn_id TEXT PRIMARY KEY REFERENCES turns(turn_id),
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    approved_at TEXT NOT NULL
                );
                """
            )
            verification_columns = {
                column["name"]
                for column in connection.execute("PRAGMA table_info(verifications)")
            }
            if "guest_name" not in verification_columns:
                connection.execute("ALTER TABLE verifications ADD COLUMN guest_name TEXT")
            connection.execute(
                "INSERT OR REPLACE INTO metadata(key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )

    def discard_unprocessed_messages(self) -> int:
        with self.connection() as connection:
            cursor = connection.execute(
                """UPDATE inbound_messages
                   SET status = 'failed', error = 'discarded_on_restart'
                   WHERE status IN ('pending', 'processing')"""
            )
            return cursor.rowcount

    def get_or_create_session(self, sender_phone: str) -> dict[str, Any]:
        now = utc_now()
        with self.connection() as connection:
            row = connection.execute(
                "SELECT * FROM sessions WHERE sender_phone = ?", (sender_phone,)
            ).fetchone()
            if row is None:
                session_id = str(uuid.uuid4())
                connection.execute(
                    """INSERT INTO sessions(session_id, sender_phone, created_at, updated_at)
                       VALUES (?, ?, ?, ?)""",
                    (session_id, sender_phone, now, now),
                )
                row = connection.execute(
                    "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
                ).fetchone()
            return dict(row)

    def recent_messages(self, session_id: str, limit: int = 8) -> list[dict[str, str]]:
        target = max(1, limit)
        with self.connection() as connection:
            turns = connection.execute(
                """SELECT input_message, assistant_response FROM turns
                   WHERE session_id = ? ORDER BY timestamp DESC LIMIT ?""",
                (session_id, target * 3),
            ).fetchall()
        unique_turns: list[sqlite3.Row] = []
        seen_responses: set[str] = set()
        for turn in turns:
            response_key = str(turn["assistant_response"]).strip()
            if response_key in seen_responses:
                continue
            seen_responses.add(response_key)
            unique_turns.append(turn)
            if len(unique_turns) * 2 >= target:
                break
        messages: list[dict[str, str]] = []
        for turn in reversed(unique_turns):
            messages.extend(
                [
                    {"role": "user", "content": turn["input_message"]},
                    {"role": "assistant", "content": turn["assistant_response"]},
                ]
            )
        return messages[-target:]

    def save_turn(
        self,
        session_id: str,
        sender_phone: str,
        input_message: str,
        assistant_response: str,
        use_rag: bool,
    ) -> str:
        turn_id = str(uuid.uuid4())
        with self.connection() as connection:
            connection.execute(
                """INSERT INTO turns
                   (turn_id, session_id, sender_phone, input_message, assistant_response,
                    use_rag, timestamp, is_correct_answer)
                   VALUES (?, ?, ?, ?, ?, ?, ?, NULL)""",
                (
                    turn_id,
                    session_id,
                    sender_phone,
                    input_message,
                    assistant_response,
                    int(use_rag),
                    utc_now(),
                ),
            )
        return turn_id

    def enqueue_message(
        self,
        message_sid: str,
        sender_phone: str,
        body: str,
        received_at: float,
        process_after: float,
    ) -> bool:
        with self.connection() as connection:
            cursor = connection.execute(
                """INSERT OR IGNORE INTO inbound_messages
                   (message_sid, sender_phone, body, received_at, process_after)
                   VALUES (?, ?, ?, ?, ?)""",
                (message_sid, sender_phone, body, received_at, process_after),
            )
            if cursor.rowcount:
                connection.execute(
                    """UPDATE inbound_messages SET process_after = ?
                       WHERE sender_phone = ? AND status = 'pending'""",
                    (process_after, sender_phone),
                )
            return cursor.rowcount == 1

    def claim_due_batch(self, now: float) -> tuple[str, list[dict[str, Any]]] | None:
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """SELECT sender_phone FROM inbound_messages
                   WHERE status = 'pending'
                   GROUP BY sender_phone
                   HAVING MAX(process_after) <= ?
                   ORDER BY MIN(received_at) LIMIT 1""",
                (now,),
            ).fetchone()
            if row is None:
                return None
            sender = str(row["sender_phone"])
            messages = connection.execute(
                """SELECT message_sid, body, received_at FROM inbound_messages
                   WHERE sender_phone = ? AND status = 'pending'
                   ORDER BY received_at""",
                (sender,),
            ).fetchall()
            connection.execute(
                """UPDATE inbound_messages SET status = 'processing'
                   WHERE sender_phone = ? AND status = 'pending'""",
                (sender,),
            )
            return sender, [dict(message) for message in messages]

    def finish_batch(self, message_sids: Sequence[str], error: str | None = None) -> None:
        if not message_sids:
            return
        status = "failed" if error else "done"
        with self.connection() as connection:
            connection.executemany(
                """UPDATE inbound_messages SET status = ?, error = ?
                   WHERE message_sid = ? AND status = 'processing'""",
                [(status, error, message_sid) for message_sid in message_sids],
            )

    def get_message_status(self, message_sid: str) -> str | None:
        with self.connection() as connection:
            row = connection.execute(
                "SELECT status FROM inbound_messages WHERE message_sid = ?",
                (message_sid,),
            ).fetchone()
        return None if row is None else str(row["status"])

    def is_verified(self, session_id: str, reservation_id: str, now: float) -> bool:
        with self.connection() as connection:
            row = connection.execute(
                """SELECT 1 FROM verifications
                   WHERE session_id = ? AND reservation_id = ? AND expires_at > ?""",
                (session_id, reservation_id, now),
            ).fetchone()
        return row is not None

    def verify_reservation(
        self,
        session_id: str,
        reservation_id: str,
        verified_at: float,
        guest_name: str | None = None,
    ) -> None:
        normalized_name = guest_name.strip() if guest_name and guest_name.strip() else None
        with self.connection() as connection:
            connection.execute(
                """INSERT INTO verifications
                   (session_id, reservation_id, guest_name, verified_at, expires_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(session_id, reservation_id) DO UPDATE SET
                   guest_name = COALESCE(excluded.guest_name, verifications.guest_name),
                   verified_at = excluded.verified_at,
                   expires_at = excluded.expires_at""",
                (
                    session_id,
                    reservation_id,
                    normalized_name,
                    verified_at,
                    verified_at + 24 * 60 * 60,
                ),
            )

    def get_verified_reservations(self, session_id: str, now: float) -> list[dict[str, Any]]:
        with self.connection() as connection:
            rows = connection.execute(
                """SELECT reservation_id, guest_name, verified_at, expires_at
                   FROM verifications
                   WHERE session_id = ? AND expires_at > ?
                   ORDER BY verified_at DESC""",
                (session_id, now),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_identity_candidates(
        self, session_id: str, candidates: Sequence[dict[str, str]], now: float
    ) -> None:
        with self.connection() as connection:
            connection.execute(
                "DELETE FROM identity_candidates WHERE session_id = ?", (session_id,)
            )
            connection.executemany(
                """INSERT INTO identity_candidates(session_id, reservation_id, check_in, expires_at)
                   VALUES (?, ?, ?, ?)""",
                [
                    (session_id, item["reservation_id"], item["check_in"], now + 15 * 60)
                    for item in candidates
                ],
            )

    def is_identity_candidate(
        self, session_id: str, reservation_id: str, now: float
    ) -> bool:
        with self.connection() as connection:
            row = connection.execute(
                """SELECT 1 FROM identity_candidates WHERE session_id = ?
                   AND reservation_id = ? AND expires_at > ?""",
                (session_id, reservation_id, now),
            ).fetchone()
        return row is not None

    def clear_identity_candidates(self, session_id: str) -> None:
        with self.connection() as connection:
            connection.execute(
                "DELETE FROM identity_candidates WHERE session_id = ?", (session_id,)
            )

    def replace_rag_chunks(
        self,
        source_revision: str,
        chunks: Sequence[dict[str, Any]],
        embedding_version: str,
    ) -> None:
        with self.connection() as connection:
            connection.execute("DELETE FROM rag_chunks")
            connection.executemany(
                """INSERT INTO rag_chunks
                   (chunk_id, source_revision, heading_path, content, embedding, embedding_version)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                [
                    (
                        str(chunk["chunk_id"]),
                        source_revision,
                        str(chunk["heading_path"]),
                        str(chunk["content"]),
                        json.dumps(chunk["embedding"]),
                        embedding_version,
                    )
                    for chunk in chunks
                ],
            )

    def get_rag_chunks(self) -> list[dict[str, Any]]:
        with self.connection() as connection:
            rows = connection.execute("SELECT * FROM rag_chunks").fetchall()
        chunks = [dict(row) for row in rows]
        for chunk in chunks:
            chunk["embedding"] = json.loads(chunk["embedding"])
        return chunks

    def review_turn(self, turn_id: str, correct: bool) -> None:
        with self.connection() as connection:
            turn = connection.execute(
                "SELECT input_message, assistant_response FROM turns WHERE turn_id = ?",
                (turn_id,),
            ).fetchone()
            if turn is None:
                raise KeyError(f"Unknown turn ID: {turn_id}")
            connection.execute(
                "UPDATE turns SET is_correct_answer = ? WHERE turn_id = ?",
                (int(correct), turn_id),
            )
            if correct:
                connection.execute(
                    """INSERT OR IGNORE INTO curated_pairs
                       (turn_id, question, answer, approved_at) VALUES (?, ?, ?, ?)""",
                    (turn_id, turn["input_message"], turn["assistant_response"], utc_now()),
                )
            else:
                connection.execute("DELETE FROM curated_pairs WHERE turn_id = ?", (turn_id,))

    def list_turns(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connection() as connection:
            rows = connection.execute(
                """SELECT turn_id, timestamp, use_rag, is_correct_answer
                   FROM turns ORDER BY timestamp DESC LIMIT ?""",
                (max(1, min(limit, 500)),),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_turn(self, turn_id: str) -> dict[str, Any] | None:
        with self.connection() as connection:
            row = connection.execute(
                """SELECT turn_id, session_id, sender_phone, input_message,
                   assistant_response, use_rag, timestamp, is_correct_answer
                   FROM turns WHERE turn_id = ?""",
                (turn_id,),
            ).fetchone()
        return dict(row) if row else None

    def export_curated_pairs(self) -> list[dict[str, str]]:
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT question, answer FROM curated_pairs ORDER BY approved_at"
            ).fetchall()
        return [dict(row) for row in rows]

