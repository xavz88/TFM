from __future__ import annotations

import sqlite3
import tempfile
import time
import unittest
from pathlib import Path

from hotel_assistant.persistence.database import Database


class DatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Database(Path(self.temp_dir.name) / "test.sqlite3")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_turn_history_review_and_curation(self) -> None:
        session = self.database.get_or_create_session("+34910000000")
        turn_id = self.database.save_turn(
            session["session_id"], "+34910000000", "Question", "Answer", True
        )
        self.assertEqual(self.database.recent_messages(session["session_id"], 8), [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
        ])
        self.assertIsNone(self.database.get_turn(turn_id)["is_correct_answer"])

        self.database.review_turn(turn_id, True)
        self.database.review_turn(turn_id, True)
        self.assertEqual(
            self.database.export_curated_pairs(), [{"question": "Question", "answer": "Answer"}]
        )
        self.database.review_turn(turn_id, False)
        self.assertEqual(self.database.export_curated_pairs(), [])

    def test_duplicate_messages_are_idempotent_and_batch_waits_for_quiet_window(self) -> None:
        now = time.time()
        self.assertTrue(
            self.database.enqueue_message("SM1", "+34910000000", "one", now, now + 3)
        )
        self.assertFalse(
            self.database.enqueue_message("SM1", "+34910000000", "duplicate", now, now + 3)
        )
        self.assertTrue(
            self.database.enqueue_message("SM2", "+34910000000", "two", now + 1, now + 4)
        )
        self.assertIsNone(self.database.claim_due_batch(now + 3.5))
        batch = self.database.claim_due_batch(now + 4)
        self.assertIsNotNone(batch)
        sender, messages = batch
        self.assertEqual(sender, "+34910000000")
        self.assertEqual([message["body"] for message in messages], ["one", "two"])
        self.database.finish_batch([message["message_sid"] for message in messages])
        self.assertIsNone(self.database.claim_due_batch(now + 10))

    def test_discard_unprocessed_messages_prevents_replay_after_restart(self) -> None:
        now = time.time()
        self.database.enqueue_message("SM-pending", "+34910000000", "pending", now, now)
        self.database.enqueue_message(
            "SM-processing", "+34910000001", "processing", now, now
        )
        claimed = self.database.claim_due_batch(now)
        self.assertIsNotNone(claimed)

        self.assertEqual(self.database.discard_unprocessed_messages(), 2)
        self.assertIsNone(self.database.claim_due_batch(float("inf")))

    def test_verification_expiry_survives_database_reads(self) -> None:
        session = self.database.get_or_create_session("+34910000000")
        now = time.time()
        self.database.verify_reservation(session["session_id"], "R1", now)
        self.assertTrue(self.database.is_verified(session["session_id"], "R1", now + 10))
        self.assertFalse(
            self.database.is_verified(session["session_id"], "R1", now + 24 * 60 * 60 + 1)
        )

    def test_recent_messages_deduplicates_repeated_assistant_responses(self) -> None:
        session = self.database.get_or_create_session("+34910000001")
        sid = session["session_id"]
        self.database.save_turn(sid, "+34910000001", "Check-in time?", "Check-in is at 15:00.", True)
        self.database.save_turn(sid, "+34910000001", "What is my balance?", "The room name is 'Standard Room 1'.", True)
        self.database.save_turn(sid, "+34910000001", "What are my dates?", "The room name is 'Standard Room 1'.", True)
        self.database.save_turn(sid, "+34910000001", "What is my room?", "The room name is 'Standard Room 1'.", True)

        messages = self.database.recent_messages(sid, 8)
        assistant_replies = [m["content"] for m in messages if m["role"] == "assistant"]
        self.assertEqual(
            assistant_replies,
            ["Check-in is at 15:00.", "The room name is 'Standard Room 1'."],
        )
        self.assertEqual(
            [m["content"] for m in messages if m["role"] == "user"],
            ["Check-in time?", "What is my room?"],
        )


if __name__ == "__main__":
    unittest.main()

