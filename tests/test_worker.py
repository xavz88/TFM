from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from langchain_core.tools import StructuredTool
from pydantic import BaseModel

from hotel_assistant.config import Settings
from hotel_assistant.core.graph import AgentGraph
from hotel_assistant.persistence.database import Database
from hotel_assistant.worker import MessageWorker


class ToolArgs(BaseModel):
    query: str


class FakeRunner:
    def __init__(self) -> None:
        self.outputs = iter([
            # Split step (FR-03): the plan's request text must not be logged either.
            '{"requests":[{"request":"PRIVATE_PLANNED_REQUEST","type":"other"}]}',
            '{"tool":"lookup","arguments":{"query":"PRIVATE_TOOL_ARGUMENT"}}',
            '{"final":"PRIVATE_REPLY"}',
        ])

    def complete(
        self,
        prompt: str,
        *,
        json_mode: bool = False,
        schema: dict[str, Any] | None = None,
    ) -> str:
        return next(self.outputs)


class WorkerLoggingTests(unittest.TestCase):
    def test_batch_and_agent_lifecycle_logs_do_not_expose_conversation(self) -> None:
        def lookup(query: str) -> dict[str, str]:
            return {"fact": "PRIVATE_TOOL_RESULT"}

        tool = StructuredTool.from_function(
            lookup, name="lookup", description="Look up a fact.", args_schema=ToolArgs
        )
        agent = AgentGraph(FakeRunner(), {"lookup": tool}, front_desk_contact="Front desk")
        components = MagicMock()
        components.create_agent.return_value = agent
        send_message = MagicMock(return_value="SM-outgoing")
        with tempfile.TemporaryDirectory() as temp_dir:
            database = Database(Path(temp_dir) / "worker.sqlite3")
            worker = MessageWorker(
                Settings(_env_file=None), database, components, send_message
            )
            with self.assertLogs("hotel_assistant", level="INFO") as logs:
                worker._process(
                    "whatsapp:+34910000000",
                    [{"message_sid": "SM-incoming", "body": "PRIVATE_GUEST_MESSAGE"}],
                )

        output = "\n".join(logs.output)
        self.assertIn("Agent processing started", output)
        self.assertIn("Request split finished", output)
        self.assertIn("types=['other']", output)
        self.assertIn("LLM evaluation started", output)
        self.assertIn("iteration=1", output)
        self.assertIn("iteration=2", output)
        self.assertIn("Tool started:", output)
        self.assertIn("tool=lookup", output)
        self.assertIn("Response persisted", output)
        self.assertIn("WhatsApp response sent", output)
        for secret in (
            "+34910000000",
            "PRIVATE_GUEST_MESSAGE",
            "PRIVATE_PLANNED_REQUEST",
            "PRIVATE_TOOL_ARGUMENT",
            "PRIVATE_TOOL_RESULT",
            "PRIVATE_REPLY",
        ):
            self.assertNotIn(secret, output)
        send_message.assert_called_once_with("whatsapp:+34910000000", "PRIVATE_REPLY")

    def test_agent_failure_logs_error_type_without_sensitive_exception_text(self) -> None:
        components = MagicMock()
        components.create_agent.side_effect = ValueError("PRIVATE_ERROR_DETAIL")
        send_message = MagicMock(return_value="SM-outgoing")
        with tempfile.TemporaryDirectory() as temp_dir:
            worker = MessageWorker(
                Settings(_env_file=None, front_desk_contact="Front desk"),
                Database(Path(temp_dir) / "worker.sqlite3"),
                components,
                send_message,
            )
            with self.assertLogs("hotel_assistant.worker", level="INFO") as logs:
                worker._process(
                    "whatsapp:+34910000000",
                    [{"message_sid": "SM-incoming", "body": "Hello"}],
                )

        output = "\n".join(logs.output)
        self.assertIn("Local agent invocation failed", output)
        self.assertIn("error_type=ValueError", output)
        self.assertNotIn("PRIVATE_ERROR_DETAIL", output)
        self.assertIn("Front desk", send_message.call_args.args[1])

    def test_oversized_response_is_capped_before_saving_and_sending(self) -> None:
        components = MagicMock()
        components.create_agent.return_value.invoke.return_value = "Sentence number one. " * 200
        send_message = MagicMock(return_value="SM-outgoing")
        with tempfile.TemporaryDirectory() as temp_dir:
            database = Database(Path(temp_dir) / "worker.sqlite3")
            worker = MessageWorker(Settings(_env_file=None), database, components, send_message)
            worker._process(
                "whatsapp:+34910000000", [{"message_sid": "SM-incoming", "body": "Hello"}]
            )
            session = database.get_or_create_session("+34910000000")
            saved = database.recent_messages(session["session_id"], 8)

        sent = send_message.call_args.args[1]
        self.assertLessEqual(len(sent), 1600)
        self.assertTrue(sent.endswith("one."))
        self.assertIn(sent, [str(item.get("content", "")) for item in saved])

    def test_names_and_reservation_ids_pass_without_language_classification(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            components = MagicMock()
            message = "My name is María and my reservation ID is ABC12345."
            response = "Hello María, I will check reservation ABC12345."
            components.create_agent.return_value.invoke.return_value = response
            send_message = MagicMock(return_value="SM-outgoing")
            database = Database(Path(temp_dir) / "worker.sqlite3")
            worker = MessageWorker(
                Settings(_env_file=None),
                database,
                components,
                send_message,
            )
            worker._process(
                "whatsapp:+34910000000",
                [{"message_sid": "SM-incoming", "body": message}],
            )
            self.assertEqual(components.create_agent.call_args.args[2], message)
            self.assertEqual(
                components.create_agent.return_value.invoke.call_args.kwargs["user_input"],
                message,
            )
            components.runner.complete.assert_not_called()
            send_message.assert_called_once_with("whatsapp:+34910000000", response)
            turn = database.get_turn(database.list_turns(1)[0]["turn_id"])
            self.assertIsNotNone(turn)
            self.assertEqual(turn["assistant_response"], response)

    def test_verified_reservation_context_is_passed_to_agent_for_phone(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            components = MagicMock()
            components.create_agent.return_value.invoke.return_value = "Your check-in is Dec 1."
            send_message = MagicMock(return_value="SM-outgoing")
            database = Database(Path(temp_dir) / "worker.sqlite3")
            session = database.get_or_create_session("+34910000000")
            database.verify_reservation(
                session["session_id"], "R1", time.time(), guest_name="Guest"
            )
            worker = MessageWorker(
                Settings(_env_file=None),
                database,
                components,
                send_message,
            )
            worker._process(
                "whatsapp:+34910000000",
                [{"message_sid": "SM-incoming", "body": "What is my check-in date?"}],
            )
            self.assertEqual(
                components.create_agent.return_value.invoke.call_args.kwargs["tools_context"],
                {
                    "verified_for_phone": True,
                    "reservation_id": "R1",
                    "last_name": "Guest",
                },
            )


if __name__ == "__main__":
    unittest.main()
