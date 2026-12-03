from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from hotel_assistant.core.tool_registry import decision_schema, describe_tools
from hotel_assistant.core.tools import build_tools
from hotel_assistant.persistence.database import Database


class FakeCloudbeds:
    def find_reservations(self, _phone: str) -> list[dict[str, Any]]:
        return []


class FakeRetriever:
    def retrieve_next(self, query: str, seen_chunk_ids: list[str]) -> dict[str, Any]:
        return {"query": query, "chunk_ids": seen_chunk_ids}


class ToolRegistryTests(unittest.TestCase):
    def test_tool_schemas_are_validated_and_document_tool_is_available(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            database = Database(Path(temp_dir) / "tools.sqlite3")
            session = database.get_or_create_session("+34910000000")
            fine_tuned_tools = build_tools(
                database=database,
                session_id=session["session_id"],
                sender_phone="+34910000000",
                current_message="Can you tell me about the hotel?",
                cloudbeds=FakeCloudbeds(),  # type: ignore[arg-type]
                retriever=FakeRetriever(),  # type: ignore[arg-type]
            )
            rag_tools = build_tools(
                database=database,
                session_id=session["session_id"],
                sender_phone="+34910000000",
                current_message="Can you tell me about the hotel?",
                cloudbeds=FakeCloudbeds(),  # type: ignore[arg-type]
                retriever=FakeRetriever(),  # type: ignore[arg-type]
            )
            self.assertIn("search_hotel_document", fine_tuned_tools)
            self.assertIn("search_hotel_document", rag_tools)
            result = rag_tools["search_hotel_document"].invoke({"query": "breakfast"})
            self.assertEqual(result["query"], "breakfast")

    def test_decision_schema_constrains_tool_name_and_arguments(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            database = Database(Path(temp_dir) / "tools.sqlite3")
            session = database.get_or_create_session("+34910000000")
            tools = build_tools(
                database=database,
                session_id=session["session_id"],
                sender_phone="+34910000000",
                current_message="How do I get to the hotel?",
                cloudbeds=FakeCloudbeds(),  # type: ignore[arg-type]
                retriever=FakeRetriever(),  # type: ignore[arg-type]
            )
            schema = decision_schema(tools)
            alternatives = schema["anyOf"]
            tool_alternatives = {
                alt["properties"]["tool"]["const"]: alt
                for alt in alternatives
                if "tool" in alt["properties"]
            }
            self.assertEqual(set(tool_alternatives), set(tools))
            for alt in tool_alternatives.values():
                self.assertEqual(alt["required"], ["tool", "arguments"])
                self.assertFalse(alt["additionalProperties"])
            search_arguments = tool_alternatives["search_hotel_document"]["properties"]["arguments"]
            self.assertEqual(search_arguments["required"], ["query"])
            # The graph fills seen_chunk_ids itself; the model must not see or set it.
            self.assertNotIn("seen_chunk_ids", search_arguments["properties"])
            self.assertNotIn("seen_chunk_ids", describe_tools(tools))
            self.assertIn(
                {
                    "type": "object",
                    "properties": {"final": {"type": "string", "minLength": 1}},
                    "required": ["final"],
                    "additionalProperties": False,
                },
                alternatives,
            )

    def test_decision_schema_compiles_to_llama_grammar(self) -> None:
        try:
            from llama_cpp.llama_grammar import json_schema_to_gbnf
        except ImportError:
            self.skipTest("llama_cpp is not installed")
        with tempfile.TemporaryDirectory() as temp_dir:
            database = Database(Path(temp_dir) / "tools.sqlite3")
            session = database.get_or_create_session("+34910000000")
            tools = build_tools(
                database=database,
                session_id=session["session_id"],
                sender_phone="+34910000000",
                current_message="Hello",
                cloudbeds=FakeCloudbeds(),  # type: ignore[arg-type]
                retriever=FakeRetriever(),  # type: ignore[arg-type]
            )
            import json

            grammar = json_schema_to_gbnf(json.dumps(decision_schema(tools)))
            self.assertIn('"\\"search_hotel_document\\""', grammar)
            self.assertIn('"\\"final\\""', grammar)


if __name__ == "__main__":
    unittest.main()
