from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.tools import StructuredTool
from pydantic import SecretStr, ValidationError

from hotel_assistant.config import Settings
from hotel_assistant.core.tool_registry import ToolExecutionError
from hotel_assistant.reservations.cloudbeds import CloudbedsClient
from tests.evaluate_llm import (
    FIXTURES,
    EvaluationGraph,
    HotelCase,
    ReadOnlyCloudbeds,
    ReservationCase,
    load_cases,
)
from tests.test_agent_graph import FakeRunner, ToolArgs


class LlmEvaluationTests(unittest.TestCase):
    def test_hotel_cases_match_official_source(self) -> None:
        source = (Path("data") / "official_hotel_info.md").read_text(encoding="utf-8")
        for case in load_cases(FIXTURES / "hotel_llm_cases.json", "hotel", []):
            self.assertIsInstance(case, HotelCase)
            self.assertIn(case.source_excerpt, source)

    def test_selected_reservation_case_can_run_before_other_cases_are_filled(self) -> None:
        cases = [
            {"id": "ready", "sender_phone": "+34000000000", "turns": [
                {"question": "Question?", "expected_answer": "Expected"}
            ]},
            {"id": "pending", "sender_phone": None, "turns": [
                {"question": "Question?", "expected_answer": None}
            ]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            path.write_text(json.dumps(cases), encoding="utf-8")
            self.assertEqual(len(load_cases(path, "cloudbeds", ["ready"])), 1)
            with self.assertRaises(ValidationError):
                load_cases(path, "cloudbeds", [])

    def test_reservation_template_substitutes_shared_values_in_all_questions(self) -> None:
        template = json.loads(
            (FIXTURES / "cloudbeds_llm_template.json").read_text(encoding="utf-8")
        )
        template["variables"] = {"nombreCliente": "Guest", "idReserva": "R1"}
        for case in template["cases"]:
            case["sender_phone"] = "+34000000000"
            for turn in case["turns"]:
                turn["expected_answer"] = "Expected"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            path.write_text(json.dumps(template), encoding="utf-8")
            cases = load_cases(path, "cloudbeds", [])
            self.assertEqual(len(cases), 5)
            for case in cases:
                self.assertIsInstance(case, ReservationCase)
                for turn in case.turns:
                    self.assertIn("Guest", turn.question)
                    self.assertIn("R1", turn.question)
                    self.assertNotIn("{nombreCliente}", turn.question)
                    self.assertNotIn("{idReserva}", turn.question)

            template["variables"]["nombreCliente"] = " "
            path.write_text(json.dumps(template), encoding="utf-8")
            with self.assertRaises(ValidationError):
                load_cases(path, "cloudbeds", [])

    def test_cloudbeds_guard_only_allows_live_reservation_gets(self) -> None:
        settings = Settings(_env_file=None, cloudbeds_api_key=SecretStr("test"))
        with patch.object(CloudbedsClient, "_request", return_value={"data": {}}) as request:
            offline = ReadOnlyCloudbeds(settings, live=False)
            with self.assertRaises(ToolExecutionError):
                offline._request("GET", "/api/v1.3/getReservation")
            live = ReadOnlyCloudbeds(settings, live=True)
            with self.assertRaises(ToolExecutionError):
                live._request("POST", "/item/v1/items")
            with self.assertRaises(ToolExecutionError):
                live._request("GET", "/item/v1/custom-items")
            request.assert_not_called()
            live._request("GET", "/api/v1.3/getReservation")
            request.assert_called_once()

    def test_records_the_tools_the_agent_actually_invokes(self) -> None:
        def lookup(query: str) -> dict[str, str]:
            return {"fact": query}

        tool = StructuredTool.from_function(
            lookup, name="lookup", description="Look up a fact.", args_schema=ToolArgs
        )
        runner = FakeRunner(['{"tool":"lookup","arguments":{"query":"x"}}', '{"final":"Found."}'])
        agent = EvaluationGraph(runner, {"lookup": tool}, front_desk_contact="Front desk")
        agent.invoke(
            session_id="test", sender_phone="+34000000000", user_input="Question",
            history=[], use_rag=True,
        )
        self.assertEqual(agent.tool_calls, ["lookup"])


if __name__ == "__main__":
    unittest.main()
