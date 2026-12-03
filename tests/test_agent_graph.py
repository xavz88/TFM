from __future__ import annotations

import json
import tempfile
import time
import unittest
from datetime import date
from pathlib import Path
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel

from hotel_assistant.config import Settings
from hotel_assistant.core.graph import AgentGraph
from hotel_assistant.core.tool_registry import ToolExecutionError
from hotel_assistant.core.tools import build_tools
from hotel_assistant.models.runtime import LlamaCppRunner
from hotel_assistant.persistence.database import Database
from hotel_assistant.reservations.cloudbeds import CloudbedsClient
from hotel_assistant.reservations.identity import FindReservationArgs


class ToolArgs(BaseModel):
    query: str


def _is_split_schema(schema: dict[str, Any] | None) -> bool:
    return bool(schema) and "anyOf" not in schema and "requests" in schema.get("properties", {})


class FakeRunner:
    """Scripted model. The split call (FR-03) is answered with ``plan`` and recorded apart,
    so ``outputs``, ``prompts`` and ``schemas`` only cover the agent's calls."""

    def __init__(self, outputs: list[str], plan: list[tuple[str, str]] | None = None) -> None:
        self.outputs = outputs
        self.plan = plan if plan is not None else [("Question", "other")]
        self.prompts: list[str] = []
        self.schemas: list[dict[str, Any] | None] = []
        self.split_prompts: list[str] = []

    def complete(
        self,
        prompt: str,
        *,
        json_mode: bool = False,
        schema: dict[str, Any] | None = None,
    ) -> str:
        if _is_split_schema(schema):
            self.split_prompts.append(prompt)
            return json.dumps(
                {"requests": [{"request": text, "type": kind} for text, kind in self.plan]}
            )
        self.prompts.append(prompt)
        self.schemas.append(schema)
        return self.outputs.pop(0)


class AgentGraphTests(unittest.TestCase):
    def _invoke(
        self,
        runner: FakeRunner,
        tools: dict[str, StructuredTool],
        use_rag: bool = True,
        user_input: str = "Question",
    ) -> str:
        return AgentGraph(runner, tools, front_desk_contact="Front desk").invoke(
            session_id="session-1",
            sender_phone="+34910000000",
            user_input=user_input,
            history=[{"role": "user", "content": "Previous"}],
            use_rag=use_rag,
        )

    def test_finetuned_model_answers_directly_with_same_loop_and_grounding_instruction(self) -> None:
        runner = FakeRunner(['{"final":"Answer"}'])
        response = self._invoke(runner, {}, use_rag=False)
        self.assertEqual(response, "Answer")
        self.assertEqual(len(runner.prompts), 1)
        self.assertIn("Answer the following question concisely and politely", runner.prompts[0])
        self.assertIn("Previous", runner.prompts[0])
        self.assertIn("Question:\nQuestion\n", runner.prompts[0])
        self.assertIn("search_hotel_document", runner.prompts[0])

    def test_use_old_messages_starts_agent_prompt_without_history(self) -> None:
        runner = FakeRunner(['{"final":"Fresh answer"}'])
        response = AgentGraph(runner, {}, front_desk_contact="Front desk").invoke(
            session_id="session-1",
            sender_phone="+34910000000",
            user_input="New question",
            history=[{"role": "user", "content": "Old question"}],
            use_rag=False,
            useOldMessages=True,
        )

        self.assertEqual(response, "Fresh answer")
        self.assertIn("Recent conversation messages (oldest first):\n[]", runner.prompts[0])
        self.assertNotIn("Old question", runner.prompts[0])

    def test_finetuned_model_can_call_reservation_tool_then_answer(self) -> None:
        calls: list[str] = []

        def get_reservation_details(
            reservation_id: str | None = None, last_name: str | None = None
        ) -> dict[str, str]:
            calls.append("get_reservation_details")
            return {"check_in": "2026-11-23"}

        tool = StructuredTool.from_function(
            get_reservation_details,
            name="get_reservation_details",
            description="Get reservation details.",
        )
        runner = FakeRunner(
            [
                '{"tool":"get_reservation_details","arguments":{}}',
                '{"final":"Your check-in is 2026-11-23."}',
            ]
        )
        response = self._invoke(runner, {"get_reservation_details": tool}, use_rag=False)
        self.assertEqual(response, "Your check-in is 2026-11-23.")
        self.assertEqual(calls, ["get_reservation_details"])
        self.assertIn('"check_in": "2026-11-23"', runner.prompts[1])

    def test_finetuned_model_retrieves_document_policy_only_after_rate_details(self) -> None:
        calls: list[str] = []

        def get_reservation_rate_details() -> dict[str, str]:
            calls.append("rate")
            return {"rate_name": "Non-refundable - Room Only"}

        def search_hotel_document(
            query: str, seen_chunk_ids: list[str]
        ) -> dict[str, object]:
            calls.append(query)
            return {"content": "Non-refundable rates may be charged after booking.", "chunk_ids": ["policy-1"]}

        tools = {
            "get_reservation_rate_details": StructuredTool.from_function(
                get_reservation_rate_details,
                name="get_reservation_rate_details",
                description="Get reservation rate details.",
            ),
            "search_hotel_document": StructuredTool.from_function(
                search_hotel_document,
                name="search_hotel_document",
                description="Retrieve hotel information.",
            ),
        }
        runner = FakeRunner(
            [
                '{"tool":"get_reservation_rate_details","arguments":{}}',
                '{"tool":"search_hotel_document","arguments":{"query":"non-refundable charge policy"}}',
                '{"final":"Your reservation may be charged after booking."}',
            ]
        )
        response = self._invoke(runner, tools, use_rag=False)

        self.assertEqual(response, "Your reservation may be charged after booking.")
        self.assertEqual(calls, ["rate", "non-refundable charge policy"])
        self.assertIn("fine-tuned hotel knowledge", runner.prompts[0])
        # FR-06/FR-08: the document is not offered before the rate tool, and is the only
        # tool offered right after it.
        first_tools = runner.prompts[0].split("Available tools:", 1)[1]
        second_tools = runner.prompts[1].split("Available tools:", 1)[1]
        self.assertNotIn("search_hotel_document", first_tools.split("Known guest")[0])
        self.assertIn("search_hotel_document", second_tools.split("Known guest")[0])

    def test_finetuned_model_answers_hotel_question_without_document(self) -> None:
        def search_hotel_document(query: str, seen_chunk_ids: list[str]) -> dict[str, object]:
            raise AssertionError("The document must not be searched for general questions.")

        tool = StructuredTool.from_function(
            search_hotel_document,
            name="search_hotel_document",
            description="Retrieve hotel information.",
        )
        runner = FakeRunner(
            [
                '{"requests":[{"request":"Is there a pool?","type":"hotel_information"}],'
                '"final":"Yes, the hotel has a pool."}'
            ]
        )
        response = self._invoke(
            runner, {"search_hotel_document": tool}, use_rag=False, user_input="Is there a pool?"
        )

        self.assertEqual(response, "Yes, the hotel has a pool.")
        self.assertEqual(len(runner.prompts), 1)
        available = runner.prompts[0].split("Available tools:", 1)[1].split("Known guest")[0]
        self.assertNotIn("search_hotel_document", available)

    def test_model_can_request_document_after_rate_details_when_observations_are_insufficient(
        self,
    ) -> None:
        calls: list[str] = []

        def get_reservation_rate_details() -> dict[str, str]:
            return {"rate_name": "Room Only", "payment_collect": "hotel", "balance": "2.50"}

        def search_hotel_document(query: str, seen_chunk_ids: list[str]) -> dict[str, object]:
            calls.append(query)
            return {"content": "Airport transfer is charged separately.", "chunk_ids": ["policy-1"]}

        rate_tool = StructuredTool.from_function(
            get_reservation_rate_details,
            name="get_reservation_rate_details",
            description="Get reservation rate details.",
        )
        document_tool = StructuredTool.from_function(
            search_hotel_document,
            name="search_hotel_document",
            description="Retrieve hotel information.",
        )
        runner = FakeRunner(
            [
                '{"tool":"get_reservation_rate_details","arguments":{}}',
                '{"tool":"search_hotel_document","arguments":{"query":"payment and airport transfer"}}',
                '{"final":"Your rate is paid at the hotel and airport transfer is charged separately."}',
            ]
        )

        response = self._invoke(
            runner,
            {
                "get_reservation_rate_details": rate_tool,
                "search_hotel_document": document_tool,
            },
            use_rag=False,
            user_input="What are the payment conditions and is airport transfer included?",
        )

        self.assertEqual(
            response,
            "Your rate is paid at the hotel and airport transfer is charged separately.",
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls, ["payment and airport transfer"])

    def _rate_and_document_tools(
        self, rate_name: str, calls: list[str]
    ) -> dict[str, StructuredTool]:
        def get_reservation_rate_details(
            reservation_id: str | None = None, last_name: str | None = None
        ) -> dict[str, object]:
            calls.append("get_reservation_rate_details")
            return {"rate_name": rate_name, "meal_plans": None, "payment_collect": "hotel"}

        def search_hotel_document(query: str, seen_chunk_ids: list[str]) -> dict[str, object]:
            calls.append(f"search_hotel_document:{query}")
            return {
                "content": 'If the rateName has the tag "room only" or "without breakfast", '
                "breakfast is not included; otherwise the reservation includes breakfast.",
                "chunk_ids": ["meal-1"],
            }

        return {
            "get_reservation_rate_details": StructuredTool.from_function(
                get_reservation_rate_details,
                name="get_reservation_rate_details",
                description="Get reservation rate details.",
            ),
            "search_hotel_document": StructuredTool.from_function(
                search_hotel_document,
                name="search_hotel_document",
                description="Retrieve hotel information.",
            ),
        }

    def test_breakfast_question_uses_rate_details_then_document(self) -> None:
        for use_rag in (True, False):
            with self.subTest(use_rag=use_rag):
                calls: list[str] = []
                runner = FakeRunner(
                    [
                        '{"tool":"get_reservation_rate_details","arguments":{}}',
                        '{"tool":"search_hotel_document","arguments":'
                        '{"query":"Flexible Room Only breakfast inclusion"}}',
                        '{"final":"No, breakfast is not included in your reservation."}',
                    ]
                )
                response = self._invoke(
                    runner,
                    self._rate_and_document_tools("Flexible - Room Only", calls),
                    use_rag=use_rag,
                    user_input="Does my reservation include breakfast?",
                )

                self.assertEqual(response, "No, breakfast is not included in your reservation.")
                self.assertEqual(
                    calls,
                    [
                        "get_reservation_rate_details",
                        "search_hotel_document:Flexible Room Only breakfast inclusion",
                    ],
                )
                self.assertIn('"rate_name": "Flexible - Room Only"', runner.prompts[2])
                self.assertIn("without breakfast", runner.prompts[2])

    def test_final_answer_is_not_offered_after_rate_details_until_document_is_read(
        self,
    ) -> None:
        calls: list[str] = []
        runner = FakeRunner(
            [
                '{"tool":"get_reservation_rate_details","arguments":{}}',
                '{"tool":"search_hotel_document","arguments":{"query":"breakfast rate policy"}}',
                '{"final":"No, breakfast is not included in your reservation."}',
            ]
        )
        self._invoke(
            runner,
            self._rate_and_document_tools("Flexible rate without breakfast", calls),
            user_input="Do I have breakfast included?",
        )

        def options(schema: dict[str, Any] | None) -> list[str]:
            assert schema is not None
            return [
                alternative["properties"]["tool"]["const"]
                if "tool" in alternative["properties"]
                else "final"
                for alternative in schema["anyOf"]
            ]

        self.assertIn("final", options(runner.schemas[0]))
        self.assertEqual(options(runner.schemas[1]), ["search_hotel_document"])
        self.assertIn("Now call search_hotel_document", runner.prompts[1])
        self.assertIn("final", options(runner.schemas[2]))
        self.assertEqual(
            calls,
            ["get_reservation_rate_details", "search_hotel_document:breakfast rate policy"],
        )

    def test_policy_answer_states_the_policy_without_free_form_reasoning(self) -> None:
        calls: list[str] = []
        runner = FakeRunner(
            [
                '{"tool":"get_reservation_rate_details","arguments":{}}',
                '{"tool":"search_hotel_document","arguments":{"query":"cancellation policy"}}',
                '{"requests":[{"request":"cancellation","type":"rate_policy"}],'
                '"final":"Your reservation has a flexible rate: '
                'you can cancel free of charge up to 14 days before arrival."}',
            ]
        )

        response = self._invoke(
            runner,
            self._rate_and_document_tools("Standard Double Room", calls),
            user_input="What is the cancellation policy?",
        )

        self.assertEqual(
            response,
            "Your reservation has a flexible rate: you can cancel free of charge up to 14 days "
            "before arrival.",
        )
        final_alternative = runner.schemas[2]["anyOf"][-1]  # type: ignore[index]
        # The free-form reasoning field ran away on multi-request messages; it is gone, and
        # the request list moved to the split step's plan.
        self.assertEqual(final_alternative["required"], ["final"])
        self.assertIn("never quotes the rate name", runner.prompts[2])
        self.assertIn("rate_policy field", runner.prompts[2])

    # --- Split and resolve steps (FR-03, FR-05, FR-06) -------------------------------------

    def test_split_runs_first_in_both_modes_with_a_grammar_of_request_types(self) -> None:
        class Recording(FakeRunner):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                self.all_schemas: list[dict[str, Any] | None] = []

            def complete(self, prompt: str, **kwargs: Any) -> str:
                self.all_schemas.append(kwargs.get("schema"))
                return super().complete(prompt, **kwargs)

        for use_rag in (True, False):
            with self.subTest(use_rag=use_rag):
                runner = Recording(['{"final":"Hello! How can I help?"}'], plan=[("Hi", "other")])
                self._invoke(runner, {}, use_rag=use_rag, user_input="Hi")

                split_schema = runner.all_schemas[0]
                assert split_schema is not None
                items = split_schema["properties"]["requests"]["items"]
                self.assertEqual(
                    items["properties"]["type"]["enum"],
                    [
                        "hotel_information",
                        "availability",
                        "reservation_details",
                        "rate_policy",
                        "add_extra",
                        "extras_catalog",
                        "other",
                    ],
                )
                self.assertEqual(split_schema["properties"]["requests"]["maxItems"], 6)
                self.assertIn("Message:\nHi", runner.split_prompts[0])
                self.assertIn("- [other] Hi", runner.prompts[0])

    def test_invalid_split_continues_with_an_empty_plan(self) -> None:
        class BrokenSplit(FakeRunner):
            def complete(self, prompt: str, **kwargs: Any) -> str:
                if _is_split_schema(kwargs.get("schema")):
                    return "not json"
                return super().complete(prompt, **kwargs)

        runner = BrokenSplit(['{"final":"Answer"}'])
        response = self._invoke(runner, {}, use_rag=False)

        self.assertEqual(response, "Answer")
        self.assertIn("Planned requests:\nNone", runner.prompts[0])

    def test_finetuned_plan_of_general_questions_is_answered_by_the_knowledge_step(self) -> None:
        runner = FakeRunner(
            ["Breakfast is served from 09:00 to 11:00.", "Pets are allowed for a 25 EUR fee."],
            plan=[
                ("What time is breakfast served?", "hotel_information"),
                ("Are pets allowed?", "hotel_information"),
            ],
        )
        response = self._invoke(runner, {}, use_rag=False, user_input="Breakfast? Pets?")

        # Each question alone, as in training; no agent call is needed.
        self.assertEqual(runner.prompts, ["What time is breakfast served?", "Are pets allowed?"])
        self.assertEqual(runner.schemas, [None, None])
        self.assertEqual(
            response,
            "Breakfast is served from 09:00 to 11:00. Pets are allowed for a 25 EUR fee.",
        )

    def test_finetuned_knowledge_answers_are_appended_to_the_agent_answer(self) -> None:
        calls: list[str] = []
        runner = FakeRunner(
            [
                "Check-out is until 12:00.",
                '{"tool":"get_reservation_details","arguments":{}}',
                '{"final":"Your check-in is 2026-12-20."}',
            ],
            plan=[
                ("What are my dates?", "reservation_details"),
                ("What time is check-out?", "hotel_information"),
            ],
        )
        response = self._invoke(
            runner, self._two_request_tools(calls), use_rag=False, user_input="Dates? Check-out?"
        )

        self.assertEqual(calls, ["get_reservation_details"])
        self.assertIn("- [hotel_information] What time is check-out? (answered separately)",
                      runner.prompts[1])
        self.assertEqual(response, "Your check-in is 2026-12-20. Check-out is until 12:00.")

    def test_finetuned_knowledge_answer_that_is_a_tool_call_is_discarded(self) -> None:
        runner = FakeRunner(
            [
                '{"tool":"get_reservation_rate_details","arguments":{}}',
                '{"final":"Parking is free for all guests."}',
            ],
            plan=[("Is parking included?", "hotel_information")],
        )
        response = self._invoke(runner, {}, use_rag=False, user_input="Parking?")

        # The discarded answer leaves the question to the agent, unmarked.
        self.assertIn("- [hotel_information] Is parking included?\n", runner.prompts[1] + "\n")
        self.assertNotIn("Is parking included? (answered separately)", runner.prompts[1])
        self.assertEqual(response, "Parking is free for all guests.")

    def test_resolve_search_before_the_rate_tool_does_not_count_as_the_policy_lookup(
        self,
    ) -> None:
        calls: list[str] = []
        runner = FakeRunner(
            [
                '{"tool":"get_reservation_rate_details","arguments":{}}',
                '{"tool":"search_hotel_document","arguments":{"query":"breakfast inclusion"}}',
                '{"final":"Breakfast is not included in your reservation."}',
            ],
            plan=[
                ("Is breakfast included in my reservation?", "rate_policy"),
                ("What time is breakfast served?", "hotel_information"),
            ],
        )
        response = self._invoke(
            runner,
            self._rate_and_document_tools("Standard Double Room", calls),
            user_input="Is breakfast included and when is it?",
        )

        self.assertEqual(
            calls,
            [
                "search_hotel_document:What time is breakfast served?",
                "get_reservation_rate_details",
                "search_hotel_document:breakfast inclusion",
            ],
        )
        # The earlier search answered the schedule, so the policy lookup is still forced.
        self.assertEqual(runner.schemas[1]["anyOf"][0]["properties"]["tool"],  # type: ignore[index]
                         {"const": "search_hotel_document"})
        self.assertEqual(len(runner.schemas[1]["anyOf"]), 1)  # type: ignore[index]
        self.assertEqual(response, "Breakfast is not included in your reservation.")

    def test_final_answer_missing_a_planned_request_is_rejected(self) -> None:
        calls: list[str] = []
        runner = FakeRunner(
            [
                '{"tool":"get_reservation_details","arguments":{}}',
                '{"final":"Your check-in is 2026-12-20."}',
                '{"tool":"manage_reservation_extra","arguments":{"request":"red wine"}}',
                '{"final":"Your check-in is 2026-12-20."}',
            ],
            plan=[("What are my dates?", "reservation_details"), ("Add a red wine", "add_extra")],
        )
        response = self._invoke(
            runner, self._two_request_tools(calls), user_input="Dates? Add a red wine."
        )

        self.assertEqual(calls, ["get_reservation_details", "manage_reservation_extra:red wine"])
        self.assertIn("'Add a red wine' (add_extra) needs manage_reservation_extra",
                      runner.prompts[2])
        self.assertIn("RED WINE", response)

    def _unidentified_guest_tools(self, calls: list[str]) -> dict[str, StructuredTool]:
        def get_reservation_details(
            reservation_id: str | None = None, last_name: str | None = None
        ) -> dict[str, str]:
            calls.append("get_reservation_details")
            raise ToolExecutionError("Please provide your reservation ID and last name.")

        def check_room_availability(adults: int | None = None) -> dict[str, object]:
            calls.append("check_room_availability")
            return {"available": True, "options": []}

        def manage_reservation_extra(request: str, quantity: int = 1) -> dict[str, object]:
            calls.append("manage_reservation_extra")
            raise ToolExecutionError("Please provide your reservation ID and last name.")

        return {
            name: StructuredTool.from_function(function, name=name, description=name)
            for name, function in (
                ("get_reservation_details", get_reservation_details),
                ("check_room_availability", check_room_availability),
                ("manage_reservation_extra", manage_reservation_extra),
            )
        }

    def test_forced_tool_that_cannot_run_returns_the_rejected_answer(self) -> None:
        # A prospective guest (no booking) whose room question was planned as
        # reservation_details: the forced lookup fails, the written answer is kept.
        calls: list[str] = []
        answer = "The Standard room is quiet and rooms are available for your dates."
        runner = FakeRunner(
            [
                '{"tool":"check_room_availability","arguments":{"adults":2}}',
                '{"final":"' + answer + '"}',
                '{"tool":"get_reservation_details","arguments":{}}',
            ],
            plan=[
                ("Is the Standard room a good choice for us?", "reservation_details"),
                ("Is there a room for 2 adults?", "availability"),
            ],
        )
        response = self._invoke(
            runner, self._unidentified_guest_tools(calls), user_input="Good room? Free?"
        )

        self.assertEqual(calls, ["check_room_availability", "get_reservation_details"])
        self.assertEqual(response, answer)
        self.assertEqual(runner.outputs, [])  # no retry of the failing tool

    def test_rejected_answer_claiming_an_unadded_extra_is_never_returned(self) -> None:
        calls: list[str] = []
        runner = FakeRunner(
            [
                '{"final":"I have added a bottle of wine to your reservation."}',
                '{"tool":"manage_reservation_extra","arguments":{"request":"wine"}}',
                '{"tool":"manage_reservation_extra","arguments":{"request":"wine"}}',
            ],
            plan=[("Add a bottle of wine", "add_extra")],
        )
        response = self._invoke(
            runner, self._unidentified_guest_tools(calls), user_input="Add a wine."
        )

        self.assertEqual(calls, ["manage_reservation_extra", "manage_reservation_extra"])
        self.assertNotIn("added", response)
        self.assertIn("Front desk", response)

    def test_split_prompt_keeps_prospective_guests_out_of_reservation_types(self) -> None:
        from hotel_assistant.core.prompts import SPLIT_PROMPT

        text = SPLIT_PROMPT.invoke(
            {"current_date": "today", "history": "[]", "user_input": "Hi"}
        ).to_string()
        self.assertIn("only when the guest already has a booking", text)
        self.assertIn("A guest who is planning a stay has no booking yet", text)

    def _two_request_tools(self, calls: list[str]) -> dict[str, StructuredTool]:
        def get_reservation_details(
            reservation_id: str | None = None, last_name: str | None = None
        ) -> dict[str, str]:
            calls.append("get_reservation_details")
            return {"check_in": "2026-12-20"}

        def manage_reservation_extra(request: str, quantity: int = 1) -> dict[str, object]:
            calls.append(f"manage_reservation_extra:{request}")
            return {"added": True, "item": "RED WINE", "quantity": quantity}

        return {
            "get_reservation_details": StructuredTool.from_function(
                get_reservation_details, name="get_reservation_details", description="Details."
            ),
            "manage_reservation_extra": StructuredTool.from_function(
                manage_reservation_extra, name="manage_reservation_extra", description="Extras."
            ),
        }

    def test_final_answer_citing_an_unexecuted_tool_is_rejected_until_it_runs(self) -> None:
        calls: list[str] = []
        runner = FakeRunner(
            [
                '{"tool":"get_reservation_details","arguments":{}}',
                # Claims the wine request was handled by a tool that never ran.
                '{"requests":[{"request":"dates","type":"reservation_details"},'
                '{"request":"add wine","type":"add_extra"}],'
                '"final":"Check-in is 2026-12-20 and the wine is on its way."}',
                '{"tool":"manage_reservation_extra","arguments":{"request":"red wine"}}',
                '{"requests":[{"request":"dates","type":"reservation_details"},'
                '{"request":"add wine","type":"add_extra"}],'
                '"final":"Check-in is 2026-12-20 and I\'ve added RED WINE to your reservation."}',
            ],
            plan=[("dates", "reservation_details"), ("add wine", "add_extra")],
        )

        response = self._invoke(
            runner, self._two_request_tools(calls), user_input="My dates? Add a red wine."
        )

        self.assertEqual(calls, ["get_reservation_details", "manage_reservation_extra:red wine"])
        self.assertEqual(
            response, "Check-in is 2026-12-20 and I've added RED WINE to your reservation."
        )
        self.assertIn("'add wine' (add_extra) needs manage_reservation_extra", runner.prompts[2])

    def test_final_answer_claiming_an_unperformed_extra_is_rejected(self) -> None:
        calls: list[str] = []
        runner = FakeRunner(
            [
                '{"tool":"get_reservation_details","arguments":{}}',
                '{"requests":[{"request":"dates","type":"reservation_details"}],'
                '"final":"Check-in is 2026-12-20. A bottle of red wine has been added."}',
                '{"tool":"manage_reservation_extra","arguments":{"request":"red wine"}}',
                '{"requests":[{"request":"dates","type":"reservation_details"}],'
                '"final":"Check-in is 2026-12-20 and I\'ve added RED WINE to your reservation."}',
            ]
        )

        self._invoke(runner, self._two_request_tools(calls), user_input="Dates? Add wine.")

        self.assertEqual(calls, ["get_reservation_details", "manage_reservation_extra:red wine"])
        self.assertIn("unperformed extra", runner.prompts[2])

    def test_rag_resolve_searches_each_planned_hotel_question_before_the_agent(self) -> None:
        searches: list[str] = []

        def check_room_availability(adults: int | None = None) -> dict[str, object]:
            return {"available": True, "options": []}

        def search_hotel_document(query: str, seen_chunk_ids: list[str]) -> dict[str, object]:
            searches.append(query)
            return {"content": "Parking is included in all reservations.", "chunk_ids": ["p1"]}

        tools = {
            "check_room_availability": StructuredTool.from_function(
                check_room_availability, name="check_room_availability", description="Rooms."
            ),
            "search_hotel_document": StructuredTool.from_function(
                search_hotel_document, name="search_hotel_document", description="Document."
            ),
        }
        runner = FakeRunner(
            [
                '{"tool":"check_room_availability","arguments":{"adults":2}}',
                '{"final":"Rooms are free and parking is included."}',
            ],
            plan=[("Is there a room?", "availability"), ("Is parking included?", "hotel_information")],
        )

        response = self._invoke(runner, tools, user_input="A room? Is parking included?")

        # The graph searched the planned question itself, before the agent's first decision.
        self.assertEqual(searches, ["Is parking included?"])
        self.assertIn("Parking is included in all reservations.", runner.prompts[0])
        self.assertIn("- [hotel_information] Is parking included?", runner.prompts[0])
        self.assertIn("- [availability] Is there a room?", runner.prompts[0])
        self.assertEqual(response, "Rooms are free and parking is included.")

    def test_unavailable_answer_triggers_a_specific_document_search(self) -> None:
        searches: list[str] = []

        def search_hotel_document(query: str, seen_chunk_ids: list[str]) -> dict[str, object]:
            searches.append(query)
            content = "Pets are allowed for 25 EUR." if "pet" in query else "Breakfast 09:00."
            return {"content": content, "chunk_ids": [query]}

        tool = StructuredTool.from_function(
            search_hotel_document, name="search_hotel_document", description="Document."
        )
        both = (
            '{"requests":[{"request":"breakfast","type":"hotel_information"},'
            '{"request":"pets","type":"hotel_information"}],'
        )
        runner = FakeRunner(
            [
                '{"tool":"search_hotel_document","arguments":{"query":"breakfast"}}',
                both + '"final":"Breakfast is at 09:00; the pet policy is not specified in '
                'the information."}',
                '{"tool":"search_hotel_document","arguments":{"query":"pets"}}',
                both + '"final":"Breakfast is at 09:00 and pets are allowed for 25 EUR."}',
            ]
        )

        response = self._invoke(
            runner, {"search_hotel_document": tool}, user_input="Breakfast time? Pets?"
        )

        self.assertEqual(searches, ["breakfast", "pets"])
        self.assertEqual(response, "Breakfast is at 09:00 and pets are allowed for 25 EUR.")

    def test_rate_name_sentences_are_removed_when_the_model_keeps_quoting_them(self) -> None:
        calls: list[str] = []
        leaking = (
            '{"requests":[{"request":"breakfast","type":"rate_policy"}],'
            '"reasoning":"Room only tag.",'
            '"final":"Breakfast is not included. Your rate is named \'Flexible - Room Only\'."}'
        )
        runner = FakeRunner(
            [
                '{"tool":"get_reservation_rate_details","arguments":{}}',
                '{"tool":"search_hotel_document","arguments":{"query":"breakfast"}}',
                leaking,
                leaking,
                leaking,
            ]
        )

        response = self._invoke(
            runner,
            self._rate_and_document_tools("Flexible - Room Only", calls),
            user_input="Is breakfast included?",
        )

        self.assertEqual(response, "Breakfast is not included.")

    def test_invented_time_is_rejected_and_the_document_is_searched(self) -> None:
        calls: list[str] = []
        tools = self._rate_and_document_tools("Flexible - Room Only", calls)

        def search_hotel_document(query: str, seen_chunk_ids: list[str]) -> dict[str, object]:
            calls.append(f"search:{query}")
            if "hours" in query:
                return {"content": "Breakfast is served from 09:00 to 11:00.", "chunk_ids": ["h"]}
            return {"content": "Room only rates exclude breakfast.", "chunk_ids": ["m"]}

        tools["search_hotel_document"] = StructuredTool.from_function(
            search_hotel_document, name="search_hotel_document", description="Document."
        )
        request = '{"requests":[{"request":"breakfast","type":"rate_policy"}],'
        runner = FakeRunner(
            [
                '{"tool":"get_reservation_rate_details","arguments":{}}',
                '{"tool":"search_hotel_document","arguments":{"query":"breakfast policy"}}',
                request + '"final":"Breakfast is not included. It is served from 07:30."}',
                '{"tool":"search_hotel_document","arguments":{"query":"breakfast hours"}}',
                request + '"final":"Breakfast is not included. It is served from 09:00 to '
                '11:00."}',
            ]
        )

        response = self._invoke(runner, tools, user_input="Breakfast included? What time?")

        self.assertEqual(calls[-1], "search:breakfast hours")
        self.assertEqual(
            response, "Breakfast is not included. It is served from 09:00 to 11:00."
        )
        self.assertIn("states 07:30", runner.prompts[3])

    def test_answer_that_only_promises_to_check_forces_a_tool_call(self) -> None:
        calls: list[str] = []
        runner = FakeRunner(
            [
                '{"tool":"get_reservation_details","arguments":{}}',
                '{"requests":[{"request":"room","type":"reservation_details"}],'
                '"final":"Your room is ready. Let me check the cancellation policy."}',
                '{"tool":"manage_reservation_extra","arguments":{"request":"wine"}}',
                '{"requests":[{"request":"room","type":"reservation_details"}],'
                '"final":"Check-in is 2026-12-20 and I\'ve added RED WINE."}',
            ]
        )

        self._invoke(runner, self._two_request_tools(calls), user_input="Room? Cancel?")

        # The stalling answer was rejected and the next step could only be a tool call.
        third_schema = runner.schemas[2]
        assert third_schema is not None
        self.assertNotIn("final", str(third_schema))
        self.assertEqual(len(calls), 2)

    def test_extra_bed_prices_always_say_they_include_the_supplement(self) -> None:
        def check_room_availability(adults: int | None = None) -> dict[str, object]:
            return {"options": [{"extra_beds": {"adult": 1, "child": 0}, "rates": []}]}

        tool = StructuredTool.from_function(
            check_room_availability, name="check_room_availability", description="Rooms."
        )
        runner = FakeRunner(
            [
                '{"tool":"check_room_availability","arguments":{"adults":3}}',
                '{"requests":[{"request":"room","type":"availability"}],'
                '"final":"One Standard Double with an extra bed is available."}',
            ]
        )

        response = self._invoke(runner, {"check_room_availability": tool}, user_input="3 adults?")

        self.assertTrue(response.startswith("One Standard Double with an extra bed"))
        self.assertIn("already include the extra-bed supplement.", response)

    def test_availability_answer_without_prices_gets_the_options_inserted(self) -> None:
        options_text = "1 Standard Double Room:\n- Room only, flexible: €268.80"

        def check_room_availability(adults: int | None = None) -> dict[str, object]:
            return {"options": [{"rates": []}], "options_text": options_text}

        tool = StructuredTool.from_function(
            check_room_availability, name="check_room_availability", description="Rooms."
        )
        runner = FakeRunner(
            [
                '{"tool":"check_room_availability","arguments":{"adults":2}}',
                '{"requests":[{"request":"room","type":"availability"}],'
                '"final":"There is availability.\\n\\nBook at the booking engine."}',
            ]
        )

        response = self._invoke(runner, {"check_room_availability": tool}, user_input="Room?")

        self.assertEqual(
            response,
            f"There is availability.\n\n{options_text}\n\nBook at the booking engine.",
        )

    def test_unperformed_extra_claim_is_never_sent_when_retries_run_out(self) -> None:
        calls: list[str] = []
        claim = (
            '{"requests":[{"request":"wine","type":"other"}],'
            '"final":"The wine has been added to your reservation."}'
        )
        runner = FakeRunner(
            [
                '{"tool":"get_reservation_details","arguments":{}}',
                claim,
                claim,
                claim,
                "Check-in is 2026-12-20.",  # answer-from-observations step
            ]
        )

        response = self._invoke(runner, self._two_request_tools(calls), user_input="Add wine.")

        self.assertEqual(calls, ["get_reservation_details"])
        self.assertNotIn("has been added", response)
        self.assertEqual(response, "Check-in is 2026-12-20.")

    def test_rate_details_without_document_tool_can_still_answer(self) -> None:
        calls: list[str] = []
        tools = self._rate_and_document_tools("Flexible - Room Only", calls)
        del tools["search_hotel_document"]
        runner = FakeRunner(
            [
                '{"tool":"get_reservation_rate_details","arguments":{}}',
                '{"final":"Your rate is flexible and does not include breakfast."}',
            ]
        )

        response = self._invoke(runner, tools, user_input="What is my rate?")

        self.assertEqual(response, "Your rate is flexible and does not include breakfast.")
        self.assertIn("final", str(runner.schemas[1]))

    def test_prior_reservation_identifiers_are_included_in_model_context(self) -> None:
        runner = FakeRunner(['{"final":"Please clarify."}'])
        history = [
            {"role": "user", "content": "My surname is Example and reservation is R123."},
            {"role": "assistant", "content": "How can I help?"},
        ]
        AgentGraph(runner, {}, front_desk_contact="Front desk").invoke(
            session_id="session-1",
            sender_phone="+34910000000",
            user_input="What are the dates?",
            history=history,
            use_rag=False,
        )
        for prompt in runner.prompts:
            self.assertIn("Example", prompt)
            self.assertIn("R123", prompt)
        self.assertIn("Known guest/reservation context", runner.prompts[0])
        self.assertIn('"reservation_id": "R123"', runner.prompts[0])
        self.assertIn('"guest_name": "Example"', runner.prompts[0])

    def test_tools_context_is_attached_to_prompt_even_without_history(self) -> None:
        runner = FakeRunner(['{"final":"Here are your details."}'])
        AgentGraph(runner, {}, front_desk_contact="Front desk").invoke(
            session_id="session-1",
            sender_phone="+34910000000",
            user_input="What are my reservation details?",
            history=[],
            use_rag=True,
            tools_context={
                "verified_for_phone": True,
                "reservation_id": "R999",
                "last_name": "María García",
            },
        )
        self.assertIn("Known guest/reservation context", runner.prompts[0])
        self.assertIn('"reservation_id": "R999"', runner.prompts[0])
        self.assertIn('"last_name": "María García"', runner.prompts[0])

    def test_agent_can_pass_identifiers_from_previous_messages_to_identity_tool(self) -> None:
        calls: list[tuple[str | None, str | None]] = []

        def verify_guest_identity(
            reservation_id: str | None = None,
            last_name: str | None = None,
            email: str | None = None,
        ) -> dict[str, bool]:
            calls.append((reservation_id, last_name))
            return {"verified": True}

        tool = StructuredTool.from_function(
            verify_guest_identity,
            name="verify_guest_identity",
            description="Verify a guest.",
            args_schema=FindReservationArgs,
        )
        for use_rag in (False, True):
            with self.subTest(use_rag=use_rag):
                runner = FakeRunner([
                    '{"tool":"verify_guest_identity","arguments":'
                    '{"reservation_id":"R123","last_name":"Example"}}',
                    '{"final":"Verified."}',
                ])
                response = AgentGraph(
                    runner, {"verify_guest_identity": tool}, front_desk_contact="Front desk"
                ).invoke(
                    session_id="session-1",
                    sender_phone="+34910000000",
                    user_input="What are the dates?",
                    history=[
                        {"role": "user", "content": "My surname is Example and reservation is R123."}
                    ],
                    use_rag=use_rag,
                )
                self.assertEqual(response, "Verified.")
                self.assertIn("Example", runner.prompts[0])
                self.assertIn("R123", runner.prompts[0])
        self.assertEqual(calls, [("R123", "Example"), ("R123", "Example")])

    def test_invokes_one_tool_then_reassesses(self) -> None:
        calls: list[str] = []

        def lookup(query: str) -> dict[str, str]:
            calls.append(query)
            return {"fact": "available"}

        tool = StructuredTool.from_function(
            lookup,
            name="lookup",
            description="Look up one fact.",
            args_schema=ToolArgs,
        )
        runner = FakeRunner(
            ['{"tool":"lookup","arguments":{"query":"hotel"}}', '{"final":"Found it."}']
        )
        self.assertEqual(self._invoke(runner, {"lookup": tool}), "Found it.")
        self.assertEqual(calls, ["hotel"])

    def test_first_agent_step_requests_a_tool_call_json_schema(self) -> None:
        def lookup(query: str) -> dict[str, str]:
            return {"fact": "available"}

        tool = StructuredTool.from_function(
            lookup,
            name="lookup",
            description="Look up one fact.",
            args_schema=ToolArgs,
        )
        runner = FakeRunner(
            ['{"tool":"lookup","arguments":{"query":"hotel"}}', '{"final":"Found it."}']
        )
        self._invoke(runner, {"lookup": tool})

        first_schema = runner.schemas[0]
        assert first_schema is not None
        self.assertEqual(
            first_schema["anyOf"][0],
            {
                "type": "object",
                "properties": {
                    "tool": {"const": "lookup"},
                    "arguments": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "additionalProperties": False,
                        "required": ["query"],
                    },
                },
                "required": ["tool", "arguments"],
                "additionalProperties": False,
            },
        )
        final_alternative = first_schema["anyOf"][-1]
        self.assertEqual(final_alternative["required"], ["final"])
        self.assertNotIn("requests", final_alternative["properties"])
        self.assertIn("OUTPUT FORMAT", runner.prompts[0])
        self.assertIn('"tool":"<exact name of one available tool>"', runner.prompts[0])

    def test_decision_with_both_tool_and_final_is_rejected(self) -> None:
        calls: list[str] = []

        def lookup(query: str) -> dict[str, str]:
            calls.append(query)
            return {"fact": "available"}

        tool = StructuredTool.from_function(
            lookup, name="lookup", description="Look up one fact.", args_schema=ToolArgs
        )
        runner = FakeRunner(
            ['{"tool":"lookup","arguments":{"query":"hotel"},"final":"Guess"}']
        )
        response = self._invoke(runner, {"lookup": tool})
        self.assertEqual(calls, [])
        self.assertIn("Front desk", response)

    def test_finetuned_response_preserves_tool_observations(self) -> None:
        def lookup(query: str) -> dict[str, str]:
            return {"status": "confirmed", "check_in": "2026-07-01"}

        tool = StructuredTool.from_function(
            lookup,
            name="lookup",
            description="Look up reservation details.",
            args_schema=ToolArgs,
        )
        runner = FakeRunner(
            [
                '{"tool":"lookup","arguments":{"query":"reservation"}}',
                '{"final":"Confirmed for July 1."}',
            ]
        )

        self.assertEqual(
            self._invoke(runner, {"lookup": tool}, use_rag=False),
            "Confirmed for July 1.",
        )
        self.assertIn('"check_in": "2026-07-01"', runner.prompts[1])
        self.assertEqual(len(runner.prompts), 2)

    def test_llm_chooses_hotel_document_search_as_first_step_in_rag_mode(self) -> None:
        calls: list[tuple[str, list[str]]] = []

        def search_hotel_document(
            query: str, seen_chunk_ids: list[str]
        ) -> dict[str, object]:
            calls.append((query, seen_chunk_ids))
            return {
                "found": True,
                "content": "Breakfast is available.",
                "chunk_ids": ["chunk-1"],
            }

        tool = StructuredTool.from_function(
            search_hotel_document,
            name="search_hotel_document",
            description="Retrieve hotel information.",
        )
        runner = FakeRunner(
            [
                '{"tool":"search_hotel_document","arguments":{"query":"breakfast"}}',
                '{"final":"Breakfast is available."}',
            ]
        )

        self.assertEqual(
            self._invoke(runner, {"search_hotel_document": tool}),
            "Breakfast is available.",
        )
        self.assertEqual(calls, [("breakfast", [])])
        self.assertNotIn("Breakfast is available.", runner.prompts[0])
        self.assertIn("search_hotel_document", runner.prompts[0])
        self.assertIn("Breakfast is available.", runner.prompts[1])
        self.assertIn("one additional document search", runner.prompts[0])

    def test_no_tool_runs_before_the_llm_makes_its_first_decision(self) -> None:
        calls: list[str] = []

        def search_hotel_document(
            query: str, seen_chunk_ids: list[str]
        ) -> dict[str, object]:
            calls.append(query)
            return {"found": True, "content": "Unused.", "chunk_ids": ["chunk-1"]}

        tool = StructuredTool.from_function(
            search_hotel_document,
            name="search_hotel_document",
            description="Retrieve hotel information.",
        )
        runner = FakeRunner(['{"final":"Hello! How can I help?"}'])

        self.assertEqual(
            self._invoke(runner, {"search_hotel_document": tool}),
            "Hello! How can I help?",
        )
        self.assertEqual(calls, [])
        self.assertEqual(len(runner.prompts), 1)

    def test_retrieves_second_document_chunk_only_if_first_is_insufficient(self) -> None:
        calls: list[tuple[str, list[str]]] = []

        def search_hotel_document(
            query: str, seen_chunk_ids: list[str]
        ) -> dict[str, object]:
            calls.append((query, seen_chunk_ids.copy()))
            chunk_number = len(seen_chunk_ids) + 1
            return {
                "found": True,
                "content": f"Chunk {chunk_number}",
                "chunk_ids": [f"chunk-{chunk_number}"],
            }

        tool = StructuredTool.from_function(
            search_hotel_document,
            name="search_hotel_document",
            description="Retrieve hotel information.",
        )
        runner = FakeRunner(
            [
                '{"tool":"search_hotel_document","arguments":{"query":"different"}}',
                '{"tool":"search_hotel_document","arguments":{"query":"different"}}',
                '{"final":"Answer from both chunks."}',
            ]
        )

        self.assertEqual(
            self._invoke(runner, {"search_hotel_document": tool}),
            "Answer from both chunks.",
        )
        self.assertEqual(calls, [("different", []), ("different", ["chunk-1"])])
        self.assertIn("- search_hotel_document:", runner.prompts[1])
        # Two sections of one query do not exhaust the turn: other topics can be searched.
        self.assertIn("- search_hotel_document:", runner.prompts[2])

    def test_new_turn_can_reuse_chunks_from_previous_turn(self) -> None:
        calls: list[list[str]] = []

        def search_hotel_document(
            query: str, seen_chunk_ids: list[str]
        ) -> dict[str, object]:
            calls.append(seen_chunk_ids.copy())
            return {
                "found": True,
                "content": f"Answer to {query}",
                "chunk_ids": ["same-chunk"],
            }

        tool = StructuredTool.from_function(
            search_hotel_document,
            name="search_hotel_document",
            description="Search hotel information.",
        )
        for answer in ("First answer", "Second answer"):
            runner = FakeRunner(
                [
                    '{"tool":"search_hotel_document","arguments":{"query":"x"}}',
                    f'{{"final":"{answer}"}}',
                ]
            )
            self.assertEqual(
                self._invoke(runner, {"search_hotel_document": tool}), answer
            )

        self.assertEqual(calls, [[], []])

    def test_enforces_seven_tool_invocations(self) -> None:
        calls: list[str] = []

        def make_tool(name: str) -> StructuredTool:
            def lookup(query: str) -> dict[str, str]:
                calls.append(name)
                return {"fact": query}

            return StructuredTool.from_function(
                lookup,
                name=name,
                description="Look up one fact.",
                args_schema=ToolArgs,
            )

        names = [f"lookup_{index}" for index in range(1, 9)]
        runner = FakeRunner(
            [f'{{"tool":"{name}","arguments":{{"query":"x"}}}}' for name in names]
            + ["We found some information. Contact Front desk for more."]
        )
        response = self._invoke(runner, {name: make_tool(name) for name in names})
        self.assertEqual(calls, names[:7])
        self.assertIn("Front desk", response)
        self.assertIn("Question", runner.prompts[-1])
        self.assertIn("Previous", runner.prompts[-1])
        self.assertNotIn("\\n", runner.prompts[-1])

    def test_repeated_tool_request_answers_from_observations_instead_of_looping(self) -> None:
        calls: list[str] = []

        def get_reservation_details() -> dict[str, str]:
            calls.append("get_reservation_details")
            return {"room_name": "GERANIO"}

        tool = StructuredTool.from_function(
            get_reservation_details,
            name="get_reservation_details",
            description="Get reservation details.",
        )
        runner = FakeRunner(
            [
                '{"tool":"get_reservation_details","arguments":{}}',
                '{"tool":"get_reservation_details","arguments":{}}',
                "Your room is GERANIO.",
            ]
        )
        response = self._invoke(runner, {"get_reservation_details": tool})
        self.assertEqual(response, "Your room is GERANIO.")
        self.assertEqual(calls, ["get_reservation_details"])
        self.assertIn('"room_name": "GERANIO"', runner.prompts[2])
        self.assertIn("do not mention tools", runner.prompts[2])

    def test_reasoning_is_not_sent_as_guest_response(self) -> None:
        runner = FakeRunner(
            [
                '{"tool":"search_hotel_document","arguments":{"query":"car"}}',
                '{"tool":"search_hotel_document","arguments":{"query":"car"}}',
                '{"tool":"search_hotel_document","arguments":{"query":"parking"}}',
                '{"tool":"search_hotel_document","arguments":{"query":"parking"}}',
                # Four sections read: the search tool is exhausted for this turn.
                '{"tool":"search_hotel_document","arguments":{"query":"access"}}',
                (
                    "Thinking Process:\n"
                    "1. Analyze the request.\n"
                    "2. Compare the verified observations.\n"
                    "Final Answer: The car access is through Sa Vall Private Parking."
                ),
            ]
        )
        def search_hotel_document(query: str, seen_chunk_ids: list[str]) -> dict[str, object]:
            return {
                "found": True,
                "content": "Sa Vall Private Parking is the best way to arrive by car.",
                "chunk_ids": [f"{query}-{len(seen_chunk_ids) + 1}"],
            }

        tool = StructuredTool.from_function(
            search_hotel_document,
            name="search_hotel_document",
            description="Search hotel information.",
        )

        response = self._invoke(runner, {"search_hotel_document": tool})

        self.assertEqual(response, "The car access is through Sa Vall Private Parking.")
        self.assertNotIn("Thinking Process", response)

    def test_unfinished_reasoning_uses_safe_fallback(self) -> None:
        runner = FakeRunner(
            [
                '{"tool":"search_hotel_document","arguments":{}}',
                "Thinking Process:\n1. Analyze the request.",
            ]
        )
        tool = StructuredTool.from_function(
            lambda query, seen_chunk_ids: {
                "found": True,
                "content": "Sa Vall Private Parking is the best way to arrive by car.",
                "chunk_ids": ["parking"],
            },
            name="search_hotel_document",
            description="Search hotel information.",
        )

        response = self._invoke(runner, {"search_hotel_document": tool})

        self.assertIn("Front desk", response)
        self.assertNotIn("Thinking Process", response)

    def test_third_search_for_the_same_query_reads_no_new_section(self) -> None:
        reads: list[int] = []

        def search_hotel_document(
            query: str, seen_chunk_ids: list[str]
        ) -> dict[str, object]:
            number = len(seen_chunk_ids) + 1
            reads.append(number)
            return {
                "found": True,
                "content": f"Breakfast is served from 09:00 to 11:00 (chunk {number}).",
                "chunk_ids": [f"chunk-{number}"],
            }

        tool = StructuredTool.from_function(
            search_hotel_document,
            name="search_hotel_document",
            description="Search hotel information.",
        )
        runner = FakeRunner(
            [
                '{"tool":"search_hotel_document","arguments":{}}',
                '{"tool":"search_hotel_document","arguments":{}}',
                '{"tool":"search_hotel_document","arguments":{}}',
                '{"final":"Breakfast is served from 09:00 to 11:00."}',
            ]
        )
        response = self._invoke(runner, {"search_hotel_document": tool})
        self.assertEqual(response, "Breakfast is served from 09:00 to 11:00.")
        self.assertEqual(reads, [1, 2])
        self.assertIn("Two sections were already read for this query", runner.prompts[3])

    def test_retries_a_failed_tool_once_then_finishes(self) -> None:
        calls = 0

        def lookup(query: str) -> dict[str, str]:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise ToolExecutionError("PRIVATE_PROVIDER_ERROR")
            return {"fact": query}

        tool = StructuredTool.from_function(
            lookup,
            name="lookup",
            description="Look up one fact.",
            args_schema=ToolArgs,
        )
        runner = FakeRunner(
            [
                '{"tool":"lookup","arguments":{"query":"hotel"}}',
                '{"tool":"lookup","arguments":{"query":"hotel"}}',
                '{"final":"Found it."}',
            ]
        )
        with self.assertLogs("hotel_assistant.core.graph", level="INFO") as logs:
            self.assertEqual(self._invoke(runner, {"lookup": tool}), "Found it.")
        self.assertEqual(calls, 2)
        output = "\n".join(logs.output)
        self.assertIn("Tool failed:", output)
        self.assertIn("tool=lookup retry=True", output)
        self.assertNotIn("PRIVATE_PROVIDER_ERROR", output)

    def test_repeated_tool_failure_does_not_generate_unverified_fallback(self) -> None:
        def lookup(query: str) -> dict[str, str]:
            raise ToolExecutionError("Provider unavailable.")

        def search_hotel_document(
            query: str, seen_chunk_ids: list[str]
        ) -> dict[str, object]:
            return {"found": True, "content": "Some hotel information.", "chunk_ids": ["one"]}

        tool = StructuredTool.from_function(
            lookup,
            name="lookup",
            description="Look up one fact.",
            args_schema=ToolArgs,
        )
        search = StructuredTool.from_function(
            search_hotel_document,
            name="search_hotel_document",
            description="Search hotel information.",
        )
        runner = FakeRunner([
            '{"tool":"lookup","arguments":{"query":"hotel"}}',
            '{"tool":"lookup","arguments":{"query":"hotel"}}',
            "Invented fallback response.",
        ])
        response = self._invoke(runner, {"lookup": tool, "search_hotel_document": search})
        self.assertIn("Front desk", response)
        self.assertNotIn("Invented", response)
        self.assertEqual(len(runner.prompts), 2)

    def test_full_conversation_interleaving_hotel_info_and_reservation_requests(self) -> None:
        class ConversationCloudbeds:
            def __init__(self) -> None:
                self.added: list[tuple[str, str, float]] = []

            def find_reservations(self, phone: str) -> list[dict[str, Any]]:
                return []

            def verify_reservation_identity(
                self, reservation_id: str, *, last_name: str | None, email: str | None
            ) -> bool:
                return (
                    reservation_id == "3301413412637"
                    and (last_name or "").casefold() == "tschampa"
                )

            def matches_guest_name(self, reservation: dict[str, Any], guest_name: str) -> bool:
                guest = next(iter(reservation.get("guestList", {}).values()), {})
                return str(guest.get("guestLastName", "")).casefold() == guest_name.casefold()

            def get_reservation(self, reservation_id: str) -> dict[str, Any]:
                return {
                    "startDate": "2026-12-10",
                    "endDate": "2026-12-14",
                    "status": "confirmed",
                    "adults": 2,
                    "children": 0,
                    "total": 480.0,
                    "balance": 120.0,
                    "guestList": {
                        "g1": {
                            "guestLastName": "Tschampa",
                            "roomName": "305",
                            "roomTypeName": "Junior Suite",
                        }
                    },
                }

            def list_items(self) -> list[dict[str, Any]]:
                return [
                    {"itemId": "breakfast", "name": "Breakfast", "price": 15.0, "currency": "EUR"}
                ]

            def add_item(self, reservation_id: str, item_id: str, quantity: float) -> dict[str, Any]:
                self.added.append((reservation_id, item_id, quantity))
                return {"success": True}

        class ConversationRetriever:
            def retrieve_next(self, query: str, seen_chunk_ids: list[str]) -> dict[str, Any]:
                if "breakfast" in query.casefold():
                    return {
                        "found": True,
                        "chunk_ids": ["breakfast-1"],
                        "content": "Breakfast is served daily from 07:30 to 10:30.",
                    }
                return {
                    "found": True,
                    "chunk_ids": ["parking-1"],
                    "content": "On-site underground parking is available for 18 EUR per night.",
                }

        cloudbeds = ConversationCloudbeds()
        retriever = ConversationRetriever()
        with tempfile.TemporaryDirectory() as temp_dir:
            database = Database(Path(temp_dir) / "conversation.sqlite3")
            session = database.get_or_create_session("+34910000000")
            session_id = session["session_id"]

            def run_turn(user_message: str, runner_outputs: list[str]) -> tuple[str, list[str]]:
                history = database.recent_messages(session_id, 8)
                verified = database.get_verified_reservations(session_id, time.time())
                tools_context: dict[str, Any] | None = None
                if verified:
                    tools_context = {
                        "verified_for_phone": True,
                        "reservation_id": verified[0]["reservation_id"],
                    }
                    if verified[0].get("guest_name"):
                        tools_context["last_name"] = verified[0]["guest_name"]
                tools = build_tools(
                    database=database,
                    session_id=session_id,
                    sender_phone="+34910000000",
                    current_message=user_message,
                    cloudbeds=cloudbeds,  # type: ignore[arg-type]
                    retriever=retriever,  # type: ignore[arg-type]
                )
                runner = FakeRunner(runner_outputs)
                reply = AgentGraph(runner, tools, front_desk_contact="Front desk").invoke(
                    session_id=session_id,
                    sender_phone="+34910000000",
                    user_input=user_message,
                    history=history,
                    use_rag=True,
                    tools_context=tools_context,
                )
                database.save_turn(session_id, "+34910000000", user_message, reply, True)
                return reply, runner.prompts

            reply_1, _ = run_turn(
                "What time is breakfast served?",
                [
                    '{"tool":"search_hotel_document","arguments":{"query":"breakfast hours"}}',
                    '{"final":"Breakfast is served daily from 07:30 to 10:30."}',
                ],
            )
            self.assertIn("07:30", reply_1)

            reply_2, _ = run_turn(
                "My last name is Tschampa and my reservation ID is 3301413412637. "
                "What are my check-in and check-out dates?",
                [
                    '{"tool":"get_reservation_details","arguments":'
                    '{"reservation_id":"3301413412637","last_name":"Tschampa"}}',
                    '{"final":"Your check-in is 2026-12-10 and check-out is 2026-12-14."}',
                ],
            )
            self.assertIn("2026-12-10", reply_2)
            self.assertTrue(database.is_verified(session_id, "3301413412637", time.time()))

            reply_3, _ = run_turn(
                "Do you have parking available?",
                [
                    '{"tool":"search_hotel_document","arguments":{"query":"parking"}}',
                    '{"final":"Yes, on-site underground parking is 18 EUR per night."}',
                ],
            )
            self.assertIn("18 EUR", reply_3)

            reply_4, prompts_4 = run_turn(
                "What is my pending balance?",
                [
                    '{"tool":"get_reservation_details","arguments":{}}',
                    '{"final":"Your pending balance for reservation 3301413412637 is 120.0 EUR."}',
                ],
            )
            self.assertIn("120.0", reply_4)
            self.assertIn('"reservation_id": "3301413412637"', prompts_4[0])
            self.assertIn('"last_name": "Tschampa"', prompts_4[0])

            reply_5, _ = run_turn(
                "Can I add 2 breakfasts to my booking?",
                [
                    '{"tool":"manage_reservation_extra","arguments":'
                    '{"item_name":"Breakfast","quantity":2}}',
                    '{"final":"Enjoy your stay!"}',
                ],
            )
            # The final answer omitted the confirmation, so the graph guarantees it.
            self.assertEqual(
                reply_5,
                "I've added Breakfast to your reservation (quantity: 2). Enjoy your stay!",
            )
            self.assertEqual(cloudbeds.added, [("3301413412637", "breakfast", 2.0)])

    def test_extra_request_matches_catalog_item_or_leaves_a_note(self) -> None:
        class ExtrasCloudbeds:
            def __init__(self) -> None:
                self.items = [
                    {"itemID": "1051504", "name": "RED WINE", "price": 20},
                    {"itemID": "1135516", "name": "BREAKFAST", "price": 15},
                ]
                self.added: list[tuple[str, str, float]] = []
                self.notes: list[tuple[str, str]] = []

            def get_reservation(self, reservation_id: str) -> dict[str, Any]:
                return {"guestList": {"g": {"guestLastName": "Tschampa"}}}

            def matches_guest_name(self, reservation: dict[str, Any], name: str) -> bool:
                return name.casefold() == "tschampa"

            def list_items(self) -> list[dict[str, Any]]:
                return self.items

            def add_item(self, reservation_id: str, item_id: str, quantity: float) -> dict[str, Any]:
                self.added.append((reservation_id, item_id, quantity))
                return {"success": True}

            def add_reservation_note(self, reservation_id: str, note: str) -> dict[str, Any]:
                self.notes.append((reservation_id, note))
                return {"success": True}

        matcher_answers = iter(['{"name": "RED WINE"}', '{"name": null}'])
        cloudbeds = ExtrasCloudbeds()
        with tempfile.TemporaryDirectory() as temp_dir:
            database = Database(Path(temp_dir) / "extras.sqlite3")
            session_id = database.get_or_create_session("+34910000000")["session_id"]
            database.save_turn(
                session_id,
                "+34910000000",
                "My last name is Tschampa and my reservation ID is 3301413412637.",
                "Thank you.",
                True,
            )

            def run_turn(message: str, outputs: list[str]) -> str:
                tools = build_tools(
                    database=database,
                    session_id=session_id,
                    sender_phone="+34910000000",
                    current_message=message,
                    cloudbeds=cloudbeds,  # type: ignore[arg-type]
                    retriever=None,
                    item_matcher=lambda prompt: next(matcher_answers),
                )
                reply = AgentGraph(
                    FakeRunner(outputs), tools, front_desk_contact="Front desk"
                ).invoke(
                    session_id=session_id,
                    sender_phone="+34910000000",
                    user_input=message,
                    history=database.recent_messages(session_id, 8),
                    use_rag=True,
                )
                database.save_turn(session_id, "+34910000000", message, reply, True)
                return reply

            reply = run_turn(
                "I want to add a bottle of wine to my reservation",
                [
                    '{"tool":"manage_reservation_extra","arguments":'
                    '{"request":"bottle of wine","quantity":1}}',
                    '{"requests":[{"request":"add wine","type":'
                    '"add_extra"}],'
                    '"final":"I\'ve added a bottle of RED WINE to your reservation."}',
                ],
            )
            # The model's own confirmation names the item, so nothing is prepended.
            self.assertEqual(reply, "I've added a bottle of RED WINE to your reservation.")
            self.assertEqual(cloudbeds.added, [("3301413412637", "1051504", 1.0)])
            self.assertEqual(cloudbeds.notes, [])

            reply = run_turn(
                "I want to rent a surfboard for tomorrow",
                [
                    '{"tool":"manage_reservation_extra","arguments":'
                    '{"request":"surfboard rental for tomorrow","quantity":1}}',
                    '{"final":"I saved your request and the hotel will confirm it later."}',
                ],
            )
            self.assertIn("confirm it later", reply)
            self.assertEqual(
                cloudbeds.notes,
                [
                    (
                        "3301413412637",
                        "[WhatsApp extra request - pending confirmation] "
                        "surfboard rental for tomorrow (quantity: 1)",
                    )
                ],
            )
            self.assertEqual(len(cloudbeds.added), 1)

    def test_real_cloudbeds_conversation_flow(self) -> None:
        settings = Settings()
        if not settings.cloudbeds_api_key:
            self.skipTest("CLOUDBEDS_API_KEY is not configured in .env or environment.")

        cloudbeds = CloudbedsClient(
            settings.cloudbeds_base_url,
            settings.cloudbeds_api_key,
            settings.cloudbeds_property_id,
            settings.request_timeout_seconds,
        )

        class LocalHotelRetriever:
            def retrieve_next(self, query: str, seen_chunk_ids: list[str]) -> dict[str, Any]:
                return {
                    "found": True,
                    "chunk_ids": ["info-1"],
                    "content": "Check-in starts at 15:00 and check-out is until 12:00.",
                }

        retriever = LocalHotelRetriever()
        with tempfile.TemporaryDirectory() as temp_dir:
            database = Database(Path(temp_dir) / "real_cloudbeds.sqlite3")
            session = database.get_or_create_session("+34910000000")
            session_id = session["session_id"]

            def run_turn(user_message: str, runner_outputs: list[str]) -> tuple[str, list[str]]:
                history = database.recent_messages(session_id, 8)
                verified = database.get_verified_reservations(session_id, time.time())
                tools_context: dict[str, Any] | None = None
                if verified:
                    tools_context = {
                        "verified_for_phone": True,
                        "reservation_id": verified[0]["reservation_id"],
                    }
                    if verified[0].get("guest_name"):
                        tools_context["last_name"] = verified[0]["guest_name"]
                tools = build_tools(
                    database=database,
                    session_id=session_id,
                    sender_phone="+34910000000",
                    current_message=user_message,
                    cloudbeds=cloudbeds,
                    retriever=retriever,  # type: ignore[arg-type]
                )
                runner = FakeRunner(runner_outputs)
                reply = AgentGraph(runner, tools, front_desk_contact="Front desk").invoke(
                    session_id=session_id,
                    sender_phone="+34910000000",
                    user_input=user_message,
                    history=history,
                    use_rag=True,
                    tools_context=tools_context,
                )
                database.save_turn(session_id, "+34910000000", user_message, reply, True)
                return reply, runner.prompts

            reply_1, _ = run_turn(
                "What time is check-in?",
                # No document tool in this flow: the answer must not state an unsourced time.
                ['{"final":"Check-in times are shown at reception."}'],
            )
            self.assertIn("Check-in", reply_1)

            reply_2, prompts_2 = run_turn(
                "My last name is Tschampa and my reservation ID is 3301413412637. "
                "What are my reservation details?",
                [
                    '{"tool":"get_reservation_details","arguments":'
                    '{"reservation_id":"3301413412637","last_name":"Tschampa"}}',
                    '{"final":"Your reservation 3301413412637 is verified."}',
                ],
            )
            self.assertIn("3301413412637", reply_2)
            self.assertTrue(database.is_verified(session_id, "3301413412637", time.time()))
            self.assertIn('"check_in"', prompts_2[-1])

            reply_3, prompts_3 = run_turn(
                "What extras are available for my booking?",
                [
                    '{"tool":"get_available_extras","arguments":{}}',
                    '{"final":"Here are the available extras."}',
                ],
            )
            self.assertIn("available extras", reply_3.casefold())
            self.assertIn('"reservation_id": "3301413412637"', prompts_3[0])
            self.assertIn('"last_name": "Tschampa"', prompts_3[0])
            self.assertIn('"items"', prompts_3[-1])

    def test_real_cloudbeds_with_real_llm(self) -> None:
        settings = Settings()
        if not settings.cloudbeds_api_key:
            self.skipTest("CLOUDBEDS_API_KEY is not configured in .env or environment.")
        model_path = (
            settings.base_model_path if settings.use_rag else settings.finetuned_model_path
        ) or settings.base_model_path or settings.finetuned_model_path
        if (model_path is None or not model_path.is_file()) and (
            settings.llm_hf_repo_id and settings.llm_hf_filename
        ):
            from huggingface_hub import hf_hub_download

            model_path = Path(
                hf_hub_download(
                    repo_id=settings.llm_hf_repo_id,
                    filename=settings.llm_hf_filename,
                    cache_dir=settings.llm_hf_cache_dir,
                    token=False,
                    local_files_only=True,
                )
            )
        if model_path is None or not model_path.is_file():
            self.skipTest("Local GGUF model file is not configured or missing.")

        cloudbeds = CloudbedsClient(
            settings.cloudbeds_base_url,
            settings.cloudbeds_api_key,
            settings.cloudbeds_property_id,
            settings.request_timeout_seconds,
        )
        runner = LlamaCppRunner(model_path, settings)
        expected_record = cloudbeds.get_reservation("3301413412637")
        expected_check_in = str(expected_record.get("startDate", ""))
        expected_check_out = str(expected_record.get("endDate", ""))
        expected_balance = str(expected_record.get("balance", ""))

        with tempfile.TemporaryDirectory() as temp_dir:
            database = Database(Path(temp_dir) / "real_llm_cloudbeds.sqlite3")
            session = database.get_or_create_session("+34910000000")
            session_id = session["session_id"]

            def run_turn(user_message: str) -> str:
                history = database.recent_messages(session_id, 8)
                verified = database.get_verified_reservations(session_id, time.time())
                tools_context: dict[str, Any] | None = None
                if verified:
                    tools_context = {
                        "verified_for_phone": True,
                        "reservation_id": verified[0]["reservation_id"],
                    }
                    if verified[0].get("guest_name"):
                        tools_context["last_name"] = verified[0]["guest_name"]
                tools = build_tools(
                    database=database,
                    session_id=session_id,
                    sender_phone="+34910000000",
                    current_message=user_message,
                    cloudbeds=cloudbeds,
                    retriever=None,
                )
                reply = AgentGraph(
                    runner,
                    tools,
                    front_desk_contact=settings.front_desk_contact or "Front desk",
                ).invoke(
                    session_id=session_id,
                    sender_phone="+34910000000",
                    user_input=user_message,
                    history=history,
                    use_rag=True,
                    tools_context=tools_context,
                )
                database.save_turn(session_id, "+34910000000", user_message, reply, True)
                return reply

            reply_1 = run_turn(
                "My last name is Tschampa and my reservation ID is 3301413412637. "
                "What are my check-in and check-out dates?"
            )
            self.assertTrue(database.is_verified(session_id, "3301413412637", time.time()))
            check_in_date = date.fromisoformat(expected_check_in)
            check_out_date = date.fromisoformat(expected_check_out)
            self.assertTrue(
                expected_check_in in reply_1
                or (
                    check_in_date.strftime("%B").casefold() in reply_1.casefold()
                    and str(check_in_date.day) in reply_1
                ),
                f"Expected check-in {expected_check_in} in reply: {reply_1}",
            )
            self.assertTrue(
                expected_check_out in reply_1
                or (
                    check_out_date.strftime("%B").casefold() in reply_1.casefold()
                    and str(check_out_date.day) in reply_1
                ),
                f"Expected check-out {expected_check_out} in reply: {reply_1}",
            )

            reply_2 = run_turn("What is my pending balance?")
            normalized_balance = (
                expected_balance.rstrip("0").rstrip(".")
                if "." in expected_balance
                else expected_balance
            )
            self.assertIn(normalized_balance, reply_2)

            expected_guest = next(iter(expected_record.get("guestList", {}).values()), {})
            expected_room_name = str(expected_guest.get("roomName", ""))
            if expected_room_name:
                reply_3 = run_turn("What is the exact name of my assigned room?")
                self.assertIn(expected_room_name.casefold(), reply_3.casefold())

    def test_llm_routes_hybrid_question_to_reservation_then_hotel_document(self) -> None:
        tool_order: list[str] = []

        def get_reservation_details(
            reservation_id: str | None = None, last_name: str | None = None
        ) -> dict[str, object]:
            tool_order.append("get_reservation_details")
            return {
                "reservation_id": reservation_id or "3301413412637",
                "room_type": "Standard Double Room",
                "room_name": "GERANIO",
            }

        def search_hotel_document(
            query: str, seen_chunk_ids: list[str]
        ) -> dict[str, object]:
            tool_order.append("search_hotel_document")
            return {
                "found": True,
                "content": "Standard Double Room features a walk-in shower (no bathtub).",
                "chunk_ids": ["room-amenities-1"],
            }

        reservation_tool = StructuredTool.from_function(
            get_reservation_details,
            name="get_reservation_details",
            description="Get reservation details.",
        )
        search_tool = StructuredTool.from_function(
            search_hotel_document,
            name="search_hotel_document",
            description="Search hotel information.",
        )
        runner = FakeRunner(
            [
                '{"tool":"get_reservation_details","arguments":{}}',
                '{"tool":"search_hotel_document","arguments":{"query":"Standard Double Room bathtub"}}',
                '{"final":"Your Standard Double Room (GERANIO) has a walk-in shower and no bathtub."}',
            ]
        )
        reply = AgentGraph(
            runner,
            {
                "get_reservation_details": reservation_tool,
                "search_hotel_document": search_tool,
            },
            front_desk_contact="Front desk",
        ).invoke(
            session_id="session-1",
            sender_phone="+34910000000",
            user_input="Does my room have a bathtub?",
            history=[],
            use_rag=True,
            tools_context={
                "verified_for_phone": True,
                "reservation_id": "3301413412637",
                "last_name": "Tschampa",
            },
        )
        self.assertEqual(tool_order, ["get_reservation_details", "search_hotel_document"])
        self.assertIn("no bathtub", reply.casefold())
        self.assertIn("get_reservation_details", runner.prompts[0])
        self.assertIn("search_hotel_document", runner.prompts[0])


if __name__ == "__main__":
    unittest.main()

