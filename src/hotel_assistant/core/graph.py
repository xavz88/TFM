"""LangGraph agent: plan the message (split), resolve general hotel questions, then a
bounded tool-selection loop for the remaining requests."""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import date
from typing import Any, NotRequired, TypedDict, cast

from langchain_core.tools import StructuredTool
from langchain_core.tools.base import ToolException
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field, ValidationError, model_validator

from hotel_assistant.core.prompts import SPLIT_PROMPT, agent_prompt
from hotel_assistant.core.tool_registry import (
    MAX_PLAN_REQUESTS,
    ToolExecutionError,
    decision_schema,
    describe_tools,
    plan_schema,
)
from hotel_assistant.models.runtime import ModelRunner

LOGGER = logging.getLogger(__name__)
# Retrieval is progressive (one chunk per call), so it is the only tool allowed to repeat in a turn.
_REPEATABLE_TOOL = "search_hotel_document"
_RATE_TOOL = "get_reservation_rate_details"
_EXTRA_TOOL = "manage_reservation_extra"
# Several requests in one message (e.g. rate -> document -> extra -> document, plus a
# reservation lookup) need more than 4 steps; each step adds latency, so the cap stays low.
_MAX_TOOL_CALLS = 7
# Final answers rejected for unhandled requests before the answer is accepted as is.
_MAX_COVERAGE_RETRIES = 2
_WRITE_CLAIM_ISSUE = "unperformed extra"
# Request types of the final-answer checklist and the tools each type needs. The model
# classifies each request; the code decides which observation it requires, so a request
# cannot be credited to an unrelated tool that happened to run.
_REQUEST_TYPE_TOOLS: dict[str, tuple[str, ...]] = {
    "hotel_information": ("search_hotel_document",),
    "availability": ("check_room_availability",),
    "reservation_details": ("get_reservation_details",),
    "rate_policy": ("get_reservation_rate_details", "search_hotel_document"),
    "add_extra": ("manage_reservation_extra",),
    "extras_catalog": ("get_available_extras",),
    "other": (),
}
# RAG mode reads at most 2 document sections per query (FR-05) and this many per turn,
# so a message with several hotel questions can search each of them.
_MAX_RETRIEVED_CHUNKS = 4
_MAX_CHUNKS_PER_QUERY = 2
# A final answer saying requested information is missing.
# Only phrasings about missing *information*: "a room is not available" is a valid answer.
_UNAVAILABLE_RE = re.compile(
    r"\binformation\s+(?:is\s+)?(?:not|isn't)\s+(?:currently\s+)?available\b|"
    r"\bnot\s+available\s+in\s+the\s+(?:current\s+)?information\b|"
    r"\b(?:is\s+)?not\s+(?:specified|mentioned|listed)\s+in\b|"
    r"\b(?:does|do)(?:n't|\s+not)\s+(?:specify|mention|list)\b|"
    r"\bI\s+do(?:n't|\s+not)\s+have\s+(?:that|this|the|any)?\s*information\b|"
    r"\bno\s+information\b",
    re.IGNORECASE,
)
# Marker in forced_tools: the next step must call some tool, whichever the model chooses.
_ANY_TOOL = "*"
# An answer that promises to look something up instead of answering it.
_STALL_RE = re.compile(
    r"\b(?:allow me a moment|one moment|let me (?:check|retrieve|look|find)|"
    r"I(?:'ll| will| need to| am going to|'m going to) (?:check|retrieve|look|find)|"
    r"I(?:'m| am) (?:checking|retrieving|looking)|please wait)\b",
    re.IGNORECASE,
)
# Template placeholders copied from the prompt instead of a real answer.
_PLACEHOLDER_RE = re.compile(r"<[a-z][a-z _-]{2,}>", re.IGNORECASE)
# A final answer explaining the policy through the rate's name instead of stating it.
_RATE_NAME_TALK_RE = re.compile(
    r"\brate(?:'s)?\s+(?:is\s+)?(?:named|called)\b|\brate\s+name\b|\btags?\b",
    re.IGNORECASE,
)
# A final answer that reports an extra as added or noted on the reservation.
_WRITE_CLAIM_RE = re.compile(
    r"\b(?:has|have|was|were|is|are)\s+(?:now\s+)?(?:been\s+)?(?:successfully\s+)?"
    r"(?:added|noted)\b|\b(?:I|we)(?:'ve|\s+have)\s+(?:now\s+)?(?:added|noted)\b",
    re.IGNORECASE,
)
_RESERVATION_ID_STOPWORDS = {
    "is",
    "es",
    "the",
    "my",
    "mi",
    "for",
    "and",
    "with",
    "details",
    "status",
    "number",
    "code",
    "id",
}
_RESERVATION_ID_RE = re.compile(
    r"\b(?:reservation(?:\s+(?:id|number|code))?|booking(?:\s+(?:id|number|code))?|"
    r"id\s*reserva|n[úu]mero\s+de\s+reserva|c[óo]digo\s+de\s+reserva|"
    r"reserva(?:\s+(?:id|n[úu]mero))?)\b\s*(?:is|es|:|#)?\s*"
    r"((?=[A-Za-z0-9-]*\d)[A-Za-z0-9][A-Za-z0-9-]{1,19})\b",
    re.IGNORECASE,
)
_THINKING_BLOCK_RE = re.compile(r"(?is)<think>.*?</think>\s*")
_FINAL_ANSWER_RE = re.compile(
    r"(?ism)^\s*(?:thinking\s+process|analysis|reasoning)\s*:.*?"
    r"^\s*(?:final\s+answer|answer)\s*:\s*"
)
_ANSWER_LABEL_RE = re.compile(r"(?is)^\s*(?:final\s+answer|answer)\s*:\s*")
_GUEST_NAME_RE = re.compile(
    r"\b(?:my\s+(?:full\s+)?name\s+is|my\s+surname\s+is|my\s+last\s+name\s+is|"
    r"i\s+am|i'm|mi\s+nombre\s+es|mi\s+apellido\s+es|me\s+llamo|soy)\s+"
    r"([A-ZÁÉÍÓÚÜÑa-záéíóúüñ]+(?:\s+[A-ZÁÉÍÓÚÜÑa-záéíóúüñ]+){0,3}?)"
    r"(?=\s*(?:[,.;!?]|\b(?:and|y|con|with|my|mi)\b|$))",
    re.IGNORECASE,
)


class RequestCoverage(BaseModel):
    """One request found in the guest's message and its type."""

    request: str
    type: str


class RequestPlan(BaseModel):
    """Output of the split step: the guest's message as separate typed requests."""

    requests: list[RequestCoverage] = Field(min_length=1)


class AgentDecision(BaseModel):
    """One agent step: either a tool call with its arguments or a final answer."""

    tool: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    final: str | None = None
    # Former per-answer checklist; the plan of the split step replaced it (FR-03). Accepted
    # and ignored so an older decision still validates.
    requests: list[RequestCoverage] = Field(default_factory=list)
    # Internal interpretation notes for policy answers; logged, never sent to the guest.
    reasoning: str | None = None

    @model_validator(mode="after")
    def exactly_one_action(self) -> AgentDecision:
        if (self.tool is None) == (self.final is None):
            raise ValueError("A decision must contain either a tool or a final answer.")
        return self


class AgentState(TypedDict):
    session_id: str
    sender_phone: str
    user_input: str
    history: list[dict[str, str]]
    guest_context: str
    use_rag: bool
    front_desk_contact: str
    observations: list[str]
    invocations: int
    executed_tools: list[str]
    retrieval_seen: dict[str, list[str]]
    # The message's requests from the split step: [{"request": ..., "type": ...}].
    plan: list[dict[str, str]]
    # Fine-tuned knowledge-step answers: [{"request": ..., "answer": ...}].
    knowledge: list[dict[str, str]]
    response: NotRequired[str]
    decision: NotRequired[dict[str, Any]]
    last_tool: NotRequired[str]
    last_arguments: NotRequired[dict[str, Any]]
    last_error: NotRequired[str]
    retry_used: NotRequired[bool]
    # Set when a final answer was rejected because a request was not handled yet.
    coverage_retry: NotRequired[bool]
    coverage_retries: NotRequired[int]
    pending_note: NotRequired[str]
    # Tools the next step must call because a rejected answer lacked their observation.
    forced_tools: NotRequired[list[str]]
    # Last final answer rejected by the coverage check, and whether the current tool step
    # was forced by that rejection: if the forced tool fails, that answer is returned.
    rejected_final: NotRequired[str]
    coverage_step: NotRequired[bool]
    # Confirmations of extras added this turn that the final answer must contain.
    confirmations: NotRequired[list[str]]


class AgentGraph:
    """Compiles one state graph; persistent state remains in SQLite."""

    def __init__(
        self,
        runner: ModelRunner,
        tools: dict[str, StructuredTool],
        *,
        front_desk_contact: str,
        booking_engine_url: str | None = None,
    ) -> None:
        self._runner = runner
        self._tools = tools
        self._front_desk_contact = front_desk_contact
        self._booking_engine_url = booking_engine_url
        self._graph = self._build_graph()

    def _build_graph(self) -> Any:
        graph = StateGraph(AgentState)
        graph.add_node("split", self._split_node)
        graph.add_node("resolve", self._resolve_node)
        graph.add_node("agent", self._agent_node)
        graph.add_node("tool", self._tool_node)
        graph.add_node("fallback", self._fallback_node)
        graph.set_entry_point("split")
        graph.add_edge("split", "resolve")
        graph.add_conditional_edges(
            "resolve",
            lambda state: "end" if state.get("response") else "agent",
            {"agent": "agent", "end": END},
        )
        graph.add_conditional_edges(
            "agent",
            self._after_agent,
            {"agent": "agent", "tool": "tool", "fallback": "fallback", "end": END},
        )
        graph.add_conditional_edges(
            "tool",
            self._after_tool,
            {"agent": "agent", "fallback": "fallback", "end": END},
        )
        graph.add_edge("fallback", END)
        return graph.compile()

    def _split_node(self, state: AgentState) -> dict[str, Any]:
        """FR-03: the LLM splits the message into typed, self-contained requests."""
        prompt = SPLIT_PROMPT.invoke(
            {
                "current_date": date.today().strftime("%A %Y-%m-%d"),
                "history": json.dumps(state["history"], ensure_ascii=False),
                "user_input": state["user_input"],
            }
        ).to_string()
        started = time.monotonic()
        try:
            raw = self._runner.complete(
                prompt, json_mode=True, schema=plan_schema(list(_REQUEST_TYPE_TOOLS))
            )
            plan = RequestPlan.model_validate_json(raw)
        except (RuntimeError, ValueError) as exc:
            LOGGER.warning(
                "Request split failed; continuing without a plan: session=%s error_type=%s",
                state["session_id"],
                type(exc).__name__,
            )
            return {"plan": []}
        items = [
            {"request": item.request.strip(), "type": item.type}
            for item in plan.requests[:MAX_PLAN_REQUESTS]
            if item.request.strip() and item.type in _REQUEST_TYPE_TOOLS
        ]
        LOGGER.info(
            "Request split finished: session=%s types=%s elapsed=%.2fs",
            state["session_id"],
            [item["type"] for item in items],
            time.monotonic() - started,
        )
        return {"plan": items}

    def _resolve_node(self, state: AgentState) -> dict[str, Any]:
        """FR-03, FR-05, FR-06: answer the plan's general hotel questions with the mode's
        knowledge source before the agent loop handles the rest."""
        questions = [
            item["request"] for item in state["plan"] if item["type"] == "hotel_information"
        ][:_MAX_RETRIEVED_CHUNKS]
        if not questions:
            return {}
        if state["use_rag"]:
            if _REPEATABLE_TOOL not in self._tools:
                return {}
            current: dict[str, Any] = dict(state)
            for question in questions:
                step = self._execute_tool(
                    cast(AgentState, current), _REPEATABLE_TOOL, {"query": question}
                )
                if step.get("last_error"):
                    # The agent can still search; a failed upfront search is not a turn error.
                    current["invocations"] = step["invocations"]
                    continue
                current.update(step)
            return {
                key: current[key]
                for key in ("invocations", "observations", "retrieval_seen", "executed_tools")
            }
        answers: list[dict[str, str]] = []
        for question in questions:
            LOGGER.info("Knowledge step started: session=%s", state["session_id"])
            try:
                raw_answer = self._runner.complete(question)
            except RuntimeError:
                LOGGER.warning("Knowledge step failed: session=%s", state["session_id"])
                continue
            answer = _clean_guest_response(raw_answer)
            if not answer or _is_json(answer) or self._leaks_tool_instructions(answer):
                LOGGER.warning("Knowledge step answer discarded: session=%s", state["session_id"])
                continue
            answers.append({"request": question, "answer": answer})
        updates: dict[str, Any] = {"knowledge": answers}
        only_general = all(item["type"] == "hotel_information" for item in state["plan"])
        if only_general and answers and len(answers) == len(state["plan"]):
            # FR-06: nothing left for the agent; the knowledge answers are the response.
            updates["response"] = " ".join(entry["answer"] for entry in answers)
        return updates

    def _agent_node(self, state: AgentState) -> dict[str, Any]:
        if state.get("last_error") and state.get("retry_used"):
            LOGGER.warning("Agent retry exhausted: session=%s", state["session_id"])
            return {"response": self._safe_fallback(state)}
        available_tools = self._tools
        retrieved_chunk_count = len(
            {
                chunk_id
                for chunk_ids in state["retrieval_seen"].values()
                for chunk_id in chunk_ids
            }
        )
        if state["use_rag"] and retrieved_chunk_count >= _MAX_RETRIEVED_CHUNKS:
            available_tools = {
                name: tool
                for name, tool in self._tools.items()
                if name != "search_hotel_document"
            }
        # Fine-tuned mode answers hotel facts from training: the document is offered only to
        # interpret the booked rate, so it becomes available after the rate tool (FR-06, FR-08).
        if not state["use_rag"] and _RATE_TOOL not in state["executed_tools"]:
            available_tools = {
                name: tool for name, tool in available_tools.items() if name != _REPEATABLE_TOOL
            }
        if state.get("last_error") and state.get("last_tool"):
            available_tools = {state["last_tool"]: self._tools[state["last_tool"]]}
        # FR-08: rate details give the reservation's rateName, but only the official document
        # explains how to interpret it (meal inclusion, payment, cancellation). Once the rate
        # tool has run, the LLM must request the document before it may answer.
        policy_lookup_required = (
            not state.get("last_error")
            and _RATE_TOOL in state["executed_tools"]
            and not _searched_after_rate(state["executed_tools"])
            and _REPEATABLE_TOOL in available_tools
        )
        # After rate details and the policy document are both observed, the answer states the
        # policy. The rate tool already applies the document's tag rules (rate_policy), so no
        # free-form reasoning is generated: it ran away on multi-request messages.
        policy_interpretation = _searched_after_rate(state["executed_tools"])
        mode_note = ""
        if policy_interpretation:
            mode_note = (
                " The rate details and the hotel policy are in the observations. The "
                "rate_policy field states whether breakfast is included and whether the rate "
                "is flexible or non-refundable, following the official document's rules; use "
                "it with the document's policy text. The final answer only states the "
                "resulting policy for the guest's question; it never quotes the rate name, "
                "never mentions tags, and never explains how the policy was determined."
            )
        if policy_lookup_required:
            available_tools = {_REPEATABLE_TOOL: self._tools[_REPEATABLE_TOOL]}
            mode_note = (
                " The reservation rate details are in the observations. Now call "
                "search_hotel_document with a short query about the rate name and the policy "
                "the guest asked about (for example meal inclusion, payment or cancellation), "
                "so the rate name is interpreted with the official hotel policy. If the rate "
                "name lacks a tag, the document's default rule for that case applies. In the "
                "final answer, do not quote the rate name or its tags; just give the policy."
            )
            LOGGER.info(
                "Official policy lookup required after rate details: session=%s",
                state["session_id"],
            )
        if state.get("pending_note"):
            mode_note += " " + str(state["pending_note"])
        # A final answer was rejected for a missing observation: the next step must call one
        # of the missing tools (grammar-enforced), so the model cannot answer around it again.
        forced = [
            tool
            for tool in state.get("forced_tools", [])
            if tool in available_tools
            and (tool == _REPEATABLE_TOOL or tool not in state["executed_tools"])
        ]
        coverage_forced = bool(forced) and not policy_lookup_required
        if coverage_forced:
            available_tools = {tool: self._tools[tool] for tool in forced}
        elif _ANY_TOOL in state.get("forced_tools", []) and available_tools:
            # The previous answer only promised to check: some tool must run now.
            coverage_forced = True
        iteration = state["invocations"] + 1
        LOGGER.info(
            "LLM evaluation started: session=%s iteration=%d tool_calls=%d",
            state["session_id"],
            iteration,
            state["invocations"],
        )
        started = time.monotonic()
        prompt_value = agent_prompt(state["use_rag"]).invoke(
            {
                "front_desk_contact": state["front_desk_contact"] or self._front_desk_contact,
                "booking_engine_url": self._booking_engine_url
                or f"not configured; contact the front desk at {self._front_desk_contact}",
                "tool_descriptions": describe_tools(available_tools),
                "guest_context": state["guest_context"],
                "current_date": date.today().strftime("%A %Y-%m-%d"),
                "history": json.dumps(state["history"], ensure_ascii=False),
                "user_input": state["user_input"],
                "observations": "\n".join(state["observations"]),
                "plan": _plan_text(state),
                "mode_instructions": (
                    "FINE-TUNED MODE: General hotel questions marked (answered separately) "
                    "are answered from your fine-tuned hotel knowledge and added to your "
                    "answer; do not repeat them. Answer any other general hotel question "
                    "from your fine-tuned hotel knowledge, without a tool. You MUST use the "
                    "appropriate reservation tool for every guest-specific request (the "
                    "guest's reservation, availability for new dates, extras). "
                    "search_hotel_document is only for interpreting the guest's booked rate "
                    "(breakfast inclusion, payment, cancellation) after "
                    "get_reservation_rate_details; never use it for other questions."
                    if not state["use_rag"]
                    else
                    "RAG MODE: The hotel document sections found for the planned "
                    "hotel_information requests are already in the observations; answer "
                    "them from those sections. If a section does not answer its request, or "
                    "the guest asks a general hotel-fact question that is not planned, call "
                    "search_hotel_document with a short query about exactly that topic. You "
                    "MUST use the appropriate reservation tool for every guest-specific "
                    "reservation request. Do not compose a final answer from model "
                    "knowledge alone."
                ) + mode_note,
            }
        )
        # Grammar-constrained decoding: a tool step is always {"tool": <available tool>,
        # "arguments": {...}} matching that tool's schema; otherwise {"final": "..."}.
        raw_decision = self._runner.complete(
            prompt_value.to_string(),
            json_mode=True,
            schema=decision_schema(
                available_tools,
                # After a tool error the single retry must call the tool again.
                allow_final=not (
                    policy_lookup_required
                    or coverage_forced
                    or bool(state.get("last_error") and state.get("last_tool"))
                ),
            ),
        )
        LOGGER.info(
            "LLM evaluation finished: session=%s iteration=%d elapsed=%.2fs",
            state["session_id"],
            iteration,
            time.monotonic() - started,
        )
        try:
            raw = json.loads(raw_decision)
            decision = AgentDecision.model_validate(raw)
        except (json.JSONDecodeError, ValidationError, TypeError) as exc:
            LOGGER.warning("LLM returned an invalid decision: session=%s", state["session_id"])
            return {
                "last_error": f"Malformed model decision: {exc}",
                "observations": state["observations"] + ["The model returned a malformed decision."],
                "response": self._safe_fallback(state),
            }
        if decision.final is not None:
            if state.get("last_error"):
                LOGGER.warning("Agent could not recover from a tool error: session=%s", state["session_id"])
                return {"response": self._safe_fallback(state)}
            if self._leaks_tool_instructions(decision.final):
                LOGGER.warning("Agent final response leaked tool names: session=%s", state["session_id"])
                return {"response": self._safe_fallback(state)}
            if decision.reasoning:
                LOGGER.debug(
                    "Policy interpretation: session=%s reasoning=%s",
                    state["session_id"],
                    decision.reasoning,
                )
            pending, missing_tools = self._unhandled_requests(state, decision)
            if pending:
                if (
                    state["invocations"] < _MAX_TOOL_CALLS
                    and state.get("coverage_retries", 0) < _MAX_COVERAGE_RETRIES
                ):
                    LOGGER.warning(
                        "Final answer rejected, requests not handled: session=%s pending=%s",
                        state["session_id"],
                        pending,
                    )
                    return {
                        "coverage_retry": True,
                        "coverage_retries": state.get("coverage_retries", 0) + 1,
                        "rejected_final": decision.final,
                        "forced_tools": missing_tools,
                        "pending_note": (
                            "Your previous answer was rejected because these requests were "
                            "not handled with a tool yet: " + "; ".join(pending) + ". Call the "
                            "needed tool now and answer only after every request has its "
                            "observation."
                        ),
                    }
                if any(
                    item.startswith(_WRITE_CLAIM_ISSUE) or "placeholder" in item
                    for item in pending
                ):
                    # Never let the guest believe an extra was added when nothing was written.
                    LOGGER.error(
                        "Final answer claims an unperformed extra: session=%s",
                        state["session_id"],
                    )
                    return {"response": self._answer_from_observations(state)}
            LOGGER.info(
                "Agent produced final response: session=%s planned_types=%s",
                state["session_id"],
                [item["type"] for item in state["plan"]],
            )
            return {"response": self._accepted_answer(state, decision.final)}
        if not decision.tool or decision.tool not in self._tools:
            LOGGER.warning("LLM selected an unknown tool: session=%s", state["session_id"])
            return {
                "last_error": "The model selected an unavailable tool.",
                "observations": state["observations"] + ["The selected tool is unavailable."],
                "response": self._safe_fallback(state),
            }
        if decision.tool not in available_tools:
            LOGGER.warning(
                "LLM requested an exhausted tool; answering from observations: session=%s",
                state["session_id"],
            )
            return {"response": self._answer_from_observations(state)}
        if decision.tool != _REPEATABLE_TOOL and decision.tool in state["executed_tools"]:
            LOGGER.warning(
                "LLM repeated an executed tool; answering from observations: session=%s",
                state["session_id"],
            )
            return {"response": self._answer_from_observations(state)}
        return {
            "decision": decision.model_dump(),
            "retry_used": bool(state.get("last_error")),
            "coverage_retry": False,
            "coverage_step": coverage_forced,
            "pending_note": "",
            "forced_tools": [],
        }

    def _accepted_answer(self, state: AgentState, final: str) -> str:
        """Last cleanups of a final answer before it reaches the guest."""
        answer = _without_rate_talk(final, state["observations"])
        if state["use_rag"]:
            answer = _without_ungrounded_values(answer, _grounding_text(state))
        return answer

    def _unhandled_requests(
        self, state: AgentState, decision: AgentDecision
    ) -> tuple[list[str], list[str]]:
        """Problems that block a final answer, and the tools whose observations are missing."""
        executed = set(state["executed_tools"])
        pending: list[str] = []
        missing_tools: list[str] = []
        for item in state["plan"]:
            request, kind = item["request"], item["type"]
            required = [
                tool
                for tool in _REQUEST_TYPE_TOOLS.get(kind, ())
                if tool in self._tools
                # Fine-tuned mode answers general hotel facts from its own training (FR-06).
                and not (tool == _REPEATABLE_TOOL and kind == "hotel_information"
                         and not state["use_rag"])
            ]
            missing = [tool for tool in required if tool not in executed]
            if (
                kind == "rate_policy"
                and _REPEATABLE_TOOL in required
                and _REPEATABLE_TOOL not in missing
                and not _searched_after_rate(state["executed_tools"])
            ):
                # A search made for another request before the rate tool is not the policy.
                missing.append(_REPEATABLE_TOOL)
            if missing:
                pending.append(f"'{request}' ({kind}) needs {' and '.join(missing)}")
                missing_tools.extend(tool for tool in missing if tool not in missing_tools)
        if (
            _EXTRA_TOOL in self._tools
            and _EXTRA_TOOL not in executed
            and decision.final is not None
            and _WRITE_CLAIM_RE.search(decision.final)
        ):
            pending.append(
                f"{_WRITE_CLAIM_ISSUE}: the answer says an extra was added or noted, but "
                f"{_EXTRA_TOOL} was not called; call it to add the extra"
            )
            if _EXTRA_TOOL not in missing_tools:
                missing_tools.append(_EXTRA_TOOL)
        final = decision.final or ""
        # In fine-tuned mode the document is offered only after the rate tool (FR-06).
        document_offered = _REPEATABLE_TOOL in self._tools and (
            state["use_rag"] or _RATE_TOOL in executed
        )
        chunks_seen = len(
            {chunk for chunk_ids in state["retrieval_seen"].values() for chunk in chunk_ids}
        )
        if (
            document_offered
            and chunks_seen < _MAX_RETRIEVED_CHUNKS
            and _UNAVAILABLE_RE.search(final)
        ):
            # The retrieved section was about something else: search the specific topic.
            pending.append(
                "the answer says some information is not available, but the hotel document "
                "was not searched for that specific topic; call search_hotel_document with a "
                "short query about exactly that topic"
            )
            if _REPEATABLE_TOOL not in missing_tools:
                missing_tools.append(_REPEATABLE_TOOL)
        leaked = _quoted_rate_names(state["observations"], final)
        if leaked or _RATE_NAME_TALK_RE.search(final):
            pending.append(
                "the answer quotes the rate name or its tags; answer again stating only the "
                "resulting policy (breakfast included or not, flexible or non-refundable)"
            )
        # Fine-tuned mode may state hotel facts from its training (FR-06), so only RAG mode
        # requires every time and amount to come from an observation.
        ungrounded = (
            _ungrounded_values(final, _grounding_text(state)) if state["use_rag"] else []
        )
        if ungrounded:
            pending.append(
                "the answer states " + ", ".join(ungrounded) + " but no observation contains "
                "it; take the value from the hotel document (search it for that topic) or do "
                "not state it"
            )
            chunks_left = chunks_seen < _MAX_RETRIEVED_CHUNKS
            if document_offered and chunks_left and _REPEATABLE_TOOL not in missing_tools:
                missing_tools.append(_REPEATABLE_TOOL)
        if _STALL_RE.search(final):
            pending.append(
                "the answer promises to check or retrieve something instead of answering; "
                "call the tool that answers it now"
            )
            if not missing_tools:
                missing_tools.append(_ANY_TOOL)
        if _PLACEHOLDER_RE.search(final):
            pending.append("the answer contains a template placeholder; write the real answer")
        return pending, missing_tools

    def _after_agent(self, state: AgentState) -> str:
        if state.get("response"):
            return "end"
        if state.get("coverage_retry"):
            return "agent"
        decision = state.get("decision")
        if decision is None:
            return "fallback"
        if state["invocations"] >= _MAX_TOOL_CALLS:
            return "fallback"
        return "tool"

    def _tool_node(self, state: AgentState) -> dict[str, Any]:
        decision = state["decision"]
        assert decision is not None
        updates = self._execute_tool(
            state, str(decision["tool"]), dict(decision.get("arguments") or {})
        )
        rejected = state.get("rejected_final")
        if updates.get("last_error") and state.get("coverage_step") and rejected:
            # FR-03: the coverage check forced this tool, but it cannot run (for example a
            # reservation lookup for a guest with no booking, or a wrong plan type). The
            # answer the model had written is better than a fallback, unless it claims an
            # extra that was never added.
            claims_extra = (
                _EXTRA_TOOL in self._tools
                and _EXTRA_TOOL not in state["executed_tools"]
                and _WRITE_CLAIM_RE.search(rejected)
            )
            if not claims_extra:
                LOGGER.warning(
                    "Forced tool failed; returning the rejected answer: session=%s tool=%s",
                    state["session_id"],
                    decision["tool"],
                )
                updates["response"] = self._accepted_answer(state, rejected)
        return updates

    def _execute_tool(
        self, state: AgentState, tool_name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        """Run one tool and return the state updates (observation, budget, retrieval)."""
        tool = self._tools[tool_name]
        if tool_name == "search_hotel_document":
            query = str(arguments.get("query") or state["user_input"])
            arguments["query"] = query
            arguments["seen_chunk_ids"] = state["retrieval_seen"].get(
                query.strip().casefold(), []
            )
        updated_state = {
            "invocations": state["invocations"] + 1,
            "last_tool": tool_name,
            "last_arguments": arguments,
        }
        LOGGER.info(
            "Tool started: session=%s step=%d/%d tool=%s retry=%s",
            state["session_id"],
            updated_state["invocations"],
            _MAX_TOOL_CALLS,
            tool_name,
            bool(state.get("last_error")),
        )
        started = time.monotonic()
        try:
            if (
                tool_name == _REPEATABLE_TOOL
                and len(arguments.get("seen_chunk_ids") or []) >= _MAX_CHUNKS_PER_QUERY
            ):
                # FR-05: at most two sections per query; other queries may still search.
                result = {
                    "found": False,
                    "message": "Two sections were already read for this query; search a "
                    "different topic or answer from the observations.",
                }
            else:
                result = tool.invoke(arguments)
        except (ToolExecutionError, ToolException, ValidationError, ValueError, TypeError) as exc:
            retry_used = bool(state.get("retry_used"))
            LOGGER.warning(
                "Tool failed: session=%s step=%d/%d tool=%s error_type=%s elapsed=%.2fs",
                state["session_id"],
                updated_state["invocations"],
                _MAX_TOOL_CALLS,
                tool_name,
                type(exc).__name__,
                time.monotonic() - started,
            )
            error_message = f"{tool_name} failed: {exc}"
            return {
                **updated_state,
                "last_error": error_message,
                "retry_used": retry_used,
                "observations": state["observations"] + [error_message],
            }
        LOGGER.info(
            "Tool finished: session=%s step=%d/%d tool=%s elapsed=%.2fs",
            state["session_id"],
            updated_state["invocations"],
            _MAX_TOOL_CALLS,
            tool_name,
            time.monotonic() - started,
        )
        observation = json.dumps(result, ensure_ascii=False, default=str)
        confirmations = list(state.get("confirmations", []))
        if tool_name == _EXTRA_TOOL and isinstance(result, dict) and result.get("added") is True:
            # The turn continues so other requests in the message are answered too; the
            # confirmation is guaranteed in the final response (see invoke).
            item = result.get("item")
            quantity = result.get("quantity")
            if (
                isinstance(item, str)
                and item.strip()
                and isinstance(quantity, (int, float))
                and not isinstance(quantity, bool)
            ):
                confirmations.append(
                    f"I've added {item.strip()} to your reservation (quantity: {quantity:g})."
                )
            else:
                LOGGER.error(
                    "Successful extra result lacked confirmation fields: session=%s",
                    state["session_id"],
                )
                confirmations.append("The extra was successfully added to your reservation.")
        retrieval_seen = dict(state["retrieval_seen"])
        if tool_name == "search_hotel_document" and isinstance(result, dict):
            query = str(arguments.get("query") or state["user_input"]).strip().casefold()
            chunk_ids = result.get("chunk_ids", [])
            if isinstance(chunk_ids, list) and chunk_ids:
                retrieval_seen[query] = retrieval_seen.get(query, []) + [
                    str(chunk_id) for chunk_id in chunk_ids
                ]
        updates: dict[str, Any] = {
            **updated_state,
            "last_error": "",
            "retry_used": False,
            "observations": state["observations"] + [observation],
            "retrieval_seen": retrieval_seen,
            "executed_tools": state["executed_tools"] + [tool_name],
            "confirmations": confirmations,
        }
        return updates

    def _after_tool(self, state: AgentState) -> str:
        if state.get("response"):
            return "end"
        if state.get("last_error"):
            if not state.get("retry_used") and state["invocations"] < _MAX_TOOL_CALLS:
                return "agent"
            return "fallback"
        return "agent"

    def _fallback_node(self, state: AgentState) -> dict[str, str]:
        LOGGER.warning(
            "Agent fallback started: session=%s tool_calls=%d",
            state["session_id"],
            state["invocations"],
        )
        if state.get("last_error"):
            return {"response": self._safe_fallback(state)}
        facts: list[str] = []
        for observation in state["observations"]:
            try:
                json.loads(observation)
            except json.JSONDecodeError:
                continue
            facts.append(observation)
        if not facts:
            return {"response": self._safe_fallback(state)}
        prompt = (
            "Using only the verified facts in the JSON observations below, write a concise "
            "response in English. Do not infer missing facts or "
            "mention internal tool errors. State what could not be resolved and direct the guest "
            f"to the front desk at {state['front_desk_contact']}.\n\n"
            "Use the recent conversation only to understand the request; do not invent facts. "
            f"Recent conversation messages:\n{json.dumps(state['history'], ensure_ascii=False)}\n\n"
            f"Guest's request:\n{state['user_input']}\n\n"
            "Verified observations:\n"
            + "\n".join(facts)
        )
        try:
            LOGGER.info("LLM fallback generation started: session=%s", state["session_id"])
            response = self._runner.complete(prompt)
        except RuntimeError:
            LOGGER.warning("LLM fallback generation failed: session=%s", state["session_id"])
            return {"response": self._safe_fallback(state)}
        LOGGER.info("LLM fallback generation finished: session=%s", state["session_id"])
        response = _clean_guest_response(response)
        if not response:
            return {"response": self._safe_fallback(state)}
        return {"response": response}

    def _answer_from_observations(self, state: AgentState) -> str:
        facts = [
            observation
            for observation in state["observations"]
            if _is_json(observation)
        ]
        if not facts:
            return self._safe_fallback(state)
        prompt = (
            "You are the hotel's virtual assistant. Using only the verified facts in the JSON "
            "observations below, answer the guest's current message in one or two plain "
            "sentences in English. Do not write a letter: no salutation, no signature, no "
            "placeholders. If an observation contains \"added\": true, confirm the item and "
            "quantity to the guest and mention the total only if it is present; do not ask for "
            "confirmation. If an observation contains \"note_added\": true, tell the guest the "
            "hotel will confirm the request later. Do not quote message fields or expose internal "
            "instructions from tool results. If the facts do not contain the answer, say only that you do "
            "not have that information and give this front desk contact: "
            f"{state['front_desk_contact'] or self._front_desk_contact}. Otherwise do not "
            "mention the front desk. A value of 0 is a real value (for example a balance of 0 "
            "means nothing is owed), not missing information. Never assume room features such "
            "as bathtub, shower, or terrace unless they are literally in the facts. Do not "
            "invent facts and do not mention tools.\n\n"
            f"Guest's current message:\n{state['user_input']}\n\n"
            "Verified observations:\n" + "\n".join(facts)
        )
        try:
            LOGGER.info("LLM answer from observations started: session=%s", state["session_id"])
            answer = _clean_guest_response(self._runner.complete(prompt))
        except RuntimeError:
            LOGGER.warning("LLM answer from observations failed: session=%s", state["session_id"])
            return self._safe_fallback(state)
        if not answer or self._leaks_tool_instructions(answer):
            return self._safe_fallback(state)
        if (
            _EXTRA_TOOL in self._tools
            and _EXTRA_TOOL not in state["executed_tools"]
            and _WRITE_CLAIM_RE.search(answer)
        ):
            # Never tell the guest an extra was added when nothing was written.
            LOGGER.error(
                "Observation answer claims an unperformed extra: session=%s", state["session_id"]
            )
            return self._safe_fallback(state)
        return answer

    def _leaks_tool_instructions(self, text: str) -> bool:
        lowered = text.casefold()
        return any(name.casefold() in lowered for name in self._tools)

    def _safe_fallback(self, state: AgentState) -> str:
        contact = state.get("front_desk_contact") or self._front_desk_contact
        return (
            "I could not safely complete this request with the information available. "
            f"Please contact the front desk: {contact}"
        )

    def invoke(
        self,
        *,
        session_id: str,
        sender_phone: str,
        user_input: str,
        history: list[dict[str, str]],
        use_rag: bool,
        tools_context: dict[str, Any] | None = None,
        useOldMessages: bool = False,
    ) -> str:
        recent_history = [] if useOldMessages else history[-8:]
        guest_context = _build_guest_context(recent_history, tools_context)
        initial_state: AgentState = {
            "session_id": session_id,
            "sender_phone": sender_phone,
            "user_input": user_input,
            "history": recent_history,
            "guest_context": guest_context,
            "use_rag": use_rag,
            "front_desk_contact": self._front_desk_contact,
            "observations": [],
            "invocations": 0,
            "executed_tools": [],
            "retrieval_seen": {},
            "plan": [],
            "knowledge": [],
            "retry_used": False,
        }
        result = self._graph.invoke(initial_state)
        response = result.get("response")
        if not isinstance(response, str) or not response.strip():
            response = self._safe_fallback(initial_state)
        response = _with_knowledge(response.strip(), result.get("knowledge", []))
        response = _with_confirmations(response, result.get("confirmations", []))
        response = _with_options_text(response, result.get("observations", []))
        return _with_extra_bed_note(response, result.get("observations", []))


def _searched_after_rate(executed_tools: list[str]) -> bool:
    """Whether the document was searched after the rate tool (the policy lookup, FR-08)."""
    if _RATE_TOOL not in executed_tools:
        return False
    after_rate = executed_tools[executed_tools.index(_RATE_TOOL) + 1 :]
    return _REPEATABLE_TOOL in after_rate


def _plan_text(state: AgentState) -> str:
    """The planned requests for the agent prompt, marking those already answered."""
    if not state["plan"]:
        return "None"
    answered = {entry["request"] for entry in state["knowledge"]}
    return "\n".join(
        f"- [{item['type']}] {item['request']}"
        + (" (answered separately)" if item["request"] in answered else "")
        for item in state["plan"]
    )


def _with_knowledge(response: str, knowledge: list[dict[str, str]]) -> str:
    """FR-06: append each fine-tuned knowledge answer the response does not contain yet."""
    missing = [
        entry["answer"]
        for entry in knowledge
        if entry["answer"].casefold() not in response.casefold()
    ]
    return " ".join([response, *missing]) if missing else response


def _quoted_rate_names(observations: list[str], answer: str) -> list[str]:
    """Rate names from tool observations that the guest-facing answer repeats verbatim."""
    lowered = answer.casefold()
    names: set[str] = set()
    for observation in observations:
        try:
            value = json.loads(observation)
        except json.JSONDecodeError:
            continue
        if not isinstance(value, dict):
            continue
        for key in ("rate_name", "rate_names"):
            entry = value.get(key)
            for name in entry if isinstance(entry, list) else [entry]:
                if isinstance(name, str) and name.strip():
                    names.add(name.strip())
    # "default" is also an ordinary English word; only multi-word names are distinctive.
    return [
        name for name in names
        if (" " in name or "-" in name) and name.casefold() in lowered
    ]


# Clock times only ("07:30", "9:00"); "[:.]" would also match prices such as "116.80".
_TIME_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
# Amounts written with a currency next to them: "€15", "15€", "15 EUR", "15 euros".
_AMOUNT_RE = re.compile(
    r"(?:€|\bEUR)\s?(\d+(?:[.,]\d+)?)|(\d+(?:[.,]\d+)?)\s?(?:€|EUR\b|euros?\b)",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")


def _grounding_text(state: AgentState) -> str:
    """Everything a guest-facing value may come from: tool results and the conversation."""
    history = " ".join(str(message.get("content", "")) for message in state["history"])
    return " ".join([*state["observations"], state["user_input"], history])


def _as_number(text: str) -> float:
    return round(float(text.replace(",", ".")), 2)


def _ungrounded_values(answer: str, source: str) -> list[str]:
    """Clock times and currency amounts in the answer that no observation contains.

    Invented opening hours or prices look true to a guest; every such value must come from a
    tool result (or the guest's own message).
    """
    source_times = {(int(hour), minute) for hour, minute in _TIME_RE.findall(source)}
    source_numbers = {_as_number(number) for number in _NUMBER_RE.findall(source)}
    missing: list[str] = []
    for match in _TIME_RE.finditer(answer):
        if (int(match.group(1)), match.group(2)) not in source_times:
            missing.append(match.group(0))
    for match in _AMOUNT_RE.finditer(answer):
        number = match.group(1) or match.group(2)
        if _as_number(number) not in source_numbers:
            missing.append(match.group(0).strip())
    return missing


def _without_ungrounded_values(answer: str, source: str) -> str:
    """Last resort: drop sentences or lines that state values no observation contains."""
    if not _ungrounded_values(answer, source):
        return answer
    lines = []
    for line in answer.split("\n"):
        sentences = re.split(r"(?<=[.!?])\s+", line)
        kept = [sentence for sentence in sentences if not _ungrounded_values(sentence, source)]
        if kept or not line.strip():
            lines.append(" ".join(kept))
    cleaned = "\n".join(lines).strip()
    return cleaned or answer


def _without_rate_talk(answer: str, observations: list[str]) -> str:
    """Drop sentences that quote the rate name or explain the policy through it.

    Last resort after the rejections: the guest must only get the resulting policy.
    """
    if not _quoted_rate_names(observations, answer) and not _RATE_NAME_TALK_RE.search(answer):
        return answer
    sentences = re.split(r"(?<=[.!?])\s+", answer)
    kept = [
        sentence
        for sentence in sentences
        if not _quoted_rate_names(observations, sentence)
        and not _RATE_NAME_TALK_RE.search(sentence)
    ]
    return " ".join(kept) if kept else answer


def _with_options_text(response: str, observations: list[str]) -> str:
    """Insert the availability options when the answer omits their prices.

    The guest asked for availability; an answer without the priced options (for example only
    the booking link) must not reach them.
    """
    options_text = ""
    for observation in reversed(observations):
        try:
            value = json.loads(observation)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and isinstance(value.get("options_text"), str):
            options_text = value["options_text"]
            break
    if not options_text:
        return response
    prices = re.findall(r"€\d+\.\d{2}|\d+\.\d{2} [A-Z]{3}", options_text)
    if any(price in response for price in prices):
        return response
    paragraphs = response.split("\n\n", 1)
    if len(paragraphs) == 1:
        return f"{response}\n\n{options_text}"
    return f"{paragraphs[0]}\n\n{options_text}\n\n{paragraphs[1]}"


def _with_extra_bed_note(response: str, observations: list[str]) -> str:
    """Say that extra-bed prices include the supplement when the answer shows such options."""
    shows_extra_beds = any('"extra_beds"' in observation for observation in observations)
    if not shows_extra_beds or "supplement" in response.casefold():
        return response
    if "extra bed" not in response.casefold():
        return response
    note = "The prices of the options with an extra bed already include the extra-bed supplement."
    # After the first paragraph, not at the end: long answers are cut to the WhatsApp limit.
    paragraphs = response.split("\n\n", 1)
    if len(paragraphs) == 1:
        return f"{response}\n\n{note}"
    return f"{paragraphs[0]}\n\n{note}\n\n{paragraphs[1]}"


def _with_confirmations(response: str, confirmations: list[str]) -> str:
    """Prepend each extra-added confirmation the response does not already state.

    An extra written to the reservation must always be confirmed to the guest, even when
    the rest of the turn ended in a fallback.
    """
    missing = []
    lowered = response.casefold()
    for confirmation in confirmations:
        item = confirmation.removeprefix("I've added ").split(" to your reservation")[0]
        if item.casefold() not in lowered or "add" not in lowered:
            missing.append(confirmation)
    return " ".join([*missing, response]) if missing else response


def _is_json(value: str) -> bool:
    try:
        json.loads(value)
    except json.JSONDecodeError:
        return False
    return True


def _clean_guest_response(response: str) -> str | None:
    """Remove model reasoning and return only text safe to show to a guest."""
    cleaned = _THINKING_BLOCK_RE.sub("", response).strip()
    labelled_answer = _FINAL_ANSWER_RE.search(cleaned)
    if labelled_answer:
        cleaned = cleaned[labelled_answer.end() :].strip()
    else:
        cleaned = _ANSWER_LABEL_RE.sub("", cleaned).strip()
        if re.match(r"(?is)^(?:thinking\s+process|analysis|reasoning)\s*:", cleaned):
            return None
    return cleaned or None


def extract_guest_identifiers(messages: list[dict[str, str]]) -> dict[str, str]:
    extracted: dict[str, str] = {}
    for message in messages:
        if message.get("role") != "user":
            continue
        content = message.get("content", "")
        if not content:
            continue
        for match in _RESERVATION_ID_RE.finditer(content):
            candidate = match.group(1).strip()
            if candidate.casefold() not in _RESERVATION_ID_STOPWORDS:
                extracted["reservation_id"] = candidate
                break
        name_match = _GUEST_NAME_RE.search(content)
        if name_match:
            candidate_name = " ".join(name_match.group(1).split())
            if candidate_name:
                extracted["guest_name"] = candidate_name
    return extracted


def _build_guest_context(
    history: list[dict[str, str]],
    tools_context: dict[str, Any] | None,
) -> str:
    context: dict[str, Any] = dict(tools_context or {})
    extracted = extract_guest_identifiers(history)
    if "reservation_id" not in context and "reservation_id" in extracted:
        context["reservation_id"] = extracted["reservation_id"]
    if "last_name" not in context and "guest_name" not in context and "guest_name" in extracted:
        context["guest_name"] = extracted["guest_name"]
    if not context:
        return "None"
    return json.dumps(context, ensure_ascii=False, default=str)

