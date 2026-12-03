"""Run local LLM evaluations without using the production database or messaging channel."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, StringConstraints

from hotel_assistant.config import Settings
from hotel_assistant.core.graph import AgentGraph, AgentState
from hotel_assistant.core.mode import RuntimeComponents
from hotel_assistant.core.tool_registry import ToolExecutionError
from hotel_assistant.core.tools import build_tools
from hotel_assistant.models.runtime import ModelRunner
from hotel_assistant.persistence.database import Database
from hotel_assistant.rag.retriever import RagRetriever
from hotel_assistant.reservations.cloudbeds import CloudbedsClient
from hotel_assistant.reservations.identity import normalize_phone

FIXTURES = Path(__file__).parent / "fixtures"


class HotelCase(BaseModel):
    id: str
    question: str
    expected_answer: str
    source_excerpt: str


class ReservationTurn(BaseModel):
    question: str = Field(min_length=1)
    expected_answer: str = Field(min_length=1)


class ReservationCase(BaseModel):
    id: str
    sender_phone: str = Field(min_length=1)
    turns: list[ReservationTurn] = Field(min_length=1)


class ReservationVariables(BaseModel):
    nombreCliente: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    idReserva: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ReadOnlyCloudbeds(CloudbedsClient):
    def __init__(self, settings: Settings, *, live: bool) -> None:
        super().__init__(
            settings.cloudbeds_base_url,
            settings.cloudbeds_api_key if live else None,
            settings.cloudbeds_property_id,
            settings.request_timeout_seconds,
        )
        self.calls: list[str] = []
        self.live = live

    def _request(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, str] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.live:
            raise ToolExecutionError("Cloudbeds is disabled for hotel evaluations.")
        if method != "GET" or path not in (
            "/api/v1.3/getReservations",
            "/api/v1.3/getReservation",
            "/api/v1.3/getAvailableRoomTypes",
        ):
            raise ToolExecutionError("Only read-only Cloudbeds reservation requests are allowed.")
        self.calls.append(path)
        return super()._request(method, path, query=query, payload=payload)


class EvaluationGraph(AgentGraph):
    def __init__(
        self,
        runner: ModelRunner,
        tools: dict[str, StructuredTool],
        *,
        front_desk_contact: str,
        booking_engine_url: str | None = None,
    ) -> None:
        self.tool_calls: list[str] = []
        super().__init__(
            runner,
            tools,
            front_desk_contact=front_desk_contact,
            booking_engine_url=booking_engine_url,
        )

    def _execute_tool(
        self, state: AgentState, tool_name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        # Records the agent's tool calls and the searches made by the resolve step.
        self.tool_calls.append(tool_name)
        return super()._execute_tool(state, tool_name, arguments)


def local_settings(settings: Settings) -> Settings:
    # Fine-tuned mode evaluates FINETUNED_MODEL_PATH, never the downloaded base model.
    if (
        not settings.downloads_base_model
        or not settings.llm_hf_repo_id
        or not settings.llm_hf_filename
    ):
        return settings
    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(
        settings.llm_hf_repo_id,
        settings.llm_hf_filename,
        cache_dir=settings.llm_hf_cache_dir,
    )
    if not isinstance(cached, str) or not Path(cached).is_file():
        raise FileNotFoundError("The configured model is not cached locally; download it first.")
    return settings.model_copy(
        update={
            "base_model_path": Path(cached),
            "llm_hf_repo_id": None,
            "llm_hf_filename": None,
        }
    )


def load_cases(
    path: Path, suite: Literal["hotel", "cloudbeds"], selected: list[str]
) -> list[HotelCase | ReservationCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    variables: ReservationVariables | None = None
    if suite == "cloudbeds" and isinstance(raw, dict):
        variables = ReservationVariables.model_validate(raw.get("variables"))
        raw = raw.get("cases")
    if not isinstance(raw, list) or not raw:
        raise ValueError("The evaluation file must contain a non-empty case list.")
    if not all(isinstance(item, dict) and isinstance(item.get("id"), str) for item in raw):
        raise ValueError("Each evaluation case must have a string ID.")
    ids = [item["id"] for item in raw]
    if len(set(ids)) != len(ids):
        raise ValueError("Evaluation case IDs must be unique.")
    missing = set(selected) - set(ids)
    if missing:
        raise ValueError(f"Unknown case IDs: {', '.join(sorted(missing))}")
    if selected:
        raw = [item for item in raw if item["id"] in selected]
    cases = [
        HotelCase.model_validate(item) if suite == "hotel" else ReservationCase.model_validate(item)
        for item in raw
    ]
    if variables is not None:
        substitutions = {"nombreCliente": variables.nombreCliente, "idReserva": variables.idReserva}
        for case in cases:
            assert isinstance(case, ReservationCase)
            for turn in case.turns:
                turn.question = re.sub(
                    r"\{(nombreCliente|idReserva)\}",
                    lambda match: substitutions[match.group(1)],
                    turn.question,
                )
    return cases


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("hotel", "cloudbeds"), default="hotel")
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--live-cloudbeds", action="store_true")
    args = parser.parse_args()

    if args.suite == "cloudbeds" and (not args.live_cloudbeds or args.cases is None):
        parser.error("Cloudbeds requires --live-cloudbeds and a completed --cases file.")
    if args.suite == "hotel" and args.live_cloudbeds:
        parser.error("--live-cloudbeds is only available for the cloudbeds suite.")
    case_path = args.cases or FIXTURES / "hotel_llm_cases.json"
    cases = load_cases(case_path, args.suite, args.case)
    settings = local_settings(Settings())
    if settings.use_rag and (
        settings.embedding_model_path is None or not settings.embedding_model_path.is_file()
    ):
        raise ValueError("A local embedding model is required for RAG evaluation.")
    if args.suite == "hotel":
        source = settings.official_source_path.read_text(encoding="utf-8")
        for case in cases:
            assert isinstance(case, HotelCase)
            if case.source_excerpt not in source:
                raise ValueError(f"Source excerpt for {case.id} is missing; update the case.")
    elif not settings.cloudbeds_api_key:
        raise ValueError("CLOUDBEDS_API_KEY is required for live Cloudbeds evaluations.")

    with tempfile.TemporaryDirectory(prefix="hotel-llm-eval-") as directory:
        template_path = Path(directory) / "template.sqlite3"
        database = Database(template_path)
        cloudbeds = ReadOnlyCloudbeds(settings, live=args.suite == "cloudbeds")
        components = RuntimeComponents(settings, database, cloudbeds)
        if components.indexer is not None:
            components.indexer.reindex_if_changed()
        for case_number, case in enumerate(cases):
            case_path = Path(directory) / f"case-{case_number}.sqlite3"
            shutil.copyfile(template_path, case_path)
            case_database = Database(case_path)
            retriever = (
                RagRetriever(case_database, components.embedder)
                if components.embedder is not None else None
            )
            phone = (
                normalize_phone(case.sender_phone)
                if isinstance(case, ReservationCase) else "+34000000000"
            )
            session = case_database.get_or_create_session(phone)
            session_id = str(session["session_id"])
            history: list[dict[str, str]] = []
            turns: list[HotelCase | ReservationTurn]
            if isinstance(case, ReservationCase):
                turns = list(case.turns)
            else:
                turns = [case]
            for index, turn in enumerate(turns, start=1):
                tools = build_tools(
                    database=case_database,
                    session_id=session_id,
                    sender_phone=phone,
                    current_message=turn.question,
                    cloudbeds=cloudbeds,
                    retriever=retriever,
                )
                if args.suite == "cloudbeds":
                    tools = {
                        name: tool for name, tool in tools.items()
                        if name in {"verify_guest_identity", "get_reservation_details", "search_hotel_document"}
                    }
                agent = EvaluationGraph(
                    components.runner,
                    tools,
                    front_desk_contact=settings.front_desk_contact or "the hotel front desk",
                    booking_engine_url=settings.booking_engine_url,
                )
                before = len(cloudbeds.calls)
                response = agent.invoke(
                    session_id=session_id,
                    sender_phone=phone,
                    user_input=turn.question,
                    history=history,
                    use_rag=settings.use_rag,
                )
                result: dict[str, object] = {
                    "case": case.id,
                    "turn": index,
                    "question": turn.question,
                    "expected_answer": turn.expected_answer,
                    "actual_answer": response,
                    "tool_calls": agent.tool_calls,
                    "cloudbeds_calls": cloudbeds.calls[before:],
                    "verdict": "pending_manual_review",
                }
                if isinstance(case, HotelCase):
                    result["source_excerpt"] = case.source_excerpt
                print(json.dumps(result, ensure_ascii=False), flush=True)
                history.extend(
                    [{"role": "user", "content": turn.question}, {"role": "assistant", "content": response}]
                )


if __name__ == "__main__":
    run()
