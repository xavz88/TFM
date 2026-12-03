"""Startup-only local model and tool-mode construction."""

from __future__ import annotations

from pathlib import Path

from hotel_assistant.config import Settings
from hotel_assistant.core.graph import AgentGraph
from hotel_assistant.core.tools import build_tools
from hotel_assistant.models.runtime import LlamaCppEmbedder, LlamaCppRunner
from hotel_assistant.persistence.database import Database
from hotel_assistant.rag.indexer import RagIndexer
from hotel_assistant.rag.retriever import RagRetriever
from hotel_assistant.reservations.availability import ExtraBedPricing
from hotel_assistant.reservations.cloudbeds import CloudbedsClient
from hotel_assistant.reservations.extras import ItemMatch


class RuntimeComponents:
    def __init__(
        self,
        settings: Settings,
        database: Database,
        cloudbeds: CloudbedsClient,
    ) -> None:
        self.settings = settings
        self.database = database
        self.cloudbeds = cloudbeds
        model_path = settings.base_model_path if settings.use_rag else settings.finetuned_model_path
        if (
            settings.downloads_base_model
            and settings.llm_hf_repo_id
            and settings.llm_hf_filename
        ):
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as exc:
                raise RuntimeError(
                    "Install the local-llm extra to download a public model."
                ) from exc
            model_path = Path(
                hf_hub_download(
                    repo_id=settings.llm_hf_repo_id,
                    filename=settings.llm_hf_filename,
                    cache_dir=settings.llm_hf_cache_dir,
                    token=False,
                )
            )
        if model_path is None:
            mode = "base" if settings.use_rag else "fine-tuned"
            raise ValueError(f"A {mode} local model path is required.")
        self.runner = LlamaCppRunner(model_path, settings)
        # Document search is a tool in both modes: RAG mode uses it for general hotel
        # questions; fine-tuned mode only to interpret the booked rate after
        # get_reservation_rate_details (FR-04, FR-06, FR-08).
        self.embedder = (
            LlamaCppEmbedder(settings.embedding_model_path)
            if settings.embedding_model_path is not None
            else None
        )
        self.indexer = (
            RagIndexer(settings.official_source_path, database, self.embedder)
            if self.embedder is not None
            else None
        )
        self.retriever = (
            RagRetriever(database, self.embedder) if self.embedder is not None else None
        )

    def create_agent(
        self, session_id: str, sender_phone: str, current_message: str
    ) -> AgentGraph:
        tools = build_tools(
            database=self.database,
            session_id=session_id,
            sender_phone=sender_phone,
            current_message=current_message,
            cloudbeds=self.cloudbeds,
            retriever=self.retriever,
            extra_bed_pricing=ExtraBedPricing(
                adult_per_night=self.settings.extra_bed_adult_price_per_night,
                child_per_night=self.settings.extra_bed_child_price_per_night,
            ),
            booking_engine_url=self.settings.booking_engine_url,
            use_rag=self.settings.use_rag,
            item_matcher=lambda prompt: self.runner.complete_with_schema(
                prompt, ItemMatch.model_json_schema()
            ),
        )
        return AgentGraph(
            self.runner,
            tools,
            front_desk_contact=self.settings.front_desk_contact or "the hotel front desk",
            booking_engine_url=self.settings.booking_engine_url,
        )

