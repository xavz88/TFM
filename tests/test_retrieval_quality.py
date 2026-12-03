"""Retrieval quality on the real official document and local embedding model.

Each typical guest query must find its document section within the two chunks a query may
read (FR-05). Skipped when the local embedding model is not available.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from hotel_assistant.config import Settings
from hotel_assistant.persistence.database import Database
from hotel_assistant.rag.indexer import RagIndexer
from hotel_assistant.rag.retriever import RagRetriever, keywords

# Query -> number of the top-level section of data/official_hotel_info.md that answers it.
EXPECTED_SECTIONS = {
    "pool": "1.",
    "Is there a pool?": "1.",
    "breakfast hours": "4.",
    "what time is breakfast": "4.",
    "pets": "6.",
    "dog fee": "6.",
    "parking": "4.",
    "directions by car": "1.",
    "airport shuttle": "4.",
    "check-in time": "4.",
    "cancellation policy": "3.",
    "breakfast included rate room only": "3.",
    "room categories and features": "2.",
    "Standard vs Superior room differences": "2.",
    "extra bed third person": "4.",
    "how to book": "5.",
    "honesty bar": "4.",
    "online check-in": "7.",
    "late check-out": "4.",
    "bathtub": "2.",
}


def _section(heading: object) -> str:
    parts = str(heading).split(" > ")
    return parts[1] if len(parts) > 1 else parts[0]


class KeywordTests(unittest.TestCase):
    def test_keywords_drop_stopwords_and_plural_s(self) -> None:
        self.assertEqual(keywords("Is there a pool?"), {"pool"})
        self.assertEqual(keywords("Are pets allowed?"), {"pet", "allowed"})


class RetrievalQualityTests(unittest.TestCase):
    def test_typical_queries_find_their_section_within_two_chunks(self) -> None:
        settings = Settings()
        model = settings.embedding_model_path
        if model is None or not model.is_file():
            self.skipTest("Local embedding model is not available.")
        from hotel_assistant.models.runtime import LlamaCppEmbedder

        with tempfile.TemporaryDirectory() as directory:
            database = Database(Path(directory) / "retrieval.sqlite3")
            embedder = LlamaCppEmbedder(model)
            RagIndexer(settings.official_source_path, database, embedder).reindex_if_changed()
            retriever = RagRetriever(database, embedder)
            misses = []
            for query, section in EXPECTED_SECTIONS.items():
                first = retriever.retrieve_next(query, [])
                second = retriever.retrieve_next(query, list(first.get("chunk_ids", [])))
                found = [_section(first.get("heading")), _section(second.get("heading"))]
                if not any(heading.startswith(section) for heading in found):
                    misses.append(f"{query!r} -> {found}, expected section {section}")
        self.assertEqual(misses, [])


if __name__ == "__main__":
    unittest.main()
