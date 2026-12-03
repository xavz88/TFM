from __future__ import annotations

import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path

from hotel_assistant.persistence.database import Database
from hotel_assistant.rag.indexer import RagIndexer
from hotel_assistant.rag.retriever import RagRetriever


class FakeEmbedder:
    def embed(self, text: str) -> Sequence[float]:
        value = text.lower()
        return [1.0, 0.0] if "breakfast" in value else [0.0, 1.0]


class RagTests(unittest.TestCase):
    def test_indexing_and_progressive_unseen_retrieval(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "hotel.md"
            source.write_text(
                "# Breakfast\nBreakfast is served from seven.\n\n"
                "# Parking\nParking is available onsite.",
                encoding="utf-8",
            )
            database = Database(root / "test.sqlite3")
            indexer = RagIndexer(source, database, FakeEmbedder(), max_chunk_chars=100)
            self.assertTrue(indexer.reindex_if_changed())
            self.assertFalse(indexer.reindex_if_changed())

            retriever = RagRetriever(database, FakeEmbedder())
            first = retriever.retrieve_next("breakfast hours", [])
            second = retriever.retrieve_next("breakfast hours", first["chunk_ids"])
            third = retriever.retrieve_next(
                "breakfast hours", first["chunk_ids"] + second["chunk_ids"]
            )
            self.assertEqual(first["heading"], "Breakfast")
            self.assertEqual(second["heading"], "Parking")
            self.assertFalse(third["found"])
            self.assertFalse(indexer.reindex_if_changed())
            source.write_text("# Breakfast\nBreakfast starts at eight.", encoding="utf-8")
            self.assertTrue(indexer.reindex_if_changed())


if __name__ == "__main__":
    unittest.main()

