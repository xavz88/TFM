"""Local hybrid retrieval (semantic similarity plus keyword overlap), one unseen chunk per call."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from hotel_assistant.models.runtime import EmbeddingRunner
from hotel_assistant.persistence.database import Database

# Weight of the keyword-overlap bonus added to the cosine similarity. A short query such as
# "pool" is diluted in the embedding of a long section that mentions it once; the literal
# match keeps that section on top. The cosine still decides between sections that match.
KEYWORD_WEIGHT = 0.2
_STOPWORDS = frozenset(
    "the and for are you your can could would will what when where which who how does do did "
    "have has there is any with this that from our hotel please tell about my me want like "
    "also get much many some".split()
)


def keywords(text: str) -> set[str]:
    """Content words, singularised, for literal matching between a query and a section."""
    return {
        word[:-1] if word.endswith("s") and len(word) > 3 else word
        for word in re.findall(r"[a-z]+", text.casefold())
        if len(word) >= 3 and word not in _STOPWORDS
    }


class RagRetriever:
    def __init__(self, database: Database, embedder: EmbeddingRunner) -> None:
        self.database = database
        self.embedder = embedder

    def retrieve_next(
        self, query: str, seen_chunk_ids: Sequence[str], *, max_chunks: int = 2
    ) -> dict[str, object]:
        if len(seen_chunk_ids) >= max_chunks:
            return {"found": False, "reason": "retrieval_limit_reached", "chunk_ids": []}
        query_vector = list(self.embedder.embed(query))
        query_words = keywords(query)
        seen = set(seen_chunk_ids)
        candidates = [
            chunk
            for chunk in self.database.get_rag_chunks()
            if chunk["chunk_id"] not in seen
        ]
        if not candidates:
            return {"found": False, "reason": "no_unseen_chunks", "chunk_ids": []}
        ranked = sorted(
            candidates,
            key=lambda chunk: self._score(query_vector, query_words, chunk),
            reverse=True,
        )
        selected = ranked[0]
        return {
            "found": True,
            "heading": selected["heading_path"],
            "content": selected["content"],
            "chunk_ids": [selected["chunk_id"]],
        }

    def _score(
        self, query_vector: Sequence[float], query_words: set[str], chunk: dict[str, object]
    ) -> float:
        similarity = self._cosine(query_vector, chunk["embedding"])  # type: ignore[arg-type]
        if not query_words:
            return similarity
        chunk_words = keywords(f"{chunk['heading_path']} {chunk['content']}")
        overlap = len(query_words & chunk_words) / len(query_words)
        return similarity + KEYWORD_WEIGHT * overlap

    @staticmethod
    def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
        if len(left) != len(right):
            return 0.0
        numerator = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return numerator / (left_norm * right_norm)
