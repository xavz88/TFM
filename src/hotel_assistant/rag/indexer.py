"""Section-aware local Markdown indexer."""

from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Sequence
from pathlib import Path

from hotel_assistant.models.runtime import EmbeddingRunner
from hotel_assistant.persistence.database import Database


class RagIndexer:
    def __init__(
        self,
        source_path: Path,
        database: Database,
        embedder: EmbeddingRunner,
        *,
        embedding_version: str = "local-v1",
        max_chunk_chars: int = 2400,
    ) -> None:
        self.source_path = source_path
        self.database = database
        self.embedder = embedder
        self.embedding_version = embedding_version
        self.max_chunk_chars = max_chunk_chars

    def reindex_if_changed(self) -> bool:
        if not self.source_path.is_file():
            return False
        text = self.source_path.read_text(encoding="utf-8")
        revision = hashlib.sha256(text.encode("utf-8")).hexdigest()
        current = self.database.get_rag_chunks()
        if current and current[0]["source_revision"] == revision:
            return False
        chunks = self._split_sections(text)
        indexed = [
            {
                "chunk_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{revision}:{index}:{chunk['content']}")),
                "heading_path": chunk["heading_path"],
                "content": chunk["content"],
                "embedding": list(self.embedder.embed(chunk["content"])),
            }
            for index, chunk in enumerate(chunks)
        ]
        self.database.replace_rag_chunks(revision, indexed, self.embedding_version)
        return True

    def reindex(self) -> int:
        if not self.source_path.is_file():
            raise FileNotFoundError(f"Official source document does not exist: {self.source_path}")
        text = self.source_path.read_text(encoding="utf-8")
        revision = hashlib.sha256(text.encode("utf-8")).hexdigest()
        chunks = self._split_sections(text)
        indexed = [
            {
                "chunk_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{revision}:{index}:{chunk['content']}")),
                "heading_path": chunk["heading_path"],
                "content": chunk["content"],
                "embedding": list(self.embedder.embed(chunk["content"])),
            }
            for index, chunk in enumerate(chunks)
        ]
        self.database.replace_rag_chunks(revision, indexed, self.embedding_version)
        return len(indexed)

    def _split_sections(self, text: str) -> list[dict[str, str]]:
        sections: list[dict[str, str]] = []
        heading_stack: list[tuple[int, str]] = []
        current_lines: list[str] = []

        def append_section() -> None:
            body = "\n".join(current_lines).strip()
            if not body:
                return
            heading = " > ".join(value for _, value in heading_stack) or "Document"
            for part in self._split_long_text(body):
                sections.append({"heading_path": heading, "content": part})

        for line in text.splitlines():
            match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
            if match:
                append_section()
                level = len(match.group(1))
                heading_stack = [(depth, title) for depth, title in heading_stack if depth < level]
                heading_stack.append((level, match.group(2).strip()))
                current_lines = []
            else:
                current_lines.append(line)
        append_section()
        if not sections and text.strip():
            return [
                {"heading_path": "Document", "content": part}
                for part in self._split_long_text(text.strip())
            ]
        return sections

    def _split_long_text(self, text: str) -> Sequence[str]:
        if len(text) <= self.max_chunk_chars:
            return [text]
        paragraphs = text.split("\n\n")
        chunks: list[str] = []
        current = ""
        for paragraph in paragraphs:
            if current and len(current) + len(paragraph) + 2 > self.max_chunk_chars:
                chunks.append(current)
                current = ""
            if len(paragraph) > self.max_chunk_chars:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(
                    paragraph[index : index + self.max_chunk_chars]
                    for index in range(0, len(paragraph), self.max_chunk_chars)
                )
            else:
                current = f"{current}\n\n{paragraph}".strip()
        if current:
            chunks.append(current)
        return chunks

