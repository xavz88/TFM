"""Human review and curated dataset export operations."""

from __future__ import annotations

import json
from pathlib import Path

from hotel_assistant.persistence.database import Database


class ReviewService:
    def __init__(self, database: Database) -> None:
        self.database = database

    def review(self, turn_id: str, correct: bool) -> dict[str, object]:
        self.database.review_turn(turn_id, correct)
        turn = self.database.get_turn(turn_id)
        if turn is None:
            raise KeyError(f"Unknown turn ID: {turn_id}")
        return {
            "turn_id": turn_id,
            "isCorrectAnswer": turn["is_correct_answer"],
            "curated": correct,
        }

    def export(self, output_path: Path) -> int:
        pairs = self.database.export_curated_pairs()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(pairs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return len(pairs)

