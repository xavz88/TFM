"""Consistency checks for the fine-tuning dataset, its paraphrase validation set, and the
general evaluation cases."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from tests.evaluate_multi_intent import GENERAL_CASES_PATH, MultiIntentCase

ROOT = Path(__file__).resolve().parents[1]
CAR_PIN = "Sa Vall Private Parking"
WALK_PIN = "Sa Vall Turismo de interior"


def _rows(name: str) -> list[dict[str, object]]:
    text = (ROOT / name).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _normalize(text: object) -> str:
    return " ".join(str(text).casefold().split())


def _passes(answer: str, must_contain: list[list[str]], must_not_contain: list[str]) -> bool:
    # Same rule as the notebook's factual accuracy and the evaluator's content checks.
    lowered = answer.casefold()
    return all(any(option.casefold() in lowered for option in group) for group in must_contain) and (
        not any(text.casefold() in lowered for text in must_not_contain)
    )


class FineTuneDatasetTests(unittest.TestCase):
    def test_every_training_row_is_a_question_and_answer(self) -> None:
        for row in _rows("QA.jsonl"):
            self.assertEqual(set(row), {"instruction", "output"})
            self.assertTrue(str(row["instruction"]).strip())
            self.assertTrue(str(row["output"]).strip())

    def test_training_questions_are_unique(self) -> None:
        questions = [_normalize(row["instruction"]) for row in _rows("QA.jsonl")]
        repeated = {q for q in questions if questions.count(q) > 1}
        self.assertEqual(repeated, set())

    def test_directions_name_the_real_google_maps_pins(self) -> None:
        for row in _rows("QA.jsonl"):
            output = str(row["output"])
            self.assertNotIn("interior tourism", output.casefold())
            self.assertNotIn("private parking name", output.casefold())

    def test_refusals_are_well_represented(self) -> None:
        # Unknown facts must be answered with a referral to the front desk, not invented.
        refusals = [r for r in _rows("QA.jsonl") if "front desk" in str(r["output"]).casefold()]
        self.assertGreaterEqual(len(refusals), 50)

    def test_parking_does_not_dominate_the_dataset(self) -> None:
        parking = [
            r for r in _rows("QA.jsonl")
            if re.search(r"\b(park|parking|garage|car park)\b", str(r["instruction"]).casefold())
            and not re.search(r"private parking'|main road|navigat|gps", str(r["output"]).casefold())
            and not str(r["output"]).lstrip().startswith("{")
        ]
        self.assertLessEqual(len(parking), 30)

    def test_unseen_refusal_topics_are_not_trained(self) -> None:
        # unknown_unseen questions measure refusals on topics absent from training.
        training = " ".join(str(r["instruction"]).casefold() for r in _rows("QA.jsonl"))
        patterns = [
            r"\bsauna", r"\bhair ?dryer", r"\bvegan", r"\bjacuzzi", r"\bhot tub", r"\blift\b",
            r"\belevator", r"\bbabysit", r"\bking[ -]size", r"\ba safe\b", r"\bsmok",
        ]
        unseen = [r for r in _rows("QA_validation.jsonl") if r["topic"] == "unknown_unseen"]
        self.assertGreaterEqual(len(unseen), 8)
        for pattern in patterns:
            self.assertNotRegex(training, pattern)

    def test_pool_refusals_confirm_the_pool_exists(self) -> None:
        for row in _rows("QA.jsonl"):
            output = str(row["output"]).casefold()
            if "pool" in str(row["instruction"]).casefold() and "front desk" in output:
                self.assertTrue(output.startswith("yes"), row)


class ParaphraseValidationTests(unittest.TestCase):
    def test_validation_questions_are_not_in_training(self) -> None:
        training = {_normalize(row["instruction"]) for row in _rows("QA.jsonl")}
        for row in _rows("QA_validation.jsonl"):
            self.assertNotIn(_normalize(row["instruction"]), training)

    def test_reference_answers_pass_their_own_checks(self) -> None:
        rows = _rows("QA_validation.jsonl")
        self.assertGreaterEqual(len(rows), 150)
        for row in rows:
            self.assertTrue(row["topic"])
            must_contain = row["must_contain"]
            self.assertIsInstance(must_contain, list)
            self.assertTrue(must_contain, row)
            self.assertTrue(
                _passes(str(row["output"]), must_contain, row.get("must_not_contain") or []),  # type: ignore[arg-type]
                row,
            )

    def test_pool_paraphrases_reject_a_front_desk_refusal(self) -> None:
        refusal = "I don't have information about a pool. Please contact the front desk."
        pool = [
            row for row in _rows("QA_validation.jsonl")
            if row["topic"] == "pool" and "front desk" in (row.get("must_not_contain") or [])  # type: ignore[operator]
        ]
        self.assertGreaterEqual(len(pool), 4)
        for row in pool:
            self.assertFalse(
                _passes(refusal, row["must_contain"], row["must_not_contain"])  # type: ignore[arg-type]
            )


class GeneralCasesTests(unittest.TestCase):
    def test_every_general_case_checks_the_answer_content(self) -> None:
        raw = json.loads(GENERAL_CASES_PATH.read_text(encoding="utf-8"))
        cases = [MultiIntentCase.model_validate(item) for item in raw]
        self.assertEqual(len({case.id for case in cases}), len(cases))
        for case in cases:
            self.assertTrue(case.must_contain, case.id)


if __name__ == "__main__":
    unittest.main()
