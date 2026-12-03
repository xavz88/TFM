from __future__ import annotations

from hotel_assistant.core.response_limit import MAX_RESPONSE_CHARS, limit_response


def test_short_response_is_unchanged() -> None:
    assert limit_response("Hello there.") == "Hello there."


def test_response_of_exact_limit_is_unchanged() -> None:
    text = "a" * MAX_RESPONSE_CHARS
    assert limit_response(text) == text


def test_long_response_is_cut_at_sentence_boundary() -> None:
    result = limit_response("Short sentence. " * 300)
    assert len(result) <= MAX_RESPONSE_CHARS
    assert result.endswith("sentence.")


def test_unbroken_text_is_still_capped() -> None:
    assert len(limit_response("x" * 5000)) == MAX_RESPONSE_CHARS


def test_cut_prefers_word_boundary() -> None:
    result = limit_response("word " * 500)
    assert len(result) <= MAX_RESPONSE_CHARS
    assert result.endswith("word...")
