"""Hard cap on the length of every guest-facing response."""

from __future__ import annotations

MAX_RESPONSE_CHARS = 1600
_ELLIPSIS = "..."


def limit_response(text: str, max_chars: int = MAX_RESPONSE_CHARS) -> str:
    """Return ``text`` trimmed to at most ``max_chars`` characters.

    Longer text is cut after the last complete sentence, or at a word boundary with an ellipsis.
    """
    if len(text) <= max_chars:
        return text
    budget = max_chars - len(_ELLIPSIS)
    cut = text[:budget]
    sentence_end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "), cut.rfind("\n"))
    if sentence_end >= budget // 2:
        return cut[: sentence_end + 1].rstrip()
    word_end = cut.rfind(" ")
    if word_end >= budget // 2:
        cut = cut[:word_end]
    return cut.rstrip() + _ELLIPSIS
