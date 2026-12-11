"""Retrieve the top-k passages for a question from the index."""

# TEMP: replace with Partner A's retriever.
# Everything below is a stand-in so the pipeline can run end to end before the
# real index exists. The chunks are sample text, NOT a verified source, and the
# scores come from keyword overlap, not embeddings. Keep the signature:
#     retrieve(query: str, k: int = 3) -> list[dict]
# Each dict has: text, score, source, url, topic, section. Sorted best first.

from __future__ import annotations

import re

_FAKE_CHUNKS: tuple[dict, ...] = (
    {
        "text": (
            "Cool the burn under cool running water for at least 20 minutes. "
            "Remove rings or tight items near the burn unless they are stuck. "
            "Cover the burn loosely with a clean, non-fluffy dressing. "
            "Do not put ice, butter or creams on the burn."
        ),
        "source": "TEMP sample chunk (not a verified source)",
        "url": "https://example.org/temp/burn",
        "topic": "burn",
        "section": "Treatment",
        "keywords": {"burn", "scald", "hot", "fire", "stove", "pan", "kettle", "lab", "chemical", "blister"},
    },
    {
        "text": (
            "Sit the person down and have them lean forward. Pinch the soft part "
            "of the nose for 10 to 15 minutes and breathe through the mouth. "
            "Do not tilt the head back."
        ),
        "source": "TEMP sample chunk (not a verified source)",
        "url": "https://example.org/temp/nosebleed",
        "topic": "nosebleed",
        "section": "Treatment",
        "keywords": {"nosebleed", "nose", "nostril"},
    },
    {
        "text": (
            "Rest the injured ankle or wrist. Put an ice pack wrapped in a cloth on "
            "it for up to 20 minutes. Raise the injured part and support it."
        ),
        "source": "TEMP sample chunk (not a verified source)",
        "url": "https://example.org/temp/sprain",
        "topic": "sprain",
        "section": "Treatment",
        "keywords": {"sprain", "twist", "ankle", "wrist", "knee", "swell", "swollen", "rolled"},
    },
)


def _stem(word: str) -> str:
    """Very rough stemming so "burned", "burns", "burning" all become "burn"."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _words(text: str) -> set[str]:
    words = re.findall(r"[a-z]+", text.lower())
    return {_stem(w) for w in words} | set(words)


def retrieve(query: str, k: int = 3) -> list[dict]:
    """TEMP fake: return up to k sample chunks, scored by keyword overlap, best first.

    score = hits / (hits + 1): 0 hits -> 0.0, 1 -> 0.5, 2 -> 0.67, 3 -> 0.75.
    """
    q = _words(query)
    results = []
    for chunk in _FAKE_CHUNKS:
        hits = len(q & chunk["keywords"])
        result = {key: value for key, value in chunk.items() if key != "keywords"}
        result["score"] = round(hits / (hits + 1), 3)
        results.append(result)
    results.sort(key=lambda c: c["score"], reverse=True)
    return results[:k]
