"""End-to-end flow: emergency filter, guard, retrieve, threshold, then LLM answer or fallback.

answer(question) returns a dict:
    type     "emergency" | "refused" | "fallback" | "answer"
    message     text to show
    sources     the chunks passed to the LLM, i.e. those scoring at or above
                similarity_threshold ([n] in the answer is sources[n-1]); [] otherwise
    banner      True only for emergencies (show the 911 / 143 banner)
    disclaimer  the disclaimer text for every non-emergency result; None for emergencies
"""

from __future__ import annotations

import logging
from pathlib import Path

from src.emergency import EMERGENCY_MESSAGE, is_emergency
from src.guard import REFUSAL_MESSAGES, is_restricted
from src.llm import NO_ANSWER, OllamaUnavailableError, generate
from src.retrieve import retrieve

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"

DEFAULT_K = 3
DEFAULT_SIMILARITY_THRESHOLD = 0.5
DEFAULT_DISCLAIMER = (
    "This is general first aid information, not medical advice. "
    "Always tell the school nurse or a teacher."
)
FALLBACK_MESSAGE = NO_ANSWER
OFFLINE_MESSAGE = (
    "Sorry, the first aid assistant is not available right now. "
    "Please ask the school nurse or a teacher."
)


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Return k, similarity_threshold and disclaimer from config.yaml, with defaults."""
    cfg: dict = {}
    try:
        import yaml

        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except (OSError, ImportError):
        pass
    retrieval = cfg.get("retrieval") or {}
    return {
        "k": int(retrieval.get("k", DEFAULT_K)),
        "similarity_threshold": float(retrieval.get("similarity_threshold", DEFAULT_SIMILARITY_THRESHOLD)),
        "disclaimer": cfg.get("disclaimer", DEFAULT_DISCLAIMER),
    }


def _result(type_: str, message: str, disclaimer: str, sources: list[dict] | None = None) -> dict:
    """A non-emergency result: always carries the disclaimer."""
    return {
        "type": type_,
        "message": message,
        "sources": sources or [],
        "banner": False,
        "disclaimer": disclaimer,
    }


def answer(question: str) -> dict:
    """Route a question: emergency -> guard -> retrieve -> threshold -> LLM or fallback."""
    cfg = load_config()
    disclaimer = cfg["disclaimer"]

    # a. Emergency filter first: nothing else runs.
    flagged, _rule = is_emergency(question)
    if flagged:
        return {
            "type": "emergency",
            "message": EMERGENCY_MESSAGE,
            "sources": [],
            "banner": True,
            "disclaimer": None,
        }

    # b. Dosage / diagnosis guard.
    restricted, category = is_restricted(question)
    if restricted:
        return _result("refused", REFUSAL_MESSAGES[category], disclaimer)

    # c. Retrieve.
    chunks = retrieve(question, k=cfg["k"])

    # d. Threshold: keep only chunks at or above it, so an unrelated passage
    # (e.g. nosebleed steps for a burn question) never reaches the LLM.
    # No LLM call if nothing relevant is left.
    chunks = [c for c in chunks if c.get("score", 0.0) >= cfg["similarity_threshold"]]
    if not chunks:
        return _result("fallback", FALLBACK_MESSAGE, disclaimer)

    # e. Grounded answer. f. Any LLM failure becomes a friendly fallback.
    try:
        text = generate(question, chunks)
    except OllamaUnavailableError as e:
        logger.error("LLM unavailable: %s", e)
        return _result("fallback", OFFLINE_MESSAGE, disclaimer)
    except Exception:
        logger.exception("LLM call failed")
        return _result("fallback", OFFLINE_MESSAGE, disclaimer)

    # The step filter returns NO_ANSWER when no cited step survives.
    if text.strip() == NO_ANSWER:
        return _result("fallback", FALLBACK_MESSAGE, disclaimer)
    return _result("answer", text, disclaimer, sources=chunks)
