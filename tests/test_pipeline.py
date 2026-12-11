"""Tests for src/pipeline.py. retrieve and generate are mocked."""

import pytest

from src import pipeline
from src.emergency import EMERGENCY_MESSAGE
from src.guard import REFUSAL_MESSAGES
from src.llm import NO_ANSWER, OllamaUnavailableError
from src.retrieve import retrieve as fake_retrieve

DISCLAIMER = (
    "This is general first aid information, not medical advice. "
    "Always tell the school nurse or a teacher."
)

BURN_CHUNK = {
    "text": "Cool the burn under cool running water for at least 20 minutes.",
    "score": 0.8,
    "source": "Test source",
    "url": "https://example.org/burn",
    "topic": "burn",
    "section": "Treatment",
}


class Spy:
    """Records calls; returns a value or raises."""

    def __init__(self, returns=None, raises=None):
        self.returns, self.raises, self.calls = returns, raises, []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.raises:
            raise self.raises
        return self.returns


@pytest.fixture
def spies(monkeypatch):
    s = {
        "guard": Spy(returns=(False, None)),
        "retrieve": Spy(returns=[BURN_CHUNK]),
        "generate": Spy(returns="1. Cool the burn under cool running water. [1]"),
    }
    monkeypatch.setattr(pipeline, "retrieve", s["retrieve"])
    monkeypatch.setattr(pipeline, "generate", s["generate"])
    return s


def test_emergency_stops_before_guard(monkeypatch, spies):
    monkeypatch.setattr(pipeline, "is_restricted", spies["guard"])
    r = pipeline.answer("he is not breathing, how much paracetamol do I give?")
    assert r == {
        "type": "emergency",
        "message": EMERGENCY_MESSAGE,
        "sources": [],
        "banner": True,
        "disclaimer": None,
    }
    assert spies["guard"].calls == []
    assert spies["retrieve"].calls == []
    assert spies["generate"].calls == []


def test_dosage_refused_without_retrieve_or_generate(spies):
    r = pipeline.answer("how many biogesic can I give a grade 3 student")
    assert r["type"] == "refused"
    assert r["message"] == REFUSAL_MESSAGES["dosage"]
    assert r["disclaimer"] == DISCLAIMER
    assert r["sources"] == [] and r["banner"] is False
    assert spies["retrieve"].calls == []
    assert spies["generate"].calls == []


def test_diagnosis_refused(spies):
    r = pipeline.answer("is his arm broken after falling in PE")
    assert r["type"] == "refused"
    assert r["message"] == REFUSAL_MESSAGES["diagnosis"]
    assert r["disclaimer"] == DISCLAIMER


def test_low_score_falls_back_without_generate(spies):
    spies["retrieve"].returns = [dict(BURN_CHUNK, score=0.3)]
    r = pipeline.answer("how do I make a paper airplane")
    assert r == {
        "type": "fallback",
        "message": NO_ANSWER,
        "sources": [],
        "banner": False,
        "disclaimer": DISCLAIMER,
    }
    assert spies["generate"].calls == []


def test_no_chunks_falls_back_without_generate(spies):
    spies["retrieve"].returns = []
    assert pipeline.answer("how do I treat a burn")["type"] == "fallback"
    assert spies["generate"].calls == []


def test_retrieve_called_with_k_from_config(spies):
    pipeline.answer("how do I treat a burn")
    args, kwargs = spies["retrieve"].calls[0]
    assert args == ("how do I treat a burn",) and kwargs == {"k": 3}


def test_normal_question_answered_with_sources(spies):
    r = pipeline.answer("how do I treat a burn")
    assert r == {
        "type": "answer",
        "message": "1. Cool the burn under cool running water. [1]",
        "sources": [BURN_CHUNK],
        "banner": False,
        "disclaimer": DISCLAIMER,
    }
    assert spies["generate"].calls[0][0] == ("how do I treat a burn", [BURN_CHUNK])


def test_only_chunks_above_threshold_reach_the_llm(spies):
    nosebleed = dict(BURN_CHUNK, topic="nosebleed", score=0.0, text="Lean forward and pinch the nose.")
    spies["retrieve"].returns = [BURN_CHUNK, nosebleed]
    r = pipeline.answer("how do I treat a burn")
    assert spies["generate"].calls[0][0] == ("how do I treat a burn", [BURN_CHUNK])
    assert r["sources"] == [BURN_CHUNK]


def test_all_steps_filtered_becomes_fallback(spies):
    spies["generate"].returns = NO_ANSWER
    r = pipeline.answer("how do I treat a burn")
    assert r["type"] == "fallback" and r["sources"] == []
    assert r["disclaimer"] == DISCLAIMER


@pytest.mark.parametrize(
    "error",
    [OllamaUnavailableError("Start the Ollama app and run: ollama pull llama3.2:3b"), RuntimeError("boom")],
    ids=["ollama-unavailable", "other-llm-error"],
)
def test_llm_error_falls_back_without_crashing(spies, error):
    spies["generate"].raises = error
    r = pipeline.answer("how do I treat a burn")
    assert r["type"] == "fallback"
    assert r["message"] == pipeline.OFFLINE_MESSAGE
    assert r["disclaimer"] == DISCLAIMER
    assert r["sources"] == [] and r["banner"] is False


def test_config_values():
    assert pipeline.load_config() == {"k": 3, "similarity_threshold": 0.5, "disclaimer": DISCLAIMER}


def test_fake_retrieve_scores_differ_by_question():
    burn = fake_retrieve("my classmate burned her hand in the science lab")
    nose = fake_retrieve("how do I stop a nosebleed")
    assert burn[0]["topic"] == "burn" and nose[0]["topic"] == "nosebleed"
    assert burn[0]["score"] != nose[0]["score"] or burn[0]["topic"] != nose[0]["topic"]
    assert fake_retrieve("how do I make a paper airplane")[0]["score"] == 0.0
    for chunk in burn:
        assert set(chunk) == {"text", "score", "source", "url", "topic", "section"}
    assert len(fake_retrieve("burn", k=2)) == 2


@pytest.mark.parametrize(
    "question",
    [
        "she is not breathing",
        "how many biogesic can I give a grade 3 student",
        "how do I make a paper airplane",
        "how do I treat a burn",
    ],
)
def test_result_shape_and_disclaimer_not_in_message(spies, question):
    r = pipeline.answer(question)
    assert set(r) == {"type", "message", "sources", "banner", "disclaimer"}
    assert DISCLAIMER not in r["message"]
    assert (r["disclaimer"] is None) == (r["type"] == "emergency")
