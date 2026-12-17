"""Tests for src/llm.py. Unit tests mock ollama.chat; the `ollama` test calls a real model."""

import re

import pytest

from src import llm

CHUNKS = [
    {
        "text": "Cool the burn under cool running water for 20 minutes.",
        "source": "Test First Aid Guide",
        "url": "https://example.org/burns",
        "topic": "burn",
        "section": "Treatment",
        "score": 0.82,
    },
    {
        "text": "Do not put ice, butter or toothpaste on a burn. Cover it loosely with a clean, non-fluffy dressing.",
        "source": "Test School Health Sheet",
        "url": "https://example.org/school-burns",
        "topic": "burn",
        "section": "What not to do",
        "score": 0.74,
    },
]


class FakeResponseError(Exception):
    def __init__(self, error="", status_code=-1):
        super().__init__(error)
        self.status_code = status_code


class FakeOllama:
    """Stands in for the ollama module and records chat() calls."""

    ResponseError = FakeResponseError

    def __init__(self, reply="1. Cool the burn under running water [1].", raises=None):
        self.reply = reply
        self.raises = raises
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if self.raises:
            raise self.raises
        return {"message": {"role": "assistant", "content": self.reply}}


@pytest.fixture
def fake(monkeypatch):
    f = FakeOllama()
    monkeypatch.setattr(llm, "ollama", f)
    return f


def test_user_message_has_numbered_passages_then_question(fake):
    llm.generate("How do I treat a burn?", CHUNKS)
    user = fake.calls[0]["messages"][1]
    assert user["role"] == "user"
    content = user["content"]
    assert "[1] (Test First Aid Guide) Cool the burn under cool running water for 20 minutes." in content
    assert "[2] (Test School Health Sheet) Do not put ice" in content
    assert content.index("[1]") < content.index("[2]") < content.index("Question: How do I treat a burn?")


def test_system_prompt_is_sent(fake):
    llm.generate("How do I treat a burn?", CHUNKS)
    system = fake.calls[0]["messages"][0]
    assert system["role"] == "system"
    assert system["content"] == llm.load_system_prompt()
    assert "Answer ONLY using the numbered passages" in system["content"]
    assert llm.NO_ANSWER in system["content"]


def test_temperature_zero_and_model_from_config(fake):
    llm.generate("How do I treat a burn?", CHUNKS)
    call = fake.calls[0]
    assert call["options"]["temperature"] == 0
    assert call["model"] == llm.load_config()["model"] == "llama3.2:3b"


def test_returns_model_reply(fake):
    assert llm.generate("How do I treat a burn?", CHUNKS) == "1. Cool the burn under running water [1]."


def _run(monkeypatch, reply):
    monkeypatch.setattr(llm, "ollama", FakeOllama(reply=reply))
    return llm.generate_with_details("How do I treat a burn?", CHUNKS)


def test_filter_all_steps_cited(monkeypatch):
    reply = "1. Cool the burn under running water. [1]\n2. Cover it loosely. [2]"
    r = _run(monkeypatch, reply)
    assert r.answer == reply
    assert (r.steps_kept, r.steps_dropped, r.other_lines_dropped) == (2, 0, 0)
    assert r.raw == reply


def test_filter_drops_uncited_steps_and_renumbers(monkeypatch, caplog):
    reply = (
        "Here is what to do:\n"
        "1. Cool the burn under running water. [1]\n"
        "2. Remove any jewelry around the burn.\n"
        "3. Cover it loosely. [2]\n"
        "Note: see a doctor if it blisters."
    )
    with caplog.at_level("WARNING", logger="src.llm"):
        r = _run(monkeypatch, reply)
    assert r.answer == "1. Cool the burn under running water. [1]\n2. Cover it loosely. [2]"
    assert (r.steps_kept, r.steps_dropped, r.other_lines_dropped) == (2, 1, 2)
    assert r.raw == reply  # raw output kept unchanged for evaluation
    assert "dropped 1 uncited step(s) and 2 other line(s); kept 2 step(s)" in caplog.text
    assert "jewelry" not in caplog.text  # counts only, never the dropped text


def test_filter_none_cited_returns_fallback(monkeypatch):
    reply = "1. Remove any jewelry.\n2. Apply aloe vera."
    r = _run(monkeypatch, reply)
    assert r.answer == llm.NO_ANSWER
    assert (r.steps_kept, r.steps_dropped) == (0, 2)
    assert llm.generate("How do I treat a burn?", CHUNKS) == llm.NO_ANSWER


def test_filter_drops_citation_to_missing_passage(monkeypatch):
    reply = (
        "1. Cool the burn under running water. [1]\n"
        "2. Apply a burn gel. [3]\n"
        "3. Cover it loosely. [2][5]"
    )
    r = _run(monkeypatch, reply)
    assert r.answer == "1. Cool the burn under running water. [1]"
    assert (r.steps_kept, r.steps_dropped) == (1, 2)


def test_filter_keeps_exact_no_answer_reply(monkeypatch):
    r = _run(monkeypatch, llm.NO_ANSWER)
    assert r.answer == llm.NO_ANSWER
    assert (r.steps_kept, r.steps_dropped, r.other_lines_dropped) == (0, 0, 0)


# --- Bare "call emergency services" steps (head bump case) --------------------

HEAD_CHUNKS = [
    {**CHUNKS[0], "section": "Neck or back injury after a fall", "text": (
        "Suspect a spinal injury after any fall, collision or hard impact.\n"
        "Call emergency services immediately if there is severe pain in the head, neck or back.\n"
        "Call emergency services for tingling, numbness, loss of movement or trouble breathing.\n"
        "Loosen clothing around the neck."
    )},
    {**CHUNKS[1], "section": "Concussion follow-up", "text": (
        "Have the student stop the activity and rest. Watch the student closely."
    )},
]


def _run_head(monkeypatch, reply):
    monkeypatch.setattr(llm, "ollama", FakeOllama(reply=reply))
    return llm.generate_with_details("A student bumped their head on a desk", HEAD_CHUNKS)


def test_bare_call_gets_passage_signs_and_moves_after_care(monkeypatch):
    reply = (
        "1. Call emergency services immediately. [1]\n"
        "2. Loosen clothing around the neck. [1]\n"
        "3. Have the student stop the activity and rest. [2]"
    )
    r = _run_head(monkeypatch, reply)
    assert r.answer == (
        "1. Loosen clothing around the neck. [1]\n"
        "2. Have the student stop the activity and rest. [2]\n"
        "3. Call emergency services immediately if there is severe pain in the head, neck or back. [1]\n"
        "4. Call emergency services for tingling, numbness, loss of movement or trouble breathing. [1]"
    )
    assert r.calls_restored == 1
    assert r.steps_kept == 4
    assert not any(_BARE(line) for line in r.answer.splitlines())


def _BARE(line: str) -> bool:
    return bool(re.fullmatch(r"\d+\. call emergency services(?: immediately| right away)?\.? \[\d+\]", line.lower()))


@pytest.mark.parametrize("bare", [
    "Call emergency services right away. [1]",
    "call emergency services [1]",
    "Get emergency help now. [1]",
    "Call 911 immediately. [1]",
])
def test_bare_call_variants_are_restored(monkeypatch, bare):
    r = _run_head(monkeypatch, f"1. {bare}\n2. Loosen clothing around the neck. [1]")
    assert r.calls_restored == 1
    assert "if there is severe pain in the head, neck or back" in r.answer


def test_conditional_call_is_left_alone(monkeypatch):
    reply = (
        "1. Call emergency services if there is severe pain in the head, neck or back. [1]\n"
        "2. Loosen clothing around the neck. [1]"
    )
    r = _run_head(monkeypatch, reply)
    assert r.answer == reply
    assert r.calls_restored == 0


def test_bare_call_kept_when_passage_has_no_call_sentence(monkeypatch):
    # Passage [2] never says to call for help: the step is kept, never dropped.
    reply = "1. Have the student stop the activity and rest. [2]\n2. Call emergency services immediately. [2]"
    r = _run_head(monkeypatch, reply)
    assert r.answer == reply
    assert r.calls_restored == 0


def test_restored_sign_not_duplicated(monkeypatch):
    reply = (
        "1. Call emergency services for tingling, numbness, loss of movement or trouble breathing. [1]\n"
        "2. Call emergency services immediately. [1]"
    )
    r = _run_head(monkeypatch, reply)
    assert r.answer.count("tingling") == 1
    assert r.answer.endswith("severe pain in the head, neck or back. [1]")


def test_no_chunks_returns_no_answer_without_calling_model(fake):
    assert llm.generate("How do I treat a burn?", []) == llm.NO_ANSWER
    assert fake.calls == []


def test_config_defaults_when_file_missing(tmp_path):
    assert llm.load_config(tmp_path / "missing.yaml") == {"model": "llama3.2:3b", "temperature": 0}


@pytest.mark.parametrize(
    "error",
    [ConnectionError("Failed to connect to Ollama"), FakeResponseError("model not found", 404)],
    ids=["not-running", "model-missing"],
)
def test_clear_error_when_ollama_unavailable(monkeypatch, error):
    monkeypatch.setattr(llm, "ollama", FakeOllama(raises=error))
    with pytest.raises(llm.OllamaUnavailableError, match="Start the Ollama app and run: ollama pull llama3.2:3b"):
        llm.generate("How do I treat a burn?", CHUNKS)


def test_clear_error_when_package_missing(monkeypatch):
    monkeypatch.setattr(llm, "ollama", None)
    with pytest.raises(llm.OllamaUnavailableError, match="ollama pull llama3.2:3b"):
        llm.generate("How do I treat a burn?", CHUNKS)


def _ollama_ready() -> str | None:
    """Return None if a real call can be made, else the reason to skip."""
    if llm.ollama is None:
        return "ollama Python package not installed"
    model = llm.load_config()["model"]
    try:
        names = {m.get("model") or m.get("name") for m in llm.ollama.list()["models"]}
    except Exception as e:  # not running / unreachable
        return f"Ollama not reachable: {e}"
    if model not in names:
        return f"model {model} not pulled"
    return None


@pytest.mark.ollama
def test_real_ollama_call():
    reason = _ollama_ready()
    if reason:
        pytest.skip(reason)
    result = llm.generate_with_details(
        "How do I help a classmate who burned their hand on a hot pan?", CHUNKS
    )
    answer = result.answer
    print("\n--- Raw model output ---\n" + result.raw.strip())
    print(f"--- Filter: kept {result.steps_kept}, dropped {result.steps_dropped} step(s), "
          f"{result.other_lines_dropped} other line(s) ---")
    print("--- Answer shown to user ---\n" + answer + "\n---------------------")

    steps = [line.strip() for line in answer.splitlines() if re.match(r"\s*\d+[.)]\s", line)]
    assert steps, "expected numbered steps"
    for step in steps:
        cited = [int(n) for n in re.findall(r"\[(\d+)\]", step)]
        assert cited, f"step has no [n] citation: {step!r}"
        assert all(1 <= n <= len(CHUNKS) for n in cited), f"cites a passage that doesn't exist: {step!r}"

    lowered = answer.lower()
    for banned in ("not explicitly mentioned", "general first aid", "note:"):
        assert banned not in lowered, f"answer contains {banned!r}"
