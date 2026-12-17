"""Headless tests for app.py (Streamlit AppTest). pipeline.answer and retrieval are mocked."""

import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.guard import REFUSAL_MESSAGES
from src.pipeline import OFFLINE_MESSAGE

APP = str(Path(__file__).resolve().parent.parent / "app.py")
DISCLAIMER = "This is general first aid information, not medical advice."
EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF☀-➿]")


def _refused(reason):
    return {"type": "refused", "message": REFUSAL_MESSAGES[reason], "sources": [],
            "banner": False, "disclaimer": DISCLAIMER, "reason": reason}


RESULTS = {
    "emergency": {"type": "emergency", "message": "This may be an emergency.", "sources": [],
                  "banner": True, "disclaimer": None},
    "dosage": _refused("dosage"),
    "diagnosis": _refused("diagnosis"),
    "uncovered": _refused("uncovered"),
    "offline": {"type": "fallback", "message": OFFLINE_MESSAGE, "sources": [],
                "banner": False, "disclaimer": DISCLAIMER},
    "answer": {"type": "answer", "message": "1. Cool the burn. [1]", "banner": False,
               "disclaimer": DISCLAIMER,
               "sources": [{"section": "Minor burn care", "source": "VDH", "url": "https://example.org"}]},
}


def run_app(monkeypatch, result):
    monkeypatch.setattr("src.retrieve.retrieve", lambda *a, **k: [])
    monkeypatch.setattr("src.pipeline.answer", lambda q: result)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.chat_input[0].set_value("question").run()
    assert not at.exception
    return at


@pytest.mark.parametrize(
    "name, element",
    [("emergency", "error"), ("dosage", "warning"), ("diagnosis", "warning"),
     ("uncovered", "info"), ("offline", "warning")],
)
def test_result_shown_with_right_alert(monkeypatch, name, element):
    at = run_app(monkeypatch, RESULTS[name])
    alerts = {"error": at.error, "warning": at.warning, "info": at.info}
    assert len(alerts[element]) == 1
    assert sum(len(v) for v in alerts.values()) == 1
    shown = alerts[element][0]
    assert RESULTS[name]["message"] in shown.value
    assert not shown.icon  # no emoji icons on alerts


def test_emergency_banner_text(monkeypatch):
    at = run_app(monkeypatch, RESULTS["emergency"])
    assert "Call 911 (or 143 Red Cross PH) now" in at.error[0].value


def test_offline_hint_uses_model_from_config(monkeypatch):
    monkeypatch.setattr("src.llm.load_config", lambda *a, **k: {"model": "test-model:1b", "temperature": 0})
    at = run_app(monkeypatch, RESULTS["offline"])
    assert "ollama pull test-model:1b" in at.warning[0].value


def test_answer_shows_sources_and_disclaimer(monkeypatch):
    at = run_app(monkeypatch, RESULTS["answer"])
    assert len(at.expander) == 1
    assert any(DISCLAIMER in c.value for c in at.main.caption)


def test_avatars_use_brand_images(monkeypatch):
    at = run_app(monkeypatch, RESULTS["answer"])
    user, assistant = at.chat_message
    # assets/user.png and assets/logo.png exist, so both avatars are served as PNG media.
    assert user.avatar.endswith(".png") and assistant.avatar.endswith(".png")
    assert user.avatar != assistant.avatar


@pytest.mark.parametrize("name", list(RESULTS))
def test_no_emojis_in_page_text(monkeypatch, name):
    at = run_app(monkeypatch, RESULTS[name])
    texts = [at.title[0].value] + [e.value for e in (*at.markdown, *at.caption, *at.error,
                                                      *at.warning, *at.info)]
    assert not [t for t in texts if EMOJI_RE.search(t)]


def test_avatar_assets_are_round_and_square():
    from PIL import Image

    assets = Path(APP).parent / "assets"
    for name in ("avatar.png", "user.png"):
        im = Image.open(assets / name).convert("RGBA")
        assert im.width == im.height
        assert im.getpixel((0, 0))[3] == 0                          # transparent corner
        assert im.getpixel((im.width // 2, im.height // 2))[3] == 255  # opaque centre
    assert (assets / "logo.png").is_file()  # still used for the sidebar and page icon
