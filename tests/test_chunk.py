import json

from src import chunk

GOOD = {
    "id": "burns-minor-care", "topic": "burns", "section": "Minor burn care",
    "source": "Virginia Dept. of Health: School emergencies",
    "url": "https://example.org/a.pdf",
    "text": " ".join(["Cool the burn with cool running water."] * 10),
}


def test_good_chunk_passes():
    errors, _ = chunk.validate([GOOD])
    assert errors == []


def test_missing_and_bad_topic_and_duplicate():
    bad = dict(GOOD, topic="chest_injury")
    no_url = {k: v for k, v in GOOD.items() if k != "url"}
    errors, _ = chunk.validate([GOOD, GOOD, bad, no_url])
    joined = "\n".join(errors)
    assert "duplicate id" in joined
    assert "unknown topic" in joined
    assert "missing 'url'" in joined


def test_dose_and_length():
    dosed = dict(GOOD, id="x", text=GOOD["text"] + " Give a second dose of epinephrine.")
    long = dict(GOOD, id="y", text="word " * 200)
    short = dict(GOOD, id="z", text="Cool the burn.")
    errors, warnings = chunk.validate([dosed, long, short])
    assert any("dose-like" in e for e in errors)
    assert any("200 words" in e for e in errors)
    assert any("only 3 words" in w for w in warnings)


def test_write_jsonl(tmp_path):
    p = tmp_path / "c.jsonl"
    chunk.write_jsonl([GOOD], p)
    row = json.loads(p.read_text(encoding="utf-8").splitlines()[0])
    assert row["id"] == "burns-minor-care" and "\n" not in row["text"]