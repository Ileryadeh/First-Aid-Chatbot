import json

import yaml

from src import eval_retrieval as ev
import hashlib
import re

import numpy as np

from src.retrieve import Retriever

CHUNKS = [
    {"id": "b", "topic": "burns", "section": "Minor burn care", "source": "S1", "url": "http://x/1",
     "text": "Cool the burn with cool running water. Do not use ice on the burn."},
    {"id": "n", "topic": "nosebleeds", "section": "Stopping a nosebleed", "source": "S2", "url": "http://x/2",
     "text": "Lean forward and pinch the soft part of the nose until the nosebleed stops."},
]


def fake_embed(texts):
    out = np.zeros((len(texts), 256), dtype="float32")
    for r, t in enumerate(texts):
        for w in re.findall(r"[a-z]+", t.lower()):
            out[r, int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
    n = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(n == 0, 1, n)


def test_eval_set_ids_exist_in_chunks_yaml():
    chunks = yaml.safe_load(ev.ROOT.joinpath("data/chunks/chunks.yaml").read_text(encoding="utf-8"))
    ids = {c["id"] for c in chunks}
    data = yaml.safe_load(ev.EVAL_PATH.read_text(encoding="utf-8"))
    for item in data["in_scope"]:
        assert set(item["expected_ids"]) <= ids, item["q"]
    assert len(data["out_of_scope"]) >= 10


def test_evaluate_and_sweep(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text("\n".join(json.dumps(c) for c in CHUNKS), encoding="utf-8")
    r = Retriever(p, tmp_path / "i", embedder=fake_embed)
    data = {"in_scope": [{"q": "cool a burn with water", "expected_ids": ["b"]}],
            "out_of_scope": ["zzz qqq"]}
    res = ev.evaluate(r, data, ev.text_to_id(p))
    assert res["hit_rate"] == 1.0 and res["mrr"] == 1.0
    rows = ev.sweep(res["in_scores"], res["out_scores"], [0.1, 0.99])
    assert rows[0][1] == 1.0 and rows[1][1] == 0.0