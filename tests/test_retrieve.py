import hashlib
import json
import re

import numpy as np
import pytest

from src import index as idx
from src.retrieve import Retriever


def fake_embed(texts):
    """Bag-of-words hashing embedder: deterministic, no model download."""
    out = np.zeros((len(texts), 256), dtype="float32")
    for r, t in enumerate(texts):
        for w in re.findall(r"[a-z]+", t.lower()):
            out[r, int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms == 0, 1, norms)


CHUNKS = [
    {"id": "b", "topic": "burns", "section": "Minor burn care", "source": "S1", "url": "http://x/1",
     "text": "Cool the burn with cool running water. Do not use ice on the burn."},
    {"id": "n", "topic": "nosebleeds", "section": "Stopping a nosebleed", "source": "S2", "url": "http://x/2",
     "text": "Lean forward and pinch the soft part of the nose until the nosebleed stops."},
    {"id": "f", "topic": "sprains_fractures", "section": "Sprains", "source": "S3", "url": "http://x/3",
     "text": "Support the injured ankle and put a cold pack on the swelling."},
]


@pytest.fixture
def retriever(tmp_path):
    p = tmp_path / "chunks.jsonl"
    p.write_text("\n".join(json.dumps(c) for c in CHUNKS), encoding="utf-8")
    return Retriever(p, tmp_path / "index", embedder=fake_embed)


def test_contract_fields_and_order(retriever):
    res = retriever.retrieve("how do I cool a burn with water", k=3)
    assert res[0]["topic"] == "burns"
    assert len(res) == 3
    for r in res:
        assert set(r) == {"text", "source", "url", "topic", "section", "score"}
        assert type(r["score"]) is float
    assert [r["score"] for r in res] == sorted((r["score"] for r in res), reverse=True)


def test_k_limits_results(retriever):
    assert len(retriever.retrieve("nosebleed", k=1)) == 1
    assert retriever.retrieve("nosebleed", k=10)[0]["topic"] == "nosebleeds"


@pytest.mark.parametrize("q", ["", "   ", None])
def test_blank_query_returns_empty(retriever, q):
    assert retriever.retrieve(q) == []


def test_index_is_built_and_reused(retriever, tmp_path):
    retriever.retrieve("burn")
    assert (tmp_path / "index" / "faiss.index").exists()
    again = Retriever(retriever.chunks_path, retriever.index_dir, embedder=fake_embed)
    assert again.retrieve("burn")[0]["topic"] == "burns"


def test_missing_chunks_file_gives_clear_error(tmp_path):
    r = Retriever(tmp_path / "none.jsonl", tmp_path / "index", embedder=fake_embed)
    with pytest.raises(FileNotFoundError, match="src.chunk"):
        r.retrieve("burn")


def test_real_model_smoke(tmp_path):
    """Uses the real MiniLM model; skipped if it can't be loaded (e.g. offline)."""
    pytest.importorskip("sentence_transformers")
    try:
        embed = idx.make_embedder()
    except Exception as e:  # model not downloadable
        pytest.skip(f"model unavailable: {e}")
    p = tmp_path / "c.jsonl"
    p.write_text("\n".join(json.dumps(c) for c in CHUNKS), encoding="utf-8")
    res = Retriever(p, tmp_path / "i", embedder=embed).retrieve("my nose is bleeding", k=1)
    assert res[0]["topic"] == "nosebleeds"