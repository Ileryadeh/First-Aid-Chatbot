"""retrieve(query, k) -> list of chunk dicts, best first.

Contract (used by src/pipeline.py):
  each dict has text, source, url, topic, section and score (plain float, cosine similarity).
  Returns [] for a blank query. It does NOT apply the similarity threshold; pipeline does.
The model and index load lazily on the first call and are cached.
If the index is missing it is built from data/chunks/chunks.jsonl.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from src import index as idx

ROOT = Path(__file__).resolve().parent.parent


def load_retrieval_config(config_path: Path = ROOT / "config.yaml") -> dict:
    cfg = {}
    if Path(config_path).exists():
        cfg = (yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}).get("retrieval", {}) or {}

    def path(key, default):
        p = Path(cfg.get(key, default))
        return p if p.is_absolute() else ROOT / p

    return {
        "k": int(cfg.get("k", 3)),
        "chunks_path": path("chunks_path", idx.DEFAULT_CHUNKS),
        "index_dir": path("index_dir", idx.DEFAULT_INDEX_DIR),
        "embedding_model": cfg.get("embedding_model", idx.DEFAULT_MODEL),
    }


class Retriever:
    def __init__(self, chunks_path: Path, index_dir: Path, embedder=None, model_name: str = idx.DEFAULT_MODEL):
        self.chunks_path, self.index_dir = Path(chunks_path), Path(index_dir)
        self.model_name = model_name
        self._embed = embedder
        self._index = None
        self._meta: list[dict] = []

    def _get_embedder(self):
        if self._embed is None:
            self._embed = idx.make_embedder(self.model_name)
        return self._embed

    def _load(self) -> None:
        import faiss

        index_file, meta_file = self.index_dir / "faiss.index", self.index_dir / "meta.json"
        if not (index_file.exists() and meta_file.exists()):
            idx.build_index(idx.load_chunks(self.chunks_path), self._get_embedder(), self.index_dir)
        import json

        self._index = faiss.read_index(str(index_file))
        self._meta = json.loads(meta_file.read_text(encoding="utf-8"))

    def retrieve(self, query: str, k: int = 3) -> list[dict]:
        if not query or not query.strip() or k < 1:
            return []
        if self._index is None:
            self._load()
        index = self._index
        assert index is not None
        q = self._get_embedder()([query.strip()])
        scores, ids = index.search(q, min(k, len(self._meta)))
        out = []
        for score, i in zip(scores[0], ids[0]):
            if i < 0:
                continue
            c = self._meta[int(i)]
            out.append({
                "text": c["text"], "source": c["source"], "url": c["url"],
                "topic": c["topic"], "section": c["section"], "score": float(score),
            })
        return out


_default: Retriever | None = None


def retrieve(query: str, k: int = 3) -> list[dict]:
    global _default
    if _default is None:
        cfg = load_retrieval_config()
        _default = Retriever(cfg["chunks_path"], cfg["index_dir"], model_name=cfg["embedding_model"])
    return _default.retrieve(query, k)