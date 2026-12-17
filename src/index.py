"""Build the FAISS index from data/chunks/chunks.jsonl.

Usage:  python -m src.index
Writes data/index/faiss.index and data/index/meta.json (git-ignored; rebuild any time).
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # macOS faiss/torch OpenMP clash

import sys
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHUNKS = ROOT / "data" / "chunks" / "chunks.jsonl"
DEFAULT_INDEX_DIR = ROOT / "data" / "index"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

Embedder = Callable[[list[str]], np.ndarray]


def load_chunks(path: Path = DEFAULT_CHUNKS) -> list[dict]:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.chunk")
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path} has no chunks")
    return rows


def chunk_to_embed_text(chunk: dict) -> str:
    """Text that is embedded: the section title helps match short questions."""
    return f"{chunk['section']}. {chunk['text']}"


def make_embedder(model_name: str = DEFAULT_MODEL) -> Embedder:
    """MiniLM embedder returning L2-normalised float32 vectors (cosine = inner product)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def embed(texts: list[str]) -> np.ndarray:
        vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype="float32")

    return embed


def build_index(chunks: list[dict], embed: Embedder, index_dir: Path = DEFAULT_INDEX_DIR) -> int:
    import faiss

    vecs = np.ascontiguousarray(embed([chunk_to_embed_text(c) for c in chunks]), dtype="float32")
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_dir / "faiss.index"))
    (index_dir / "meta.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    return len(chunks)


def main() -> int:
    from src.retrieve import load_retrieval_config

    cfg = load_retrieval_config()
    chunks = load_chunks(cfg["chunks_path"])
    n = build_index(chunks, make_embedder(cfg["embedding_model"]), cfg["index_dir"])
    print(f"indexed {n} chunks -> {Path(cfg['index_dir'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())