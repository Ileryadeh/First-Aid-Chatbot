"""Evaluate retrieval on data/eval/retrieval_eval.yaml.

Usage:  python -m src.eval_retrieval
Reports hit rate@k, MRR, and, for a sweep of thresholds, how many in-scope questions
would be answered and how many out-of-scope questions would be refused.
(pipeline.py answers when the best chunk score is >= the threshold.)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from src.retrieve import Retriever, load_retrieval_config

ROOT = Path(__file__).resolve().parent.parent
EVAL_PATH = ROOT / "data" / "eval" / "retrieval_eval.yaml"
THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]


def text_to_id(chunks_path: Path) -> dict[str, str]:
    rows = [json.loads(l) for l in Path(chunks_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return {r["text"]: r["id"] for r in rows}


def evaluate(retriever: Retriever, data: dict, ids_by_text: dict[str, str], k: int = 3, deep: int = 10) -> dict:
    hits, rr, in_scores, misses = 0, 0.0, [], []
    for item in data["in_scope"]:
        res = retriever.retrieve(item["q"], k=deep)
        ids = [ids_by_text.get(r["text"], "?") for r in res]
        expected = set(item["expected_ids"])
        in_scores.append(res[0]["score"] if res else 0.0)
        if expected & set(ids[:k]):
            hits += 1
        else:
            misses.append((item["q"], ids[:k], sorted(expected)))
        rank = next((i + 1 for i, x in enumerate(ids) if x in expected), None)
        rr += 1 / rank if rank else 0.0
    out_scores = []
    for q in data["out_of_scope"]:
        res = retriever.retrieve(q, k=1)
        out_scores.append(res[0]["score"] if res else 0.0)
    n = len(data["in_scope"])
    return {"n_in": n, "hit_rate": hits / n, "mrr": rr / n, "misses": misses,
            "in_scores": in_scores, "out_scores": out_scores, "out_questions": data["out_of_scope"]}


def sweep(in_scores: list[float], out_scores: list[float], thresholds=THRESHOLDS):
    rows = []
    for t in thresholds:
        answered = sum(s >= t for s in in_scores) / len(in_scores)
        refused = sum(s < t for s in out_scores) / len(out_scores)
        rows.append((t, answered, refused))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", type=int, default=3)
    args = ap.parse_args(argv)
    cfg = load_retrieval_config()
    data = yaml.safe_load(EVAL_PATH.read_text(encoding="utf-8"))
    r = Retriever(cfg["chunks_path"], cfg["index_dir"], model_name=cfg["embedding_model"])
    res = evaluate(r, data, text_to_id(cfg["chunks_path"]), k=args.k)
    print(f"in-scope questions: {res['n_in']}")
    print(f"hit rate@{args.k}: {res['hit_rate']:.2%}   (target >= 80%)")
    print(f"MRR: {res['mrr']:.3f}")
    if res["misses"]:
        print("\nMISSES (question | top results | expected):")
        for q, got, exp in res["misses"]:
            print(f"  {q}\n    got: {got}\n    expected: {exp}")
    print("\nOut-of-scope top scores:")
    for q, s in sorted(zip(res["out_questions"], res["out_scores"]), key=lambda x: -x[1]):
        print(f"  {s:.2f}  {q}")
    print("\nthreshold | in-scope answered | out-of-scope refused (target >= 90%)")
    for t, a, f in sweep(res["in_scores"], res["out_scores"]):
        print(f"  {t:.2f}    |  {a:6.1%}           |  {f:6.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())