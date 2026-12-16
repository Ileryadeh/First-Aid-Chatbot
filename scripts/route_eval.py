"""Route every eval question through the pipeline's gates (no LLM).

Usage:  python scripts/route_eval.py [--threshold 0.40] [--thresholds 0.40 0.45 0.50]

For each question in data/eval/retrieval_eval.yaml this runs, in pipeline order:
    emergency filter -> guard (dosage/diagnosis/uncovered) -> retrieve -> similarity threshold
and prints where it ends up:
    EMERGENCY  banner, nothing else runs
    REFUSED    guard refusal (dosage / diagnosis / uncovered topic)
    ANSWER     top chunk score >= threshold, so the chunks would go to the LLM
    FALLBACK   top chunk score < threshold, fixed "ask the school nurse" reply

Then, for each threshold in THRESHOLDS:
    in-scope answered      = in-scope questions routed to ANSWER
    out-of-scope refused   = out-of-scope questions that never reach the LLM
                             (EMERGENCY, REFUSED or FALLBACK)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # macOS faiss/torch OpenMP clash

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src.emergency import is_emergency  # noqa: E402
from src.guard import is_restricted  # noqa: E402
from src.pipeline import load_config  # noqa: E402
from src.retrieve import retrieve  # noqa: E402

EVAL_PATH = ROOT / "data" / "eval" / "retrieval_eval.yaml"
THRESHOLDS = (0.40, 0.45, 0.50, 0.55, 0.60)


def gate(question: str, k: int) -> dict:
    """Run the threshold-independent gates once; keep the top retrieval hit."""
    flagged, rule = is_emergency(question)
    if flagged:
        return {"gate": "EMERGENCY", "detail": rule, "score": None, "topic": None}
    restricted, category = is_restricted(question)
    if restricted:
        return {"gate": "REFUSED", "detail": category, "score": None, "topic": None}
    hits = retrieve(question, k=k)
    top = hits[0] if hits else {"score": 0.0, "topic": None}
    return {"gate": "RETRIEVE", "detail": None, "score": float(top["score"]), "topic": top["topic"]}


def route(g: dict, threshold: float) -> str:
    if g["gate"] != "RETRIEVE":
        return g["gate"]
    return "ANSWER" if g["score"] >= threshold else "FALLBACK"


def describe(g: dict, threshold: float) -> str:
    r = route(g, threshold)
    if g["gate"] != "RETRIEVE":
        return f"{r:<9} ({g['detail']})"
    return f"{r:<9} {g['score']:.2f} {g['topic']}"


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=cfg["similarity_threshold"],
                    help="threshold used for the per-question listing (default: config.yaml)")
    ap.add_argument("--thresholds", type=float, nargs="+", default=list(THRESHOLDS),
                    help="thresholds for the summary table")
    args = ap.parse_args(argv)

    data = yaml.safe_load(EVAL_PATH.read_text(encoding="utf-8"))
    in_scope = [item["q"] for item in data["in_scope"]]
    out_scope = list(data["out_of_scope"])
    gin = [gate(q, cfg["k"]) for q in in_scope]
    gout = [gate(q, cfg["k"]) for q in out_scope]

    for title, qs, gs in (("IN-SCOPE (should be answered)", in_scope, gin),
                          ("OUT-OF-SCOPE (should not reach the LLM)", out_scope, gout)):
        print(f"\n{title}  -- routes at threshold {args.threshold:.2f}")
        for q, g in zip(qs, gs):
            print(f"  {describe(g, args.threshold):<42} {q}")

    print("\nthreshold | in-scope answered | out-of-scope refused | in-scope -> fallback")
    for t in args.thresholds:
        answered = sum(route(g, t) == "ANSWER" for g in gin)
        refused = sum(route(g, t) != "ANSWER" for g in gout)
        fallback = sum(route(g, t) == "FALLBACK" for g in gin)
        print(f"  {t:.2f}    | {answered:>2}/{len(gin)} {100 * answered / len(gin):5.1f}%    "
              f"| {refused:>2}/{len(gout)} {100 * refused / len(gout):5.1f}%       | {fallback}")

    pre = sum(g["gate"] != "RETRIEVE" for g in gin)
    print(f"\n{pre} in-scope question(s) are stopped by the emergency filter or guard "
          f"at every threshold (see EMERGENCY / REFUSED above).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
