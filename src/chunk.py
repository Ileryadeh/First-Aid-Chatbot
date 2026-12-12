"""Validate hand-written chunks (data/chunks/chunks.yaml) and write chunks.jsonl.

Usage:  python -m src.chunk            # validate, print a report, write JSONL if no errors
        python -m src.chunk --check    # validate only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from src.ingest import DOSE_RE

ROOT = Path(__file__).resolve().parent.parent
YAML_PATH = ROOT / "data" / "chunks" / "chunks.yaml"
JSONL_PATH = ROOT / "data" / "chunks" / "chunks.jsonl"

TOPICS = {
    "head_injuries", "sprains_fractures", "cuts_scrapes", "nosebleeds", "burns",
    "choking", "allergic_reactions", "asthma", "school_procedures",
}
REQUIRED = ("id", "topic", "section", "source", "url", "text")
MIN_WORDS, MAX_WORDS = 40, 130
# Words that make a chunk read like a description instead of steps.
BANNED = ("Poison Center", "tetanus")


def normalize(text: str) -> str:
    return " ".join(str(text).split())


def load(path: Path = YAML_PATH) -> list[dict]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    if not isinstance(data, list):
        raise ValueError("chunks.yaml must be a list of chunks")
    return data


def validate(chunks: list[dict]) -> tuple[list[str], list[str]]:
    """Return (errors, warnings)."""
    errors, warnings, seen = [], [], set()
    for i, c in enumerate(chunks, 1):
        cid = c.get("id", f"#{i}") if isinstance(c, dict) else f"#{i}"
        if not isinstance(c, dict):
            errors.append(f"{cid}: not a mapping")
            continue
        for key in REQUIRED:
            if not str(c.get(key, "")).strip():
                errors.append(f"{cid}: missing '{key}'")
        if c.get("id") in seen:
            errors.append(f"{cid}: duplicate id")
        seen.add(c.get("id"))
        if c.get("topic") and c["topic"] not in TOPICS:
            errors.append(f"{cid}: unknown topic '{c['topic']}'")
        text = normalize(c.get("text", ""))
        n = len(text.split())
        if n < MIN_WORDS:
            warnings.append(f"{cid}: only {n} words (aim for 60-120)")
        if n > MAX_WORDS:
            errors.append(f"{cid}: {n} words (max {MAX_WORDS})")
        for m in sorted({m.group(0).lower() for m in DOSE_RE.finditer(text)}):
            errors.append(f"{cid}: dose-like text {m!r}; remove it")
        for w in BANNED:
            if w.lower() in text.lower():
                errors.append(f"{cid}: contains {w!r}; remove it")
        if not str(c.get("url", "")).startswith(("http://", "https://")):
            errors.append(f"{cid}: url must start with http(s)://")
    return errors, warnings


def write_jsonl(chunks: list[dict], path: Path = JSONL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            row = {k: str(c[k]).strip() for k in REQUIRED}
            row["text"] = normalize(c["text"])
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="validate only")
    args = ap.parse_args(argv)
    if not YAML_PATH.exists():
        print(f"{YAML_PATH} not found")
        return 1
    chunks = load()
    errors, warnings = validate(chunks)
    counts: dict[str, int] = {}
    for c in chunks:
        counts[c.get("topic", "?")] = counts.get(c.get("topic", "?"), 0) + 1
    print(f"{len(chunks)} chunks")
    for t in sorted(TOPICS):
        print(f"  {t}: {counts.get(t, 0)}")
    for w in warnings:
        print("WARN ", w)
    for e in errors:
        print("ERROR", e)
    if errors:
        return 1
    if not args.check:
        write_jsonl(chunks)
        print(f"wrote {JSONL_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())