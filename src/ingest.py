"""Extract and clean text from the first-aid sources.

Reads the saved sources in data/raw/ and writes one cleaned .txt file per
(source, topic) to data/raw/clean/.

Why data/raw/clean/ and not data/chunks/: the cleaned text is still the
sources' own wording and data/raw/ is git-ignored. Only your own paraphrased
chunks (written from these files) go into data/chunks/ and into git.

Files expected in data/raw/ (rename yours to match, or edit the names below):
    vdh_first_aid_school_emergencies_2003.pdf   Virginia Dept. of Health flipchart
    prc_first_aid_cpr_manual_2014.pdf           Philippine Red Cross manual
    arc/<last-part-of-url>.html                 American Red Cross pages saved from the
                                                browser (Ctrl+S, "Webpage, HTML only") into
                                                the folder data/raw/arc/, e.g. arc/burns.html,
                                                arc/wounds.html (a hand-copied arc/burns.txt
                                                also works)

Run from the project root:
    python -m src.ingest              # extract everything that is present
    python -m src.ingest --source vdh # one source: vdh, prc or arc
    python -m src.ingest --list       # show what would be extracted

Page numbers below are PDF page numbers (1 = first page of the file).
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
ARC_DIR = RAW_DIR / "arc"
CLEAN_DIR = RAW_DIR / "clean"


# --------------------------------------------------------------------------
# What to extract
# --------------------------------------------------------------------------

@dataclass
class Part:
    """Some pages of a PDF, optionally cut between two headings.

    start / end are regular expressions matched against whole lines of the
    cleaned text (case-insensitive). The text is cut from the first line that
    matches `start`, and stops before the first later line that matches `end`.
    """

    pages: list[int]
    start: str | None = None
    end: str | None = None


@dataclass
class PdfSource:
    key: str
    label: str            # written at the top of each output file
    filename: str
    mode: str             # pypdf extraction mode: "plain" or "layout"
    topics: dict[str, list[Part]]
    noise: list[str] = field(default_factory=list)   # whole-line patterns to delete


VDH = PdfSource(
    key="vdh",
    label="Virginia Department of Health: First Aid Guide for School Emergencies (2003)",
    filename="vdh_first_aid_school_emergencies_2003.pdf",
    mode="layout",   # "plain" splits some words ("clothi ng"); "layout" does not
    noise=[
        r"Illustrations reproduced with permission.*",
        r"American Heart Association\.?",
    ],
    topics={
        "school_procedures": [Part([4, 5, 6])],
        "allergic_reactions": [Part([9, 10])],
        "asthma": [Part([12])],
        "cuts_scrapes": [
            Part([16], start=r"SEVERE BLEEDING FROM A WOUND"),
            Part([51], start=r"WOUNDS", end=r"POISONINGS"),
        ],
        "sprains_fractures": [
            Part([18, 19], start=r"BROKEN BONES"),
            Part([49], start=r"SPRAINS/STRAINS", end=r"VOMITING"),
        ],
        "burns": [Part([21, 22])],
        "head_injuries": [
            Part([38], start=r"HEAD INJURY"),
            Part([47], start=r"SPINAL INJURY", end=r"SPLINTERS"),
        ],
        "nosebleeds": [Part([43], start=r"NOSE BLEEDS", end=r"FOREIGN OBJECTS")],
        "choking": [Part([62], start=r"CHOKING - CONSCIOUS CHILD OR ADULT")],
    },
)

PRC = PdfSource(
    key="prc",
    label="Philippine Red Cross: First Aid and CPR Reference Manual, Instructor's Manual (2nd ed., 2014)",
    filename="prc_first_aid_cpr_manual_2014.pdf",
    mode="plain",
    noise=[
        r"CHAPTER \d+\s*[-–].*",
        r"Philippine Red Cross",
        r"First Aid (and (BLS-)?CPR )?Reference Manual",
    ],
    topics={
        "school_procedures": [
            Part([5], start=r"Legal Concerns", end=r"Duty to Act"),
            Part([9], start=r"Prevention and Protection", end=r"Safety and Security"),
            Part(list(range(15, 28))),
        ],
        "choking": [
            Part([48, 49, 50], start=r"Foreign-body Airway Obstructions", end=r"Asthma Attack"),
            Part([53, 54, 55, 56], start=r"Skill 4-1", end=r"Skill 4-3 Assisting with Asthma Inhaler"),
        ],
        "asthma": [
            Part([50, 51], start=r"Asthma Attack"),
            Part([56], start=r"Skill 4-3 Assisting with Asthma Inhaler"),
        ],
        "cuts_scrapes": [
            Part([59, 60], start=r"Bleeding", end=r"Shock"),
            Part([62], start=r"Skill 5-1 Control Bleeding", end=r"Skill 5-2"),
            Part([64, 65, 66], start=r"Wounds", end=r"Special Considerations"),
        ],
        "burns": [Part([68, 69, 70], start=r"Burns", end=r"Bandaging")],
        "head_injuries": [Part([97, 98, 99], start=r"Head injury", end=r"Head and Spine Immobilization")],
        "sprains_fractures": [
            Part([107, 108, 109]),
            Part([110], start=r"Skill 9-1 Applying a Sling and Binder", end=r"Skill 9-2"),
        ],
        "allergic_reactions": [Part([119, 120], start=r"Anaphylaxis", end=r"Fainting")],
    },
)

PDF_SOURCES = {s.key: s for s in (VDH, PRC)}

# American Red Cross: saved page name (data/raw/arc/<name>.html) -> topic
ARC_PAGES = {
    "wounds": "cuts_scrapes",
    "burns": "burns",
    "adult-child-choking": "choking",
    "allergic-reaction-anaphylaxis": "allergic_reactions",
    "asthma-attack": "asthma",
    "head-neck-spinal-injury": "head_injuries",
    "concussion": "head_injuries",
    "nosebleeds": "nosebleeds",
    "muscle-bone-joint-injury": "sprains_fractures",
    "fractures": "sprains_fractures",
}


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------

_PUA = re.compile(r"[-]")                       # private-use bullet glyphs
_BULLET_START = re.compile(r"^\s*(?:[♦◊•▪●–]|[-])\s*")
_SUBBULLET_START = re.compile(r"^\s*o\s+(?=\S)")            # PRC sub-bullets: "o text"
_STEP_START = re.compile(r"^\s*(?:\d+[.)]|-)\s")
_PAGE_NUMBER = re.compile(r"^\s*\d{1,3}\s*(?:\|\s*P\s*a\s*g\s*e)?\s*$")


def clean_page(text: str, noise: list[str]) -> str:
    """Clean one page: bullets, page numbers, headers, wrapped lines, spacing."""
    noise_res = [re.compile(rf"^\s*(?:{p})\s*$", re.I) for p in noise]
    lines: list[str] = []
    for raw in text.replace("\r", "").split("\n"):
        line = raw.replace(" ", " ").rstrip()
        if not line.strip():
            lines.append("")
            continue
        if _PAGE_NUMBER.match(line) or any(r.match(line) for r in noise_res):
            continue
        if _SUBBULLET_START.match(line):
            line = "    - " + _SUBBULLET_START.sub("", line)
        elif _BULLET_START.match(line):
            line = "- " + _BULLET_START.sub("", line)
        line = _PUA.sub("", line)
        line = re.sub(r"[ \t]+", " ", line).strip() if not line.startswith("    - ") else (
            "    - " + re.sub(r"[ \t]+", " ", line[6:]).strip()
        )
        line = re.sub(r"\s+([.,;:!?])", r"\1", line)         # "Center ." -> "Center."
        lines.append(line)

    # join wrapped lines: a line starting with a lowercase letter continues the previous one
    merged: list[str] = []
    for line in lines:
        if (
            merged
            and merged[-1]
            and line
            and (line[0].islower() or line[0] == "(")
            and not _STEP_START.match(line)
        ):
            merged[-1] = merged[-1] + " " + line
        else:
            merged.append(line)

    text = "\n".join(merged)
    text = re.sub(r"(?<=[a-z]),(?=[A-Za-z])", ", ", text)           # "electricity,or" -> "electricity, or"
    text = re.sub(r"(?<=[a-z]{3})\.(?=[A-Z][a-z])", ". ", text)     # "pain.Apply" -> "pain. Apply"
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def cut_section(text: str, start: str | None, end: str | None) -> tuple[str, list[str]]:
    """Keep text from the first line matching `start` to just before a later line matching `end`."""
    warnings: list[str] = []
    lines = text.split("\n")
    begin = 0
    # some PDFs lose spaces ("Preventionand Protection"), so a space in a pattern matches zero or more
    start = start.replace(" ", r"\s*") if start else start
    end = end.replace(" ", r"\s*") if end else end
    if start:
        sre = re.compile(rf"^\s*(?:{start})\s*:?\s*$|^\s*(?:{start})\b", re.I)
        for i, line in enumerate(lines):
            if sre.match(line):
                begin = i
                break
        else:
            warnings.append(f"start heading not found: {start!r} (kept the whole page text)")
    stop = len(lines)
    if end:
        ere = re.compile(rf"^\s*(?:{end})\s*:?\s*$|^\s*(?:{end})\b", re.I)
        for i in range(begin + 1, len(lines)):
            if ere.match(lines[i]):
                stop = i
                break
    return "\n".join(lines[begin:stop]).strip(), warnings


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------

def _page_text(reader, page_number: int, mode: str) -> str:
    page = reader.pages[page_number - 1]
    if mode == "layout":
        try:
            return page.extract_text(extraction_mode="layout") or ""
        except TypeError:       # older pypdf without extraction_mode
            pass
    return page.extract_text() or ""


def extract_pdf_topic(reader, source: PdfSource, parts: list[Part]) -> tuple[str, list[str]]:
    texts: list[str] = []
    warnings: list[str] = []
    for part in parts:
        bad = [p for p in part.pages if not 1 <= p <= len(reader.pages)]
        if bad:
            warnings.append(f"pages out of range: {bad} (file has {len(reader.pages)} pages)")
            continue
        joined = "\n".join(clean_page(_page_text(reader, p, source.mode), source.noise) for p in part.pages)
        joined = re.sub(r"\n{3,}", "\n\n", joined)
        section, warn = cut_section(joined, part.start, part.end)
        warnings += warn
        if not section.strip():
            warnings.append(f"pages {part.pages}: no text extracted (scanned page?)")
        texts.append(section)
    return "\n\n".join(t for t in texts if t), warnings


def extract_arc_html(path: Path) -> str:
    """Main text of a saved American Red Cross page."""
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        raise SystemExit("beautifulsoup4 is needed for the American Red Cross pages: pip install beautifulsoup4")
    html = path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "svg", "noscript", "button"]):
        tag.decompose()
    root = soup.find("main") or soup.body or soup
    text = root.get_text("\n")
    return clean_page(text, noise=[])


# --------------------------------------------------------------------------
# Checks and output
# --------------------------------------------------------------------------

DOSE_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ml|cc|tablets?|pills?|puffs?|units?|teaspoons?|tsp|tbsp|ounces?|oz)\b"
    r"|\bdos(?:e|es|age)\b|\bepipen\b|\bepinephrine\b|\baspirin\b|\bibuprofen\b|\bparacetamol\b|\bacetaminophen\b",
    re.I,
)
REVIEW_WORDS = ["Poison Center", "tetanus", "certified personnel", "CPR", "911", "ounce", "Fahrenheit"]


def check_text(text: str) -> list[str]:
    notes = []
    for m in sorted({m.group(0).lower() for m in DOSE_RE.finditer(text)}):
        notes.append(f"DOSE-LIKE: {m!r} (leave it out of chunks)")
    for w in REVIEW_WORDS:
        n = len(re.findall(re.escape(w), text, re.I))
        if n:
            notes.append(f"review: {w!r} x{n}")
    return notes


def write_output(source_key: str, label: str, topic: str, pages: str, text: str) -> Path:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    out = CLEAN_DIR / f"{source_key}_{topic}.txt"
    out.write_text(f"SOURCE: {label}\nPAGES: {pages}\n\n{text}\n", encoding="utf-8")
    return out


def run_pdf(source: PdfSource, only: str | None, list_only: bool) -> int:
    path = RAW_DIR / source.filename
    if list_only:
        for topic, parts in source.topics.items():
            pages = ", ".join(_fmt_pages(p.pages) for p in parts)
            print(f"  {source.key}_{topic}.txt  <- {source.filename} pages {pages}")
        return 0
    if not path.exists():
        print(f"[{source.key}] SKIPPED: {path.relative_to(ROOT)} not found")
        return 0
    try:
        from pypdf import PdfReader
    except ImportError:
        raise SystemExit("pypdf is needed for the PDF sources: pip install pypdf")
    reader = PdfReader(str(path))
    print(f"[{source.key}] {path.name}: {len(reader.pages)} pages")
    problems = 0
    for topic, parts in source.topics.items():
        if only and topic != only:
            continue
        text, warnings = extract_pdf_topic(reader, source, parts)
        pages = ", ".join(_fmt_pages(p.pages) for p in parts)
        out = write_output(source.key, source.label, topic, pages, text)
        print(f"  {out.name}: {len(text)} chars")
        for w in warnings:
            problems += 1
            print(f"    WARNING: {w}")
        for n in check_text(text):
            print(f"    {n}")
    return problems



ARC_START = "Learn Pet First Aid"                       # last item of the site menu
ARC_END = "Help Save Lives with an American Red Cross Class"  # start of the footer


def trim_arc_chrome(text: str) -> str:
    """Drop the Red Cross site menu, promo banners and footer; keep the article."""
    lines = text.splitlines()
    start = next((i + 1 for i, l in enumerate(lines) if l.strip() == ARC_START), 0)
    end = next((i for i, l in enumerate(lines) if l.strip() == ARC_END), len(lines))
    keep = [l for l in lines[start:end] if l.strip() != "Find a Class"]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(keep)).strip() + "\n"


def run_arc(only: str | None, list_only: bool) -> int:
    if list_only:
        for slug, topic in ARC_PAGES.items():
            print(f"  arc_{slug}.txt  <- data/raw/arc/{slug}.html")
        return 0
    problems = 0
    for slug, topic in ARC_PAGES.items():
        if only and topic != only:
            continue
        candidates = [ARC_DIR / f"{slug}{ext}" for ext in (".html", ".htm", ".txt")]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            print(f"[arc] SKIPPED: data/raw/arc/{slug}.html not found")
            continue
        if path.suffix == ".txt":      # page text copied by hand
            text = clean_page(path.read_text(encoding="utf-8", errors="ignore"), noise=[])
        else:
            text = extract_arc_html(path)
        text = trim_arc_chrome(text)
        out = write_output(f"arc_{slug}", f"American Red Cross: {slug}", topic, "web page", text)
        print(f"  {out.name}: {len(text)} chars  (topic: {topic})")
        if len(text) < 500:
            problems += 1
            print("    WARNING: very little text; the page may need to be saved after it finishes loading")
        for n in check_text(text):
            print(f"    {n}")
    return problems


def _fmt_pages(pages: list[int]) -> str:
    if len(pages) > 1 and pages == list(range(pages[0], pages[-1] + 1)):
        return f"{pages[0]}-{pages[-1]}"
    return ",".join(str(p) for p in pages)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract and clean text from the first-aid sources.")
    ap.add_argument("--source", choices=["vdh", "prc", "arc"], help="only this source")
    ap.add_argument("--topic", help="only this topic, e.g. burns")
    ap.add_argument("--list", action="store_true", help="show what would be extracted and exit")
    args = ap.parse_args(argv)

    problems = 0
    for key in ("vdh", "prc"):
        if args.source in (None, key):
            problems += run_pdf(PDF_SOURCES[key], args.topic, args.list)
    if args.source in (None, "arc"):
        problems += run_arc(args.topic, args.list)
    if not args.list:
        print(f"\nDone. Cleaned text is in {CLEAN_DIR.relative_to(ROOT)}. Warnings: {problems}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())