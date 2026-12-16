"""Rule-based emergency filter (keywords + RapidFuzz) that runs before anything else.

A message is an emergency if it contains one of EMERGENCY_PHRASES, either as an
exact substring or as a fuzzy match (RapidFuzz partial_ratio >= threshold), and
the match is not negated ("he is not choking", "no seizure history"), or if a
two-part rule in COMBO_RULES fires ("hit his head ... throwing up").

Each match is logged at WARNING with the rule name and match kind only; the
message text is not logged.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from rapidfuzz import fuzz

logger = logging.getLogger(__name__)

EMERGENCY_MESSAGE = (
    "This may be an emergency. Call 911 or 143 (PH Red Cross) now "
    "and alert the school nurse."
)

# Phrases are written in normalised form: lowercase, no apostrophes
# ("can't" -> "cant"), single spaces. See normalize().
EMERGENCY_PHRASES: tuple[str, ...] = (
    "not breathing",
    "cant breathe",
    "trouble breathing",
    "choking",
    "choked",
    "stopped breathing",
    "unconscious",
    "passed out",
    "not responding",
    "seizure",
    "convulsing",
    "severe bleeding",
    "bleeding wont stop",
    "head injury with vomiting",
    "head injury with confusion",
    "hit head and passed out",
    "anaphylaxis",
    "throat swelling",
    "severe allergic reaction",
    "epipen",
    "chest pain",
    "broken bone sticking out",
    "poisoning",
    "swallowed chemicals",
    # School wording and slang
    "fainted",
    "blacked out",
    "collapsed",
    "turning blue",
    "lips are blue",
    "not waking up",
    "not waking",
    "wont wake up",
    "unresponsive",
    "heat stroke",
    "heatstroke",
    "cant wake him",
    "cant wake her",
    "having a fit",
    "shaking and not responding",
    "cant stop bleeding",
    "hit his head hard",
    "hit her head hard",
    "fell from the stairs and isnt moving",
    "fell from the monkey bars and isnt moving",
    "inhaler isnt working",
    "allergic and cant breathe",
    "ate peanuts and throat is swelling",
)

# Matched exactly only, never fuzzily: one letter away from a harmless phrase
# ("not waking (up)" vs "not walking (up the stairs)" after a sprain).
EXACT_ONLY = frozenset({"not waking", "not waking up"})

NEGATIONS = frozenset({"not", "no", "never", "isnt", "wasnt", "didnt"})

# Hedges cancel a match the same way a negation does ("I almost fainted"),
# except for choking and breathing, where a near miss still needs checking.
HEDGES = frozenset({"almost", "nearly"})
_HEDGE_EXEMPT = ("chok", "breath")

_HEAD_HITS = frozenset(
    f"{verb} {who} head"
    for verb in ("hit", "bumped", "banged", "hurt", "fell on")
    for who in ("his", "her", "my", "their", "the")
) | {"hit head", "head injury", "head hit"}

_VOMITING = frozenset({"vomiting", "vomited", "vomit", "throwing up", "threw up", "puking", "puked"})

# Red flags that need two parts anywhere in the message, each not negated:
# (rule name returned and logged, first-part terms, second-part terms).
# Terms are whole words in normalised form.
COMBO_RULES: tuple[tuple[str, frozenset[str], frozenset[str]], ...] = (
    (
        "head injury + vomiting",
        _HEAD_HITS,
        _VOMITING,
    ),
    (
        "head injury + confusion",
        _HEAD_HITS,
        frozenset({"confused", "confusion", "doesnt know where", "cant remember"}),
    ),
    (
        "headache + vomiting/dizziness/confusion",
        frozenset({"head hurts", "head is hurting", "head hurting", "headache", "head aches", "head pain"}),
        _VOMITING | {"dizzy", "confused", "confusion"},
    ),
    (
        "lip/throat swelling",
        frozenset({"throat", "tongue", "lips"}),
        frozenset({"swelling", "swollen", "closing up", "closing"}),
    ),
    (
        "bleeding won't stop",
        frozenset({"blood", "bleeding", "bleeds"}),
        frozenset({"wont stop", "cant stop", "not stopping", "everywhere"}),
    ),
    (
        "heavy bleeding",
        frozenset({"blood", "bleeding", "bleeds", "bleed"}),
        frozenset({"so much", "a lot", "lots", "heavy", "heavily", "gushing"}),
    ),
    (
        "choking + still coughing/can't talk",
        frozenset({"choked", "choking", "chokes"}),
        frozenset({"still coughing", "cant talk", "cant speak"}),
    ),
    (
        "swallowed cleaning product/chemical",
        frozenset({
            "swallowed", "swallow", "swallowing", "drank", "drink", "drinking", "drunk",
            "ate", "eaten", "ingested", "gulped", "sipped",
        }),
        frozenset({
            "bleach", "zonrox", "chemical", "chemicals", "detergent", "disinfectant",
            "cleaner", "cleaners", "cleaning liquid", "cleaning fluid", "cleaning solution",
            "cleaning product", "cleaning products", "cleaning stuff", "muriatic",
            "rubbing alcohol", "poison", "pesticide", "insecticide", "kerosene", "gasoline",
        }),
    ),
    (
        "chest + pain/injury/breathing",
        frozenset({"chest"}),
        frozenset({
            "pain", "painful", "pains", "hurt", "hurts", "hurting", "ache", "aches", "aching",
            "injury", "injured", "trouble breathing", "difficulty breathing", "hard to breathe",
            "short of breath", "shortness of breath", "tight", "tightness", "pressure",
        }),
    ),
)

# Words that make a phrase negative in itself. A phrase containing one of
# these ("not breathing", "cant breathe", "bleeding wont stop") is never negated.
_SELF_NEGATING = NEGATIONS | {"cant", "cannot", "wont", "doesnt", "dont", "arent", "isnt"}

# Split spellings joined back into the form used in EMERGENCY_PHRASES
# ("epi-pen" and "epi pen" -> "epipen"). Applied after punctuation is removed.
_COMPOUNDS = {"epi pen": "epipen"}

NEGATION_WINDOW = 3
DEFAULT_FUZZY_THRESHOLD = 85
_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def _load_threshold(path: Path = _CONFIG_PATH) -> int:
    """Read the fuzzy threshold from config.yaml if present, else use 85."""
    try:
        import yaml

        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except (OSError, ImportError, Exception):
        return DEFAULT_FUZZY_THRESHOLD
    value = (cfg.get("emergency") or {}).get("fuzzy_threshold", cfg.get("fuzzy_threshold"))
    try:
        return int(value) if value is not None else DEFAULT_FUZZY_THRESHOLD
    except (TypeError, ValueError):
        return DEFAULT_FUZZY_THRESHOLD


FUZZY_THRESHOLD = _load_threshold()


def normalize(text: str) -> str:
    """Lowercase, drop apostrophes, replace other punctuation with spaces, collapse whitespace."""
    text = text.lower().replace("’", "'").replace("‘", "'")
    text = text.replace("'", "")
    text = re.sub(r"\bcannot\b|\bcan not\b", "cant", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = " ".join(text.split())
    for split, joined in _COMPOUNDS.items():
        text = re.sub(r"\b" + split + r"\b", joined, text)
    return text


def _is_self_negating(phrase: str) -> bool:
    return any(tok in _SELF_NEGATING for tok in phrase.split())


def _is_negated(text: str, start: int, end: int, phrase: str) -> bool:
    """True if a negation or hedge word appears within NEGATION_WINDOW tokens before
    text[start:end], or inside the matched span itself (a fuzzy match can swallow
    the "no" in "no seizure")."""
    if _is_self_negating(phrase):
        return False
    blockers = NEGATIONS
    if not any(stem in phrase for stem in _HEDGE_EXEMPT):
        blockers = NEGATIONS | HEDGES
    before = text[:start].split()[-NEGATION_WINDOW:]
    inside = text[start:end].split()
    return any(tok in blockers for tok in before + inside)


def _exact_match(text: str, phrase: str) -> bool:
    """True if phrase occurs as whole words in text, at least once without negation."""
    for m in re.finditer(r"\b" + re.escape(phrase) + r"\b", text):
        if not _is_negated(text, m.start(), m.end(), phrase):
            return True
    return False


def _fuzzy_match(text: str, phrase: str, threshold: int) -> bool:
    """True if phrase fuzzily matches part of text (partial_ratio) and is not negated."""
    if len(text) < len(phrase):
        score = fuzz.ratio(phrase, text)
        return score >= threshold and not _is_negated(text, 0, len(text), phrase)
    align = fuzz.partial_ratio_alignment(phrase, text, score_cutoff=threshold)
    if align is None:
        return False
    # Widen the matched span to whole tokens before checking negation.
    start = text.rfind(" ", 0, align.dest_start) + 1
    end = text.find(" ", align.dest_end)
    end = len(text) if end == -1 else end
    if _is_self_negating(phrase):
        # "not breathing" must really contain a negation ("isnt breathing",
        # "cant breath"), or "...trouble breathing" would fuzzily match it.
        return any(tok in _SELF_NEGATING for tok in text[start:end].split())
    return not _is_negated(text, start, end, phrase)


def _combo_match(text: str, first: frozenset[str], second: frozenset[str]) -> bool:
    """True if a term from each set appears (whole words, not negated) anywhere in text."""
    return any(_exact_match(text, t) for t in first) and any(_exact_match(text, t) for t in second)


def is_emergency(text: str) -> tuple[bool, str | None]:
    """Return (True, matched_phrase) if the message looks like an emergency, else (False, None)."""
    norm = normalize(text)
    if not norm:
        return False, None
    # Two-part rules first: they are more specific, so their name is the better log entry.
    for name, first, second in COMBO_RULES:
        if _combo_match(norm, first, second):
            return _hit(name, "combo")
    for phrase in EMERGENCY_PHRASES:
        if _exact_match(norm, phrase):
            return _hit(phrase, "exact")
    for phrase in EMERGENCY_PHRASES:
        if phrase not in EXACT_ONLY and _fuzzy_match(norm, phrase, FUZZY_THRESHOLD):
            return _hit(phrase, "fuzzy")
    return False, None


def _hit(rule: str, kind: str) -> tuple[bool, str]:
    """Log the matched rule (not the message text) and return the positive result."""
    logger.warning("emergency match: rule=%r kind=%s", rule, kind)
    return True, rule
