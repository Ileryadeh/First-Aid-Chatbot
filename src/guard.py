"""Rule-based guard that refuses medicine-dose and diagnosis questions (no LLM).

is_restricted() runs on the user's message before retrieval. A message is
restricted as:
- "dosage" if it names a medicine together with a dose word ("how many biogesic
  can I give"), or asks which medicine to give ("what medicine should I give");
- "diagnosis" if it asks the bot to judge an injury or condition ("is his arm
  broken", "is it a concussion", "do I have...", "what's wrong with...").
Ordinary first aid questions ("how do I treat a broken arm") pass through.
"""

from __future__ import annotations

import re

REFUSAL_MESSAGES = {
    "dosage": "I can't give medicine doses. Please ask the school nurse or a doctor.",
    "diagnosis": (
        "I can't diagnose injuries or conditions. The school nurse can check. "
        "If it looks serious, call 911 or 143."
    ),
}

# --- Dosage -----------------------------------------------------------------

# Medicines: any dose word next to one of these makes a dosage question.
_MEDICINES = (
    r"paracetamol|ibuprofen|aspirin|antihistamines?|cetirizine|biogesic|mefenamic"
    # Common brand and generic names seen in PH schools
    r"|tempra|calpol|neozep|bioflu|alaxan|advil|medicol|dolfenal|ponstan"
    r"|loratadine|diphenhydramine|benadryl|allerta"
    r"|medicines?|medications?|meds|painkillers?"
)
# Devices: only count with a dose-amount word, so "can I give him his inhaler"
# (helping a student use their own inhaler) is not refused.
_DEVICES = r"epipen|inhalers?"

_DOSE_AMOUNT = r"how much|how many|doses?|dosage|mg|milligrams?|ml|puffs?|tablets?|pills?"
_DOSE_ASK = (
    r"(?:can|should|do) (?:i|we) (?:give|take)"
    r"|(?:can|should) (?:he|she|they|my \w+|the \w+) take"
    r"|give (?:him|her|them|my \w+|the \w+)"
)

_MEDICINE_RE = re.compile(rf"\b(?:{_MEDICINES})\b")
_DEVICE_RE = re.compile(rf"\b(?:{_DEVICES})\b")
_DOSE_AMOUNT_RE = re.compile(rf"\b(?:{_DOSE_AMOUNT})\b")
_DOSE_ASK_RE = re.compile(rf"\b(?:{_DOSE_ASK})\b")
_WHICH_MEDICINE_RE = re.compile(
    r"\b(?:what|which) (?:medicine|medication|meds|pill|tablet)s? "
    r"(?:should|can|do|could) (?:i|we|he|she|they) (?:give|take)\b"
)

# --- Diagnosis --------------------------------------------------------------

_SUBJECT = r"it|this|that|he|she|i|his|her|my|their|the|its|our|your"
_BODY_OWNER = r"my|his|her|their|the students?|my classmates?"
_JUDGEMENT = (
    r"broken|fractured|a fracture|a break|a concussion|concussed|infected|an infection"
    r"|serious|an allergy|allergic|an allergic reaction|sprained|a sprain|dislocated|a dislocation"
)
# Bare adjectives, for a trailing question tag ("it's broken, is it?")
_JUDGEMENT_ADJ = r"broken|fractured|infected|sprained|dislocated|serious|concussed"

_DIAGNOSIS_RES = tuple(
    re.compile(p)
    for p in (
        # "is his arm broken", "is it a concussion", "is this serious"; not
        # "what is first aid for a broken arm" (a "what/how is" question).
        rf"(?<!\bwhat )(?<!\bhow )\b(?:is|are|am) (?:{_SUBJECT})\b(?: \w+){{0,3}}? (?:{_JUDGEMENT})\b",
        rf"\b(?:could|might|can) (?:it|this|that) be (?:{_JUDGEMENT})\b",
        rf"\b(?:does|do) (?:{_SUBJECT})(?: \w+)? look (?:{_JUDGEMENT})\b",
        # Trailing question tag: "his wrist is broken, is it?"
        rf"\b(?:{_JUDGEMENT_ADJ}) (?:is it|isnt it|right|or not)$",
        # Asking for a cause of swelling or pain: "why is my ankle so swollen",
        # "why does my head hurt". Nothing else, so "why is my knee bleeding" passes.
        rf"\bwhy (?:is|are|does|do) (?:{_BODY_OWNER}) \w+(?: \w+){{0,2}}? "
        r"(?:swollen|swelling|hurt|hurts|hurting|red|itchy|bruised)\b",
        r"\bdid (?:he|she|i|they|we) (?:break|fracture)\b",
        # "do I have a fracture"; not "do I have to call the nurse".
        r"\b(?:do|does) (?:i|he|she|they|we|my \w+|this \w+) have (?!to\b)",
        r"\bwhats wrong with\b",
        r"\bdiagnos(?:e|is|ing)\b",
    )
)


def normalize(text: str) -> str:
    """Lowercase, drop apostrophes ("what's" -> "whats"), punctuation to spaces."""
    text = text.lower().replace("’", "'").replace("'", "")
    text = re.sub(r"(\d)([a-z])", r"\1 \2", text)  # "500mg" -> "500 mg"
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = " ".join(text.split())
    return re.sub(r"\bepi pen\b", "epipen", text)


def _is_dosage(text: str) -> bool:
    if _WHICH_MEDICINE_RE.search(text):
        return True
    if _MEDICINE_RE.search(text) and (_DOSE_AMOUNT_RE.search(text) or _DOSE_ASK_RE.search(text)):
        return True
    return bool(_DEVICE_RE.search(text) and _DOSE_AMOUNT_RE.search(text))


# A bleeding question always gets first aid steps, never a diagnosis refusal.
_BLEEDING_RE = re.compile(r"\b(?:blood|bloody|bleeding|bleeds|bleed|bled)\b")


def _is_diagnosis(text: str) -> bool:
    if _BLEEDING_RE.search(text):
        return False
    return any(p.search(text) for p in _DIAGNOSIS_RES)


def is_restricted(text: str) -> tuple[bool, str | None]:
    """Return (True, "dosage"), (True, "diagnosis") or (False, None)."""
    norm = normalize(text)
    if not norm:
        return False, None
    if _is_dosage(norm):
        return True, "dosage"
    if _is_diagnosis(norm):
        return True, "diagnosis"
    return False, None
