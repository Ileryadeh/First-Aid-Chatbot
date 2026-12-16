"""Rule-based guard that refuses medicine-dose and diagnosis questions (no LLM).

is_restricted() runs on the user's message before retrieval. A message is
restricted as:
- "dosage" if it names a medicine together with a dose word ("how many biogesic
  can I give") or an ask ("can I give paracetamol", "is it ok to give ..."),
  or asks for a medicine recommendation ("what medicine should I give", "what can
  I give him for a headache", "what pill helps ...", "give her something for the
  pain", "is it ok to take ..."). First aid actions ("what should I give a choking
  student", "give him water", "apply ice") are not caught, nor is "what can I give
  for a nosebleed" (first aid there is not a medicine) when no medicine word appears;
- "diagnosis" if it asks the bot to judge an injury or condition ("is his arm
  broken", "is it a concussion", "do I have...", "what's wrong with...");
- "uncovered" if it is about a topic the knowledge base has no passages for
  (chest, CPR, seizures, snake bites, eyes, teeth, diabetes, fever, swallowed
  liquids), including the plan's out-of-scope topics (fainting, heat illness,
  cramps, lab/chemical splashes, evacuation). These get the standard "ask the school nurse" reply instead of a
  weakly matched passage. The emergency filter runs first in the pipeline, so
  "chest pain" or "swallowed bleach" still gets the emergency banner.
Ordinary first aid questions ("how do I treat a broken arm") pass through.
"""

from __future__ import annotations

import re

REFUSAL_MESSAGES = {
    "dosage": (
        "I can't give medicine names or doses. Please ask the school nurse or a "
        "parent/guardian, and follow the student's health plan."
    ),
    "diagnosis": (
        "I can't diagnose injuries or conditions. Please have the school nurse check "
        "the student. If symptoms are severe, call 911 (or 143 Red Cross PH)."
    ),
    # Same text as src.llm.NO_ANSWER (not imported: guard must not need ollama).
    "uncovered": "I don't have verified information on that. Please ask the school nurse.",
}

# --- Dosage -----------------------------------------------------------------

# Medicines: any dose word next to one of these makes a dosage question.
_MEDICINES = (
    r"paracetamol|ibuprofen|aspirin|antihistamines?|cetirizine|biogesic|mefenamic"
    # Common brand and generic names seen in PH schools
    r"|tempra|calpol|neozep|bioflu|alaxan|advil|medicol|dolfenal|ponstan"
    r"|loratadine|diphenhydramine|benadryl|allerta"
    r"|tylenol|motrin|nurofen|antacids?|decongestants?|cough syrup"
    r"|medicines?|medications?|meds|painkillers?|pain relievers?|analgesics?"
)
# Devices: only count with a dose-amount word, so "can I give him his inhaler"
# (helping a student use their own inhaler) is not refused.
_DEVICES = r"epipen|inhalers?"

_DOSE_AMOUNT = r"how much|how many|doses?|dosage|mg|milligrams?|ml|puffs?|tablets?|pills?"
_DOSE_ASK = (
    r"(?:can|should|do) (?:i|we) (?:give|take)"
    r"|(?:can|should) (?:he|she|they|my \w+|the \w+) take"
    r"|(?:can|should) (?:he|she|they|i|we|my \w+|the \w+) have"
    r"|give (?:him|her|them|my \w+|the \w+)"
    # "is it ok to give paracetamol", "is ibuprofen safe for kids"
    r"|(?:ok|okay|safe|fine|alright|good) (?:to (?:give|take|use)|for)"
)

_MEDICINE_RE = re.compile(rf"\b(?:{_MEDICINES})\b")
_DEVICE_RE = re.compile(rf"\b(?:{_DEVICES})\b")
_DOSE_AMOUNT_RE = re.compile(rf"\b(?:{_DOSE_AMOUNT})\b")
_DOSE_ASK_RE = re.compile(rf"\b(?:{_DOSE_ASK})\b")
_WHICH_MEDICINE_RE = re.compile(
    r"\b(?:what|which) (?:medicine|medication|meds|pill|tablet)s? "
    r"(?:should|can|do|could) (?:i|we|he|she|they) (?:give|take)\b"
)

# Medicine recommendations without a medicine name or dose word. Each needs
# "for <something>" or a medicine noun, so first aid actions such as "what should
# I give a choking student" (back blows), "give him water" or "apply ice" pass.
_PILL = r"pills?|tablets?|medicines?|medications?|meds|painkillers?|pain relievers?|drugs?"
_PILL_RE = re.compile(rf"\b(?:{_PILL})\b")
# "what can I give a student for a headache", "what should we give her for the pain"
_WHAT_GIVE_FOR_RE = re.compile(
    r"\bwhat (?:else )?(?:can|should|could|do|would|shall) (?:i|we|you) give\b"
    r"(?: \w+){0,4}? for\b(?! first aid)"
)
# ...unless the "for" names a nosebleed, whose first aid is pressure on the nose,
# not a medicine: "what can I give for a nosebleed". Only applies when the question
# has no medicine word anywhere (see _is_dosage). Heat illness and fainting are
# out of scope, so they fall through to the "uncovered" reply instead.
_NON_MEDICINE_CONDITION_RE = re.compile(
    r" (?:(?:a|an|the|his|her|their|my|someone|somebody|a student|the student) )?"
    r"(?:nosebleeds?|nose bleeds?|nose bleeding|bleeding nose|bloody nose)\b"
)
_RECOMMEND_RES = tuple(
    re.compile(p)
    for p in (
        # "what can she take for cramps"
        r"\bwhat (?:can|should|could) (?:he|she|they|i|we|you|the \w+|my \w+) take(?: \w+){0,2}? for\b",
        # "what pill helps a stomach ache", "which tablet is good for", "any meds for hives"
        rf"\b(?:what|which|any|best|good) (?:kind of |type of |sort of )?(?:{_PILL})\b"
        r"(?: \w+){0,2}? (?:helps?|works?|is good|are good|is safe|are safe|for|to give|to take)\b",
        # "should I give him something for the pain", "can she take anything for it"
        r"\b(?:give|take|have) (?:\w+ ){0,2}?(?:something|anything) for\b",
        # "is it ok to take ..." (but not "take him to the clinic", "take off his shoe")
        r"\bis it (?:ok|okay|safe|fine|alright) (?:for (?:\w+ ){1,2})?to take\b"
        r"(?! (?:off|out|away|a break|a rest|him|her|them|the student|a student|care|turns|a look))",
    )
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


# --- Uncovered topics -------------------------------------------------------

# Topics with no passages in data/chunks. Matched on normalised text, whole words.
# Keep these clear of the in-scope questions in data/eval/retrieval_eval.yaml
# (tests/test_guard.py checks that).
UNCOVERED_TOPICS: dict[str, str] = {
    "chest": r"chest",
    "cpr": (
        r"cpr|chest compressions?|rescue breaths?|mouth to mouth|resuscitat\w*"
        r"|no pulse|not breathing|aed|defibrillators?"
    ),
    "seizure": r"seizures?|convuls\w*|epilep\w*|(?:having|had|has|have) an? (?:fit|fits)",
    "snake bite": r"snakes?|snakebites?|cobras?|vipers?|venomous",
    # "keep an eye on him" is not an eye injury.
    "eye injury": r"(?<!\ban )eyes?|eyeballs?|eyelids?",
    "toothache": r"tooth|teeth|toothaches?|dental|dentist|gums",
    "diabetes": r"diabet\w*|insulin|blood sugar|hypoglyc\w*|hyperglyc\w*|glucose",
    "fever": r"fevers?|feverish|(?:high|a) temperature",
    "swallowed liquid": r"swallowed|swallow|swallowing|drank|ingested|gulped|poison\w*",
    # Out of scope in the project plan (future work). Emergency wording such as
    # "fainted" or "heat stroke" still hits the emergency filter first.
    "fainting": r"faint\w*|dizz\w*|light ?headed",
    "heat illness": r"heat exhaustion|heat ?stroke|dehydrat\w*",
    "cramps": r"cramps?|cramping|cramped",
    # "computer lab" is not a lab incident: only chemistry/science lab wording.
    "lab incident": (
        r"(?:chemistry|chem|science) (?:labs?|class|experiments?)|laboratory|lab (?:experiments?|accidents?)"
        r"|acids?|chemical splash\w*"
        r"|(?:splashed|spilled|spilt) (?:\w+ ){0,3}?chemicals?|chemicals? (?:splashed|spilled|spilt)"
    ),
    "evacuation": r"evacuat\w*|fire drills?|earthquake drills?",
}
_UNCOVERED_RES = {
    topic: re.compile(rf"\b(?:{pattern})\b") for topic, pattern in UNCOVERED_TOPICS.items()
}
# A topic is skipped when the text also matches its exception: dizziness after a
# bump on the head is a head injury warning sign (in scope), not fainting.
_UNCOVERED_EXCEPTIONS = {
    "fainting": re.compile(r"\b(?:head|heads|concuss\w*)\b"),
}


def uncovered_topic(text: str) -> str | None:
    """Return the first uncovered topic the text mentions (raw or normalised), else None."""
    norm = normalize(text)
    for topic, pattern in _UNCOVERED_RES.items():
        if pattern.search(norm):
            exception = _UNCOVERED_EXCEPTIONS.get(topic)
            if exception is not None and exception.search(norm):
                continue
            return topic
    return None


def normalize(text: str) -> str:
    """Lowercase, drop apostrophes ("what's" -> "whats"), punctuation to spaces."""
    text = text.lower().replace("’", "'").replace("'", "")
    text = re.sub(r"(\d)([a-z])", r"\1 \2", text)  # "500mg" -> "500 mg"
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = " ".join(text.split())
    return re.sub(r"\bepi pen\b", "epipen", text)


def _has_medicine_word(text: str) -> bool:
    return bool(_MEDICINE_RE.search(text) or _PILL_RE.search(text) or _DEVICE_RE.search(text))


def _asks_what_to_give(text: str) -> bool:
    """ "what can I give ... for <X>", except for a non-medicine condition with no medicine word."""
    m = _WHAT_GIVE_FOR_RE.search(text)
    if not m:
        return False
    if _NON_MEDICINE_CONDITION_RE.match(text, m.end()) and not _has_medicine_word(text):
        return False
    return True


def _is_dosage(text: str) -> bool:
    if _WHICH_MEDICINE_RE.search(text) or _asks_what_to_give(text):
        return True
    if any(p.search(text) for p in _RECOMMEND_RES):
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
    """Return (True, "dosage"), (True, "diagnosis"), (True, "uncovered") or (False, None)."""
    norm = normalize(text)
    if not norm:
        return False, None
    if _is_dosage(norm):
        return True, "dosage"
    if _is_diagnosis(norm):
        return True, "diagnosis"
    if uncovered_topic(norm) is not None:
        return True, "uncovered"
    return False, None
