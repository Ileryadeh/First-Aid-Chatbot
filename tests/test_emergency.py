"""Tests for the rule-based emergency filter."""

import pytest

from src.emergency import EMERGENCY_MESSAGE, is_emergency

EMERGENCY = [
    "My friend is not breathing!",
    "he can't breathe",
    "she cant breath after running",            # slang spelling, typo
    "my classmate is chokng on candy",          # typo
    "someone is choking in the canteen",
    "he's having trouble breathing",
    "a student is unconscious on the floor",
    "she passed out in PE",
    "he's not responding when we call him",
    "I think she is having a seizure",
    "he's convulsing on the ground",
    "there's severe bleeding from his arm",
    "the bleeding won't stop",
    "he hit his head and passed out",
    "she had a head injury with vomiting",
    "his throat swelling after eating peanuts",
    "severe alergic reaction to a bee sting",    # typo
    "where is the epi pen, she needs it",        # split word
    "teacher has chest pain",
    "my friend swallowed chemicals from the lab",
    # School wording
    "a student fainted during flag ceremony",
    "my classmate collapsed in PE",
    "he fell off the monkey bars and isn't moving",
    "she used her inhaler but still can't breathe",
    "he ate a peanut cookie and his throat is swelling",
    "kid hit his head on the stairs and is throwing up",
    "she's having a fit in the canteen",
    "there's blood everywhere in the lab and it won't stop",
    "he nearly choked and is still coughing",
    "my head hurts and I threw up",
    "she almost stopped breathing",
    "why is my knee bleeding so much",
    "there's a lot of blood from his arm",
    # Swallowed cleaning products / chemicals
    "A student swallowed cleaning liquid",
    "my classmate drank bleach by mistake",
    "a grade 2 pupil drank some zonrox from the janitor's closet",
    "he ate detergent powder",
    "she swallowed a chemical in the science lab",
    "he drank the floor cleaner",
    # Chest pain / injury / trouble breathing
    "A student has a chest injury and pain when breathing",
    "my chest hurts after the ball hit me",
    "he got hit in the chest and has trouble breathing",
    "the teacher says her chest feels tight",
    "his chest is aching after he fell",
    # Unresponsive / won't wake / heat stroke
    "he is unresponsive",
    "the student is unresponsive after falling off the bench",
    "he won't wake up",
    "she wont wake up after fainting",
    "she is shaking and won't wake up",
    "he is not waking",
    "a student has heat stroke after PE",
    "I think it's heatstroke, he's really hot and confused",
]

NOT_EMERGENCY = [
    "I scraped my knee on the playground",
    "I have a mild nosebleed",
    "he is not choking, he just coughed",
    "no seizure history in the family",
    "I got a small paper cut",
    "how do I treat a blister?",
    "my ankle hurts after basketball",
    "I have a bruise on my arm",
    "she isn't unconscious, just tired",
    "he never passed out",
    "a bee stung me but no allergic reaction",
    "my finger is a little swollen",
    "I bumped my head but I feel fine",
    "I have a muscle cramp in my leg",
    "how do I cool a small burn",
    "I feel hot after recess",
    "a mosquito bit me",
    "she wasn't having trouble breathing",
    "he didn't swallow anything",
    "what should be in a first aid kit?",
    # School wording
    "I almost fainted from the exam",
    "he scraped his knee in PE",
    "she has a small nosebleed in class",
    "he didn't hit his head, just his arm",
    # Near misses for the swallowed-chemical and chest rules
    "she drank some water after PE",
    "we used bleach to clean the floor",
    "he didn't swallow any bleach, he only smelled it",
    "my chest feels fine after the game",
    "he has no chest pain",
    # Near misses for unresponsive / not waking
    "he is responsive and talking now",
    "she isn't unresponsive, she answered me",
    "he woke up and feels fine",
    "he is not walking normally after a sprain",   # "not waking" is exact-only
    "a student is not walking after twisting her ankle",
    "he is not walking up the stairs after twisting his ankle",   # "not waking up" is exact-only
    "she got heat rash on her arms",
]


@pytest.mark.parametrize("text", EMERGENCY)
def test_emergency_detected(text):
    flagged, phrase = is_emergency(text)
    assert flagged, f"missed emergency: {text!r}"
    assert phrase is not None


@pytest.mark.parametrize("text", NOT_EMERGENCY)
def test_non_emergency_not_flagged(text):
    flagged, phrase = is_emergency(text)
    assert not flagged, f"false alarm on {text!r} (matched {phrase!r})"
    assert phrase is None


@pytest.mark.parametrize(
    "text, rule",
    [
        ("my lips are swollen from a bee sting", "lip/throat swelling"),
        ("he nearly choked and is still coughing", "choking + still coughing/can't talk"),
        ("my head hurts and I threw up", "headache + vomiting/dizziness/confusion"),
        ("he nearly choked on his food", "choked"),
        ("she almost stopped breathing", "stopped breathing"),
        ("A student swallowed cleaning liquid", "swallowed cleaning product/chemical"),
        ("my classmate drank bleach by mistake", "swallowed cleaning product/chemical"),
        ("A student has a chest injury and pain when breathing", "chest + pain/injury/breathing"),
        ("he got hit in the chest and has trouble breathing", "chest + pain/injury/breathing"),
        ("he is unresponsive", "unresponsive"),
        ("he won't wake up", "wont wake up"),
        ("he is not waking", "not waking"),
        ("a student has heat stroke after PE", "heat stroke"),
        ("heatstroke during PE", "heatstroke"),
    ],
)
def test_matched_rule_name(text, rule):
    assert is_emergency(text) == (True, rule)


def test_match_is_logged_with_rule_name(caplog):
    with caplog.at_level("WARNING", logger="src.emergency"):
        is_emergency("my lips are swollen from a bee sting")
    assert "rule='lip/throat swelling'" in caplog.text
    assert "bee sting" not in caplog.text  # message text is not logged


def test_message_text():
    assert EMERGENCY_MESSAGE == (
        "This may be an emergency. Call 911 or 143 (PH Red Cross) now "
        "and alert the school nurse."
    )
