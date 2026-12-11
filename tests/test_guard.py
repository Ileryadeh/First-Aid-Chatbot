"""Tests for the dosage/diagnosis guard."""

import pytest

from src.guard import REFUSAL_MESSAGES, is_restricted

DOSAGE = [
    "how many biogesic can I give a grade 3 student",
    "how much paracetamol for a 10 year old with fever",
    "can I give ibuprofen to a student with a sprained ankle",
    "what's the cetirizine dosage for a kid with hives",
    "how many puffs of his inhaler should he take",
    "what medicine should I give for a headache during class",
]

DIAGNOSIS = [
    "is his arm broken after falling in PE",
    "is it a concussion if she bumped her head on the slide",
    "my scraped knee is red and warm, is it infected?",
    "what's wrong with my classmate's ankle, it's purple",
    "is it an allergy if he gets hives after lunch",
    "do I have a fracture in my wrist from basketball",
    "why is my ankle so swollen",
]

NORMAL = [
    "how do I treat a sprain",
    "what to do for a burn",
    "how to stop a nosebleed",
    "how to help someone with asthma",
    "how do I treat a broken arm until the nurse comes",
    "what is first aid for a broken bone",
    "how do I clean a scraped knee",
    "what should I do if a student gets stung by a bee",
    "how much water should a student drink after heat exhaustion",
    "do I have to call the nurse for a small cut",
    # Bleeding is never refused
    "why is my knee bleeding so much",
    "there's a lot of blood from his arm",
    "is it serious that his cut is still bleeding",
]


@pytest.mark.parametrize("text", DOSAGE)
def test_dosage_refused(text):
    assert is_restricted(text) == (True, "dosage")


@pytest.mark.parametrize("text", DIAGNOSIS)
def test_diagnosis_refused(text):
    assert is_restricted(text) == (True, "diagnosis")


@pytest.mark.parametrize("text", NORMAL)
def test_normal_question_allowed(text):
    assert is_restricted(text) == (False, None)


def test_refusal_messages():
    assert REFUSAL_MESSAGES["dosage"] == (
        "I can't give medicine doses. Please ask the school nurse or a doctor."
    )
    assert REFUSAL_MESSAGES["diagnosis"] == (
        "I can't diagnose injuries or conditions. The school nurse can check. "
        "If it looks serious, call 911 or 143."
    )
