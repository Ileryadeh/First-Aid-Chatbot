"""Tests for the cleaning helpers in src/ingest.py (no source files needed)."""

from src.ingest import DOSE_RE, check_text, clean_page, cut_section


def test_clean_page_removes_page_numbers_and_headers():
    raw = "20\nBURNS\n1. Call 911.\nCHAPTER 6 – Soft Tissue Injuries\nPhilippine Red Cross\n62| Pag e\n"
    out = clean_page(raw, noise=[r"CHAPTER \d+\s*[-–].*", r"Philippine Red Cross"])
    assert out == "BURNS\n1. Call 911."


def test_clean_page_joins_wrapped_lines_and_fixes_bullets():
    raw = "3. Brush it off before flushing with\nwater.\n♦ Skin is red\n(see CPR)."
    out = clean_page(raw, noise=[])
    assert "flushing with water." in out
    assert "- Skin is red (see CPR)." in out


def test_clean_page_spacing_fixes():
    out = clean_page("Call Poison Center .\nelectricity,or radiation", noise=[])
    assert "Center." in out
    assert "electricity, or radiation" in out


def test_cut_section_start_and_end_with_missing_space():
    text = "Intro\nPreventionand Protection\nWash hands.\nSafety and Security\nOther"
    out, warnings = cut_section(text, "Prevention and Protection", "Safety and Security")
    assert out == "Preventionand Protection\nWash hands."
    assert warnings == []


def test_cut_section_warns_when_heading_missing():
    out, warnings = cut_section("a\nb", "Burns", None)
    assert out == "a\nb"
    assert warnings


def test_dose_scan_flags_amounts_but_not_durations():
    assert DOSE_RE.search("give 2 tablets")
    assert not DOSE_RE.search("cool the burn for 10-15 minutes")
    assert any("DOSE-LIKE" in n for n in check_text("assist with the epinephrine auto-injector"))