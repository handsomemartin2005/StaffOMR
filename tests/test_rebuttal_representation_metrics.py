from fractions import Fraction
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rebuttal_metrics import edit_counts, kern_events, measure_onset_tokens
from tools.paper_evidence_metrics import Event, multiset_counts, musicxml_element_events


def score(pitches):
    notes = "".join(f"<note><pitch><step>{p}</step><octave>4</octave></pitch><duration>16</duration></note>" for p in pitches)
    return ET.fromstring(f'<score-partwise><part id="P1"><measure number="5"><attributes><divisions>16</divisions></attributes>{notes}</measure></part></score-partwise>')


def test_order_error_is_visible_without_changing_content_matching():
    gold, pred = score(["C", "D"]), score(["D", "C"])
    assert multiset_counts(musicxml_element_events(gold), musicxml_element_events(pred))["matches"] == 2
    assert edit_counts(measure_onset_tokens(gold), measure_onset_tokens(pred))["edit_cost"] > 0


def test_empty_prediction_retains_reference_structural_cost():
    tokens = measure_onset_tokens(score(["C", "D"]))
    result = edit_counts(tokens, [])
    assert result["edit_cost"] == result["gold_tokens"] == len(tokens)
    assert result["error_percent"] == 100


def test_ekern_separators_dots_and_repeated_events_are_preserved():
    events, skipped = kern_events("**ekern\n4@.@G@# 4@.@G@#\n8@r\n")
    assert events == [Event("G1@3", Fraction(3, 2)), Event("G1@3", Fraction(3, 2)), Event("R", Fraction(1, 2))]
    assert skipped == {}


def test_zero_time_grace_policy_matches_musicxml_and_retains_legacy_variant():
    text = "**kern\n16qcc\n4d\n*-"
    xml = ET.fromstring('<score-partwise><part id="P1"><measure number="1"><attributes><divisions>4</divisions></attributes><note><grace/><pitch><step>C</step><octave>5</octave></pitch><type>16th</type></note><note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration></note></measure></part></score-partwise>')
    harmonized, _ = kern_events(text, grace_zero=True)
    historical, _ = kern_events(text)
    assert harmonized == musicxml_element_events(xml)
    assert historical[0] == Event("C0@5", Fraction(1, 4))
    assert len(historical) == len(harmonized) == 2
