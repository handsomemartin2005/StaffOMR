from fractions import Fraction

from tools.export_v2_1_semantics import semantic_to_musicxml
from tools.paper_evidence_metrics import Event, musicxml_element_events


def test_crop_starting_after_measure_one_preserves_quarter_duration():
    semantics = {
        "divisions": 16,
        "parts": [{"id": "P1", "clef_type": "treble", "measures": [
            {"number": 2, "events": [{"id": "a", "type": "note", "x": 10,
                "pitch": {"step": "C", "octave": 4}, "duration_units": 16, "duration_hint": "quarter"}]},
            {"number": 3, "events": [{"id": "b", "type": "rest", "duration_units": 8, "duration_hint": "eighth"}]},
        ]}],
    }
    root = semantic_to_musicxml(semantics).getroot()
    assert root.findtext("part/measure/attributes/divisions") == "16"
    assert musicxml_element_events(root) == [Event("C0@4", Fraction(1)), Event("R", Fraction(1, 2))]


def test_declared_timebase_is_written_independently_for_each_part():
    semantics = {"divisions": 24, "parts": [
        {"id": pid, "clef_type": "bass", "measures": [{"number": start,
            "events": [{"id": pid, "type": "rest", "duration_units": 12, "duration_hint": "eighth"}]}]}
        for pid, start in [("P1", 0), ("P2", 7)]
    ]}
    root = semantic_to_musicxml(semantics).getroot()
    assert [p.findtext("measure/attributes/divisions") for p in root.findall("part")] == ["24", "24"]
    assert musicxml_element_events(root) == [Event("R", Fraction(1, 2))] * 2
