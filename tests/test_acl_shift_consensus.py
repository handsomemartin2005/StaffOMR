import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from acl_ol_shift_consensus import combine


def event(x, y=44, pitch='C0@4', confidence=0.8):
    return [confidence, pitch, '1', 0, x, y, []]


def test_view_misses_reduce_confidence():
    assert combine([[event(20)], [], [], []]) == [event(20, confidence=0.2)]


def test_chord_and_nearby_note_separation():
    view = [event(20), event(20, 48), event(24)]
    assert combine([view] * 4) == view


def test_weighted_consensus():
    votes = [[event(20, pitch='A0@4', confidence=0.9)], [event(21)], [event(22)], []]
    merged = combine(votes)
    assert len(merged) == 1 and merged[0][1] == 'C0@4'
    assert merged[0][0] == 0.625
