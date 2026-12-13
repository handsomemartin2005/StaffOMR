from tools.rebuttal_metrics import kern_measure_onset_tokens


def test_polyphony_keeps_held_spine_clock():
    result=kern_measure_onset_tokens("**kern\t**kern\n=\t=\n4c\t2E\n4d\t.\n=\t=\n*-\t*-")
    assert result==["measure","onset:0","event:C0@4:1","event:E0@3:2","onset:1","event:D0@4:1"]


def test_split_and_join_preserve_notes_and_onsets():
    result=kern_measure_onset_tokens("**kern\n*^\n4c\t4e\n*v\t*v\n4d\n*-")
    assert result==["measure","onset:0","event:C0@4:1","event:E0@4:1","onset:1","event:D0@4:1"]


def test_malformed_spine_width_raises():
    import pytest
    with pytest.raises(ValueError,match="Spine width mismatch"):
        kern_measure_onset_tokens("**kern\t**kern\n4c")


def test_grace_does_not_advance_clock():
    assert kern_measure_onset_tokens("**kern\n16qdd\n4c\n=\n4d\n*-")==["measure","onset:0","event:C0@4:1","event:D0@5:0","measure","onset:0","event:D0@4:1"]
