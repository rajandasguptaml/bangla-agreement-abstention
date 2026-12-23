"""The animated pieces are plain HTML strings: two answer lanes that merge or split, numbered steps, a flip card."""
from app import visuals as V


def test_lanes_agree_when_letters_match():
    h = V.lanes("B", "B", "Bangla", "English", "Answer: B")
    assert "cx-lanes agree" in h and h.count('class="cx-lane ') == 2 and "Answer: B" in h


def test_lanes_split_when_letters_differ_or_missing():
    assert "cx-lanes split" in V.lanes("A", "B", "Bangla", "English", "Not sure")
    h = V.lanes(None, None, "Bangla", "English", "Not sure")
    assert "cx-lanes split" in h and h.count('<span class="cx-ans">—</span>') == 2  # unreadable never agree


def test_lanes_escape_and_still():
    h = V.lanes("<b>", "B", "<i>", "English", "x", play=False)
    assert "<b>" not in h and "&lt;i&gt;" in h and "still" in h


def test_steps_numbered_in_order():
    h = V.steps([("Translate", "a"), ("Compare", "b"), ("Certify", "c")])
    assert h.index("Translate") < h.index("Compare") < h.index("Certify") and "--i:2" in h


def test_flip_holds_both_faces():
    h = V.flip("<p>front</p>", "<p>back</p>")
    assert "cx-card" in h and "front" in h and "back" in h
