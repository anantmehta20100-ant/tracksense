import numpy as np
from helpers import rect

from tracksense.contact import ContactDetector, outline_gap

FPS = 30


def play(detector, positions, start=0):
    """Slide a fork (30 wide) next to a plate whose right edge is at x=300. Returns events."""
    began, ended = [], []
    for i, x in enumerate(positions):
        s, e = detector.step((start + i) / FPS, {"fork": ([rect(x, 100, 30, 200)], 0.9), "plate": ([rect(100, 100, 200, 200)], 0.9)}
                             if x is not None else {"plate": ([rect(100, 100, 200, 200)], 0.9)})
        began += s
        ended += e
    return began, ended


def test_gap_and_overlap():
    a = [rect(0, 0, 100, 100)]
    assert outline_gap(a, [rect(120, 0, 50, 50)])[0] == np.clip(outline_gap(a, [rect(120, 0, 50, 50)])[0], 16, 22)
    assert outline_gap(a, [rect(500, 0, 50, 50)])[0] == 40
    gap, depth = outline_gap(a, [rect(80, 0, 50, 50)])
    assert gap == 0 and 8 < depth < 14


def test_one_event_per_touch_with_true_start_time():
    d = ContactDetector()
    began, ended = play(d, [400] * 10 + [290] * 30 + [400] * 20)
    assert len(began) == 1 and len(ended) == 1
    assert abs(began[0][2] - 10 / FPS) < 0.05
    assert abs(ended[0][2] - 40 / FPS) < 0.05
    assert 0 < began[0][3] <= 1


def test_brief_brush_is_ignored():
    assert play(ContactDetector(), [400] * 5 + [290] * 3 + [400] * 20) == ([], [])


def test_near_miss_is_ignored():
    assert play(ContactDetector(), [312] * 60) == ([], [])


def test_flicker_does_not_split_a_contact():
    d = ContactDetector()
    began, ended = play(d, [290] * 15 + [320] * 3 + [290] * 15)
    assert len(began) == 1 and ended == []


def test_hidden_object_neither_starts_nor_ends_a_contact():
    d = ContactDetector()
    began, ended = play(d, [290] * 15 + [None] * 60)
    assert len(began) == 1 and ended == []
    began, ended = play(d, [290] * 15, start=75)
    assert began == [] and ended == []


def test_deeper_overlap_scores_higher():
    shallow = play(ContactDetector(), [299] * 20)[0][0][3]
    deep = play(ContactDetector(), [240] * 20)[0][0][3]
    assert deep > shallow


def test_thresholds_scale_with_frame_width():
    d = ContactDetector(size=(640, 360))
    for i in range(30):
        started, _ = d.step(i / FPS, {"a": ([rect(0, 0, 50, 50)], 0.9), "b": ([rect(58, 0, 50, 50)], 0.9)})
        assert started == []
