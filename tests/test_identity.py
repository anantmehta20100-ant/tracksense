import numpy as np
from helpers import det, fork, hand, plate

from tracksense.identity import IdentityConfig, IdentityTracker


def run(frames, config=None, tracker=None, start=0):
    tracker = tracker or IdentityTracker(config=config)
    flags = []
    for i, dets in enumerate(frames):
        flags += tracker.step((start + i) / 30, dets)
    return tracker, flags


def at(tracker, x):
    return min(tracker.visible(), key=lambda t: abs(t.det.box[0] - x)).id


def slide(n=12):
    """A hand coming up from below the frame."""
    return [720 - i * 40 for i in range(n)]


def test_new_objects_get_numbered_ids():
    t, flags = run([[fork(300), fork(500), plate(800)]] * 10)
    assert sorted(o.id for o in t.visible()) == ["fork-1", "fork-2", "plate-1"]
    assert flags == []


def test_flicker_is_not_an_object():
    t, _ = run([[fork(300)]] * 2 + [[]] * 10)
    assert t.tracks == {}


def test_id_survives_missed_detections():
    t, flags = run([[fork(300)]] * 10 + [[]] * 40 + [[fork(302)]] * 10)
    assert [o.id for o in t.visible()] == ["fork-1"] and flags == []


def test_one_covered_fork_keeps_its_id():
    t, flags = run([[fork(300), fork(500)]] * 10)
    left, right = at(t, 300), at(t, 500)
    t, flags = run([[fork(500), hand(245)]] * 60 + [[fork(300), fork(500)]] * 15, tracker=t, start=10)
    assert (at(t, 300), at(t, 500)) == (left, right)
    assert flags == []


def test_one_covered_fork_moved_by_the_hand_keeps_its_id():
    t, _ = run([[fork(300), fork(700)]] * 10)
    left = at(t, 300)
    moving = [[fork(700), hand(245 + i * 5)] for i in range(40)]
    t, flags = run([[fork(700), hand(245)]] * 10 + moving + [[fork(500), fork(700)]] * 15, tracker=t, start=10)
    assert at(t, 500) == left and flags == []


def test_two_covered_identical_forks_become_uncertain():
    t, _ = run([[fork(300), fork(370)]] * 10)
    t, flags = run([[hand(270, w=170)]] * 40 + [[fork(300), fork(370)]] * 15, tracker=t, start=10)
    assert flags == [["fork-1", "fork-2"]]
    assert sorted(o.id for o in t.visible()) == ["fork-1", "fork-2"]


def test_two_covered_objects_of_different_kinds_are_told_apart():
    t, _ = run([[fork(300), det("spoon", 370, 300, 30, 200)]] * 10)
    t, flags = run([[hand(270, w=170)]] * 40 + [[fork(370), det("spoon", 300, 300, 30, 200)]] * 15, tracker=t, start=10)
    assert flags == []
    assert at(t, 370) == "fork-1" and at(t, 300) == "spoon-1"


def test_appearance_can_settle_different_looking_forks():
    a, b = np.eye(8)[0], np.eye(8)[1]
    before = [[fork(300, look=a), fork(370, look=b)]] * 10
    after = [[fork(300, look=b), fork(370, look=a)]] * 15
    t, _ = run(before, IdentityConfig(use_look=True))
    t, flags = run([[hand(270, w=170)]] * 40 + after, tracker=t, start=10)
    assert flags == [] and at(t, 370) == "fork-1"


def test_unexplained_new_fork_is_flagged_with_the_missing_one():
    t, _ = run([[fork(100)]] * 10 + [[]] * 40)
    t, flags = run([[fork(900)]] * 10, tracker=t, start=50)
    assert flags == [["fork-1", "fork-2"]]


def test_hand_never_takes_over_an_object():
    t, _ = run([[fork(300)]] * 10 + [[hand(245)]] * 60)
    assert all(o.cls == "fork" for o in t.tracks.values())
    assert t.visible() == []


def test_visible_fork_carried_quickly_by_a_hand_keeps_its_id():
    t, _ = run([[fork(100, 200)]] * 10)
    carry = [[fork(100 + i * 28, 200), hand(45 + i * 28, 370)] for i in range(30)]
    t, flags = run(carry + [[fork(912, 200)]] * 10, tracker=t, start=10)
    assert [o.id for o in t.tracks.values()] == ["fork-1"] and flags == []


def test_detector_dropout_while_carried_keeps_its_id():
    t, _ = run([[fork(100, 200)]] * 10)
    carry = [[hand(45 + i * 20, 370)] for i in range(30)]
    t, flags = run(carry + [[fork(680, 200), hand(625, 370)]] * 20, tracker=t, start=10)
    assert [o.id for o in t.visible()] == ["fork-1"] and flags == []


def test_fragment_seen_during_the_reveal_does_not_create_a_ghost():
    t, _ = run([[fork(300), fork(370)]] * 10)
    cover = [hand(270, w=170)]
    reveal = [[*cover, det("fork", 385, 420, 15, 60)]] * 4 + [cover] * 2
    t, flags = run([cover] * 40 + reveal + [[fork(300), fork(370)]] * 20, tracker=t, start=10)
    assert sorted(t.tracks) == ["fork-1", "fork-2"]
    assert flags and all(f == ["fork-1", "fork-2"] for f in flags)
