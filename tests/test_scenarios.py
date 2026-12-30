"""Whole pipeline scenes with simple rectangles. Each one once ended with a contaminated item shown as "No contact seen"."""
import numpy as np
import pytest
from helpers import det, fork, hand, plate

from tracksense.detect import remove_duplicates
from tracksense.graph import Level
from tracksense.pipeline import Pipeline

C, P, N = Level.CONTAMINATED, Level.POSSIBLE, Level.NONE


def cut(d, h):
    """What stays visible of d under a hand, or None when little is left."""
    x0, y0, x1, y1 = d.box
    a, b, c, e = h.box
    if a >= x1 or c <= x0 or b >= y1 or e <= y0:
        return d
    parts = [(x0, y0, min(x1, a), y1), (max(x0, c), y0, x1, y1), (x0, y0, x1, min(y1, b)), (x0, max(y0, e), x1, y1)]
    parts = [q for q in parts if q[2] > q[0] and q[3] > q[1]]
    q = max(parts, key=lambda q: (q[2] - q[0]) * (q[3] - q[1]), default=None)
    if q is None or (q[2] - q[0]) * (q[3] - q[1]) < 0.3 * (x1 - x0) * (y1 - y0):
        return None
    return det(d.cls, q[0], q[1], q[2] - q[0], q[3] - q[1], d.confidence)


class Scene:
    def __init__(self, **k):
        self.p, self.f = Pipeline((1280, 720), **k), 0

    fps = 30

    def run(self, items, frames=1, h=None):
        hands = h if isinstance(h, list) else [h] if h else []
        for _ in range(frames):
            seen = []
            for d in items:
                for x in hands:
                    d = d and cut(d, x)
                seen += [d] if d else []
            self.p.step(self.f / self.fps, remove_duplicates(seen + hands, (1280, 720)))
            self.f += 1
        return self

    def at(self, x, cls=None):
        return min((t for t in self.p.identity.visible() if cls in (None, t.det.cls)), key=lambda t: abs(t.det.box[0] - x)).id

    def mark(self, x):
        self.p.mark_source(self.at(x))

    def level(self, x, cls=None):
        return self.p.graph.level(self.at(x, cls))

    def unsure(self, x):
        return self.p.graph.is_uncertain(self.at(x))


def knife(x, y=300):
    return det("knife", x, y, 30, 200)


def cover(x, w=60):
    return hand(x - 15, w=w)


@pytest.mark.parametrize("speed", [12, 20, 30, 40])
@pytest.mark.parametrize("gap", [50, 70])
@pytest.mark.parametrize("other", [fork, knife])
def test_hand_sweeping_over_two_items_never_swaps_them_silently(speed, gap, other):
    s = Scene().run([fork(300), other(300 + gap)], 15)
    s.mark(300)
    items = [fork(300), other(300 + gap)]
    s.run(items, 30, cover(300))
    for x in range(300, 900, speed):
        s.run(items, 1, cover(x))
    s.run(items, 40)
    if other is knife:
        assert s.level(300) == C and s.level(300 + gap) == N
    else:
        assert s.level(300) == C and s.level(300 + gap) == N or s.unsure(300) and s.unsure(300 + gap) and P in (s.level(300), s.level(300 + gap))
        assert s.level(300) != N


def test_misread_class_on_return_does_not_swap_ids():
    s = Scene().run([fork(300), knife(370)], 15)
    s.mark(300)
    s.run([], 30, cover(300, 140))
    s.run([knife(300), knife(370)], 3).run([knife(300), fork(370)], 40)
    assert s.level(370) == C and s.level(300) == N


def test_misread_class_after_leaving_the_frame_is_flagged():
    s = Scene().run([fork(100)], 15)
    s.mark(100)
    s.run([], 40).run([knife(900)], 5).run([fork(900)], 60)
    assert s.level(900) == P and s.unsure(900)


def test_forks_with_one_misread_at_the_start_still_count_as_look_alikes():
    s = Scene().run([knife(300), fork(370)], 6).run([fork(300), fork(370)], 100)
    s.mark(300)
    s.run([], 40, cover(300, 140)).run([fork(300), fork(370)], 20)
    assert s.unsure(300) and s.unsure(370) and s.level(300) == s.level(370) == P


def test_more_forks_come_back_than_were_hidden():
    s = Scene().run([fork(300)], 15)
    s.mark(300)
    s.run([], 30, cover(300, 200)).run([fork(330), fork(420)], 30)
    assert s.unsure(330) and s.unsure(420) and s.level(420) == P


def test_clean_fork_left_in_place_while_the_source_is_carried_on():
    s = Scene().run([fork(300)], 15)
    s.mark(300)
    s.run([], 30, cover(300, 140))
    for x in range(300, 660, 12):
        s.run([fork(300)], 1, cover(x, 100))
    s.run([fork(300), fork(655)], 40)
    assert s.level(655) == P and s.unsure(655)


@pytest.mark.parametrize("speed", [20, 40, 80])
def test_hand_that_grabs_quickly_and_leaves_still_carries_contamination(speed):
    s = Scene(hands_carry=True).run([fork(300), det("cup", 900, 300, 90, 90)], 15)
    s.mark(300)
    cup = det("cup", 900, 300, 90, 90)
    for y in range(720, 280, -speed):
        s.run([fork(300), cup], 1, hand(245, y))
    s.run([fork(300), cup], 30, hand(245))
    for y in range(280, 720, speed):
        s.run([cup], 1, hand(245, y))
    s.run([cup], 20).run([cup], 30, hand(860, 340))
    assert s.level(900) == C


def test_hands_out_of_view_no_longer_touch_anything():
    s = Scene(hands_carry=True).run([fork(300), det("cup", 900, 300, 90, 90)], 15)
    cup = det("cup", 900, 300, 90, 90)
    s.run([fork(300), cup], 20, hand(310, 420)).run([fork(300), cup], 60)
    s.mark(300)
    s.run([fork(300), cup], 30, hand(860, 340))
    assert s.level(900) == N


def test_contamination_received_before_hiding_is_kept():
    dish = plate(100)
    s = Scene().run([dish, fork(300, 150), knife(700)], 15)
    s.mark(700)
    s.run([dish, fork(300, 150), knife(330, 100)], 1)
    for x in range(700, 280, -20):
        s.run([dish, fork(300, 150), det("knife", x, 330, 200, 25)], 1)
    s.run([dish, fork(300, 150), det("knife", 280, 330, 200, 25)], 15)
    near = det("fork", 325, 150, 12, 200)
    s.run([dish, near], 2, hand(286, 100, 38)).run([dish], 40, hand(286, 100, 60)).run([dish, fork(420, 150)], 30)
    assert s.level(420, "fork") in (C, P)


@pytest.mark.parametrize("size", [160, 175, 190])
@pytest.mark.parametrize("speed", [20, 40, 60])
def test_bowl_put_on_a_contaminated_plate(size, speed):
    dish = det("plate", 400, 200, 220, 220, 0.85)
    bowl = lambda x: det("bowl", x, 215, size, size, 0.9)
    s = Scene().run([dish, bowl(900)], 15)
    s.mark(400)
    for x in range(900, 415, -speed):
        s.run([dish, bowl(x)], 1)
    s.run([dish, bowl(415)], 40)
    assert s.level(415, "bowl") == C


def test_look_alikes_and_kinds_after_the_camera_was_away():
    spoon = lambda x: det("spoon", x, 300, 30, 200)
    s = Scene().run([fork(300), spoon(800)], 15)
    s.mark(300)
    s.p.view_interrupted()
    s.run([spoon(300), fork(800)], 40)
    assert s.level(800) == C and s.level(300) == N
    s = Scene().run([fork(300), fork(800)], 15)
    s.mark(300)
    s.p.view_interrupted()
    s.run([fork(300), fork(800)], 40)
    assert s.unsure(300) and s.unsure(800) and s.level(800) == P


def test_reset_just_after_two_items_separate_leaves_no_contact_behind():
    dish = plate(100)
    s = Scene().run([dish, fork(300, 150)], 20).run([dish, fork(345, 150)], 3)
    s.p.graph.reset(s.p.time)
    s.run([dish, fork(600, 150)], 60)
    s.mark(100)
    assert s.level(600) == N


def test_source_marked_on_the_frame_of_the_doubt_counts():
    s = Scene().run([fork(300), fork(370)], 10).run([], 40, cover(300, 140))
    while not s.p.graph.is_uncertain("fork-1"):
        s.run([fork(300), fork(370)], 1)
    s.mark(300)
    assert s.level(300) == C and not s.unsure(300)


def test_a_dish_in_plain_sight_keeps_its_id_when_the_detector_changes_its_mind():
    as_bowl, as_plate = det("bowl", 400, 200, 220, 220), det("plate", 400, 200, 220, 220)
    s = Scene().run([as_bowl], 60).run([as_plate], 60).run([as_bowl], 30)
    assert len(s.p.identity.tracks) == 1


def test_a_fragment_of_a_fork_is_not_a_second_fork():
    whole, piece = det("fork", 300, 300, 30, 200, 0.4), det("fork", 302, 300, 26, 80, 0.6)
    out = remove_duplicates([piece, whole], (1280, 720))
    assert len(out) == 1 and out[0].box[3] == 500 and out[0].confidence == 0.6
    blob = det("fork", 290, 290, 130, 220, 0.3)
    assert len(remove_duplicates([fork(300), fork(370), blob], (1280, 720))) == 2


def test_fork_that_covers_the_edge_of_a_dish_touches_it():
    """The detector leaves the fork, and some more, out of the outline of the plate."""
    whole, notched = det("plate", 400, 100, 220, 220), det("plate", 400, 100, 220, 205)
    s = Scene().run([whole, fork(500, 500)], 20)
    s.mark(400)
    for y in range(500, 316, -12):
        s.run([whole, fork(500, y)], 1)
    s.run([notched, fork(500, 316)], 15).run([whole, fork(500, 500)], 20)
    assert s.level(500, "fork") == C


@pytest.mark.parametrize("shift", [0, 60])
def test_fork_that_stops_short_of_a_dish_does_not_touch_it(shift):
    dish = lambda x: det("plate", x, 100, 220, 220)
    s = Scene().run([dish(400), fork(500, 500)], 20)
    s.mark(400)
    s.run([dish(400 - shift), fork(500, 332)], 40)
    assert s.level(500, "fork") == N


def test_a_box_around_two_forks_does_not_lead_the_id_to_the_neighbour():
    s = Scene().run([fork(300), fork(382)], 20)
    s.mark(300)
    s.run([fork(382)], 30, cover(300))
    s.run([det("fork", 300, 300, 112, 200, 0.5)], 1).run([fork(300)], 2).run([fork(300), fork(382)], 40)
    assert s.level(300) == C or s.unsure(300) and s.unsure(382)


def test_a_faint_misread_on_return_is_not_a_clean_new_item():
    s = Scene().run([fork(300), fork(370)], 15)
    s.mark(300)
    s.run([], 40, cover(300, 140))
    s.run([fork(300), det("spoon", 370, 300, 30, 200, 0.33)], 90)
    assert s.level(370) != N and s.unsure(370)


def test_a_faint_item_on_top_of_a_known_one_is_ignored():
    s = Scene().run([det("spoon", 300, 300, 40, 200)], 10)
    for _ in range(60):
        s.p.step(s.f / 30, [det("spoon", 300, 300, 40, 200), det("fork", 316, 303, 28, 130, 0.35)])
        s.f += 1
    assert len(s.p.identity.tracks) == 1


def test_a_fork_held_at_the_fingertips_and_half_outlined_stays_the_same_fork():
    s = Scene().run([fork(300)], 15)
    s.mark(300)
    for x in range(300, 640, 28):       # too fast to be seen on the way
        s.run([], 1, hand(x - 20, 420, 90))
    s.run([det("fork", 640, 300, 30, 70)], 30, hand(620, 420, 90))
    assert s.level(640) == C and not s.unsure(640)


def test_an_arm_misread_as_a_fork_for_a_moment_is_not_a_new_item():
    s = Scene().run([fork(300, 200)], 15).run([fork(300, 200)], 10, hand(280, 380, 80))
    s.run([fork(300, 200), det("fork", 290, 520, 60, 200, 0.5)], 10).run([fork(300, 200)], 10)
    assert list(s.p.identity.tracks) == ["fork-1"]


@pytest.mark.parametrize("item,misread", [("fork", "spoon"), ("spoon", "knife"), ("plate", "bowl")])
@pytest.mark.parametrize("covered", [True, False])
def test_the_source_stays_the_source_when_it_comes_back_as_another_class(item, misread, covered):
    w, h = (220, 220) if item == "plate" else (30, 200)
    s = Scene().run([det(item, 400, 300, w, h)], 20)
    s.mark(400)
    s.run([], 30 if covered else 10, hand(380, 260, w + 40) if covered else None)
    s.run([det(misread, 400, 300, w, h, 0.6)], 90)
    assert s.level(400) == C


@pytest.mark.parametrize("stay", [30, 150])
def test_another_fork_that_comes_back_instead_of_the_source_is_found_out(stay):
    held, ways = lambda x, y: hand(x - 35, y, 100), list(range(280, 740, 25))
    s = Scene().run([fork(600)], 20)
    s.mark(600)
    s.run([fork(600)], 10, held(600, 280))
    for y in ways:
        s.run([], 1, held(600, y))
    s.run([], 30)
    for x, there in ((900, []), (300, [fork(900)])):
        for y in ways[::-1]:
            s.run(there, 1, held(x, y))
        for y in ways:
            s.run([*there, fork(x)], 1, held(x, y))
        s.run([*there, fork(x)], stay)
    assert s.level(300) == P and s.unsure(300) and s.unsure(900)


@pytest.mark.parametrize("hold", [60, 170])
def test_a_second_fork_pulled_from_under_a_resting_hand(hold):
    big, s = hand(280, 280, 180), Scene().run([fork(300)], 20)
    s.mark(300)
    s.run([], 30, big)
    for x in range(400, 620, 8):
        s.run([fork(x)], 1, big)
    s.run([fork(620)], hold, big).run([fork(300), fork(620)], 60)
    assert s.level(300) == P and s.unsure(620)


@pytest.mark.parametrize("speed,stay,confidence,fps", [(60, 8, .9, 30), (40, 10, .4, 30), (40, 30, .4, 30), (120, 4, .9, 10)])
def test_contacts_from_before_an_item_got_its_id_count(speed, stay, confidence, fps):
    s = Scene().run([plate(400)], 20)
    s.p.mark_source("plate-1")
    f = lambda x: fork(x, 250, confidence=confidence)
    path = [*range(1250, 600, -speed)] + [600] * stay + [*range(600, 900, speed)] + [900] * 5
    for i, x in enumerate(path):
        s.p.step(1 + i / fps, [plate(400), f(x), hand(x - 20, 390, 90)])
    for i in range(60):
        s.p.step(1 + (len(path) + i) / fps, [plate(400), f(900)])
    assert s.level(900) == C


@pytest.mark.parametrize("source", ["still", "moved"])
@pytest.mark.parametrize("speed,grip,dy", [(20, 90, 30), (20, 150, 0), (24, 110, 0), (28, 90, -30), (36, 90, 0), (36, 130, -60)])
def test_a_fork_carried_past_its_twin_is_never_swapped_silently(source, speed, grip, dy):
    s, held = Scene().run([fork(250, 300 + dy), fork(450)], 20), lambda x: hand(x - 45, 300 + dy + grip, 120, 720)
    s.mark(450 if source == "still" else 250)
    for x in [250] * 10 + [*range(250, 900, speed)] + [900] * 10:
        s.run([fork(x, 300 + dy), fork(450)], 1, held(x))
    s.run([fork(900, 300 + dy), fork(450)], 60)
    x = 450 if source == "still" else 900
    assert s.level(x) == C or s.unsure(x)


def test_a_fork_at_the_fingertips_near_a_hand_that_hides_its_twin():
    head, cup = lambda x, y=300: det("fork", x, y, 30, 70), det("cup", 550, 150, 90, 90)
    left, right = hand(660, 280, 140), lambda x, y=420: hand(x - 20, y, 90)
    s = Scene().run([fork(200), fork(700), cup], 20)
    s.mark(200)
    s.run([fork(200), cup, left], 20).run([head(200), cup, left, right(200)], 20)
    for x in range(200, 560, 28):
        s.run([left, right(x), cup])
    s.run([head(560), left, right(560), cup], 20)
    for y in range(300, 220, -10):
        s.run([head(560, y), left, right(560, y + 120), cup])
    s.run([head(560, 220), left, right(560, 340), cup], 45)
    assert s.level(550, "cup") >= P


def test_a_camera_gap_is_logged():
    s = Scene().run([plate(100)], 20)
    s.p.view_interrupted(3.0)
    s.run([plate(100)], 5)
    assert any("No picture for" in e["text"] for e in s.p.log())


@pytest.mark.parametrize("grip", [0, 60, 130])
def test_the_source_leaves_with_one_hand_while_another_rests_beside_it(grip):
    held, rest = lambda x, y: hand(x - 45, y + grip, 120, 720), hand(440, 330, 120, 720)
    s = Scene().run([fork(350), fork(900)], 20)
    s.mark(350)
    for y in range(300, 720, 30):
        s.run([fork(350), fork(900, y)], 1, held(900, y))
    s.run([fork(350)], 60).run([fork(350)], 20, [held(350, 300), rest])
    way = list(range(300, 740, 30))
    for y in way:
        s.run([fork(350, y)] if y < 700 else [], 1, [held(350, y), rest])
    s.run([], 30, rest)
    for y in way[::-1]:
        s.run([fork(700, y)] if y < 700 else [], 1, [held(700, y), rest])
    s.run([fork(700)], 60)
    assert s.level(700) == P and s.unsure(700)


@pytest.mark.parametrize("under", ["fork", "bowl"])
@pytest.mark.parametrize("grip", [110, 150])
def test_a_dish_put_down_on_the_source_by_hand(under, grip):
    item = fork(450, 250) if under == "fork" else det("bowl", 400, 260, 150, 150)
    s = Scene().run([item], 20)
    s.mark(400)
    for y in range(700, 210, -30):
        top = plate(370, y)
        s.run([top] if y < 330 else [item, top], 1, hand(420, y + grip, 110, 720))
    s.run([plate(370, 210)], 5, hand(420, 210 + grip, 110, 720)).run([plate(370, 210)], 90)
    assert s.level(370, "plate") == C


@pytest.mark.parametrize("item,misread", [("fork", "knife"), ("plate", "bowl"), ("bowl", "plate")])
@pytest.mark.parametrize("speed", [10, 40])
def test_the_source_leaves_after_the_hand_and_comes_back_misread(item, misread, speed):
    w, h = (30, 200) if item == "fork" else (200, 200)
    s = Scene().run([det(item, 400, 300, w, h)], 20)
    s.mark(400)

    def move(cls, ys):
        for y in ys:
            seen = [det(cls, 400, y, w, min(h, 720 - y))] if y < 690 else []
            s.run(seen, 1, hand(380, y + 130, 120, 720) if y < 560 else None)
    move(item, range(300, 740, speed))
    s.run([], 30)
    move(misread, range(740, 300, -speed))
    s.run([det(misread, 400, 300, w, h)], 120)
    assert s.level(400) == C or s.level(400) == P and s.unsure(400)


@pytest.mark.parametrize("missed", [0, 1, 3])
def test_new_forks_beside_a_source_that_was_only_moved_get_no_warning(missed):
    s = Scene().run([fork(200)], 20)
    s.mark(200)
    s.run([], 15, cover(200, 90)).run([], missed)
    for x in range(200, 320, 20):
        s.run([], 1, cover(x, 90))
    s.run([fork(320)], 90)
    for i, x in enumerate((600, 750, 900)):
        there = [fork(320), *(fork(v) for v in (600, 750, 900)[:i])]
        for y in range(700, 300, -30):
            s.run([*there, fork(x, y)] if y < 520 else there, 1, hand(x - 30, y + 110, 90, 720))
        s.run([*there, fork(x)], 40)
    assert s.level(320) == C and not any(s.unsure(x) or s.level(x) for x in (600, 750, 900))


def test_marking_the_source_again_settles_what_it_was_before():
    s = Scene().run([fork(300)], 20)
    s.mark(300)
    for y in range(300, 740, 30):
        s.run([fork(300, y)] if y < 700 else [], 1, cover(300, 90) if y == 300 else hand(270, y + 60, 90, 720))
    s.run([], 30)
    for y in range(720, 300, -30):
        s.run([fork(800, y)] if y < 700 else [], 1, hand(770, y + 60, 90, 720))
    s.run([fork(800)], 60)
    assert len(s.p.identity.tracks) == 1
    s.mark(800)
    s.run([fork(800), fork(200)], 60)
    assert s.level(800) == C and s.level(200) == N


@pytest.mark.parametrize("before", [30, 300])
def test_an_item_that_changes_its_class_for_good_keeps_its_id_in_every_frame(before):
    s = Scene().run([fork(300)], before)
    s.mark(300)
    s.run([], 30, cover(300, 140))
    for _ in range(300):
        s.run([det("spoon", 300, 300, 30, 200)])
        assert s.f < before + 45 or s.p.identity.visible()
    assert s.level(300) == C


@pytest.mark.parametrize("touch,misread", [(8, 14), (12, 10), (16, 10), (12, 20)])
def test_contacts_move_with_a_corrected_id(touch, misread):
    cup, big, n = det("cup", 480, 300, 100, 100), hand(270, 280, 160, 440), 0
    s = Scene().run([fork(300), knife(370), cup], 30)
    s.mark(300)
    s.run([fork(300), knife(370), cup], 30, big)
    for y in [300] * touch + list(range(300, 520, 30)):
        n += 1
        item = knife(446, y) if n <= misread else fork(446, y)
        s.run([knife(370), item, cup], 1, [big, hand(426, y + 130, 90, 720)])
    s.run([knife(370), fork(446, 510), cup], 40, big).run([knife(370), fork(446, 510), cup], 60)
    assert s.level(480, "cup") >= P


@pytest.mark.parametrize("other", ["knife", "fork"])
@pytest.mark.parametrize("delay", [0, 8, 25])
def test_a_contact_is_never_handed_to_an_unrelated_new_item(other, delay):
    held = lambda x, y=390: hand(x - 20, y, 90, 720)
    s, new = Scene().run([plate(400)], 30), det(other, 900, 250, 30, 200)
    s.p.mark_source("plate-1")
    for x in range(1000, 625, -40):
        s.run([plate(400), fork(x, 250)], 1, held(x))
    s.run([plate(400), fork(625, 250)], 9, held(625)).run([plate(400), fork(625, 250)], delay, held(605, 240))
    s.run([plate(400), fork(625, 250), new], 10, [held(605, 240), held(900)])
    for x in range(625, 700, 15):
        s.run([plate(400), fork(x, 250), new], 1, [held(x - 10, 420), held(900)])
    s.run([plate(400), fork(700, 250), new], 60)
    assert s.level(700) >= P and s.level(900) != C


@pytest.mark.parametrize("fps,speed,stay,confidence", [(10, 100, 8, 0.9), (30, 20, 10, 0.4), (30, 60, 10, 0.9)])
def test_a_spoon_that_only_passes_through_carries_contamination(fps, speed, stay, confidence):
    bowl, cup = det("bowl", 300, 80, 200, 200), det("cup", 800, 100, 110, 110)
    s = Scene()
    s.fps = fps
    s.run([bowl, cup], 30)
    s.p.mark_source("bowl-1")
    path = [(385, y) for y in range(700, 150, -speed)] + [(385, 150)] * stay + [(385, y) for y in range(150, 330, speed)]
    path += [(x, 330) for x in range(385, 840, speed)] + [(840, y) for y in range(330, 160, -speed)] + [(840, 160)] * stay
    path += [(840, y) for y in range(160, 740, speed)]
    for x, y in path:
        spoon = [det("spoon", x, y, 30, 200, confidence)] if y < 700 else []
        s.run([bowl, cup, *spoon], 1, hand(x - 20, y + 130, 90, 720) if y < 590 else None)
    s.run([bowl, cup], 60)
    assert s.level(800, "cup") >= P


@pytest.mark.parametrize("fps,seen", [(30, 8), (30, 14), (10, 6)])
def test_an_item_covered_right_after_touching_the_source_is_not_clean(fps, seen):
    held, s = lambda x, y=390: hand(x - 20, y, 90, 720), Scene()
    s.fps = fps
    s.run([plate(400)], 30)
    s.p.mark_source("plate-1")
    for x in range(1000, 625, -40):
        s.run([plate(400), fork(x, 250, confidence=0.5)], 1, held(x))
    s.run([plate(400), fork(625, 250, confidence=0.5)], seen, held(625)).run([plate(400)], int(1.3 * fps), held(605, 240))
    s.run([plate(400), fork(700, 250)], 2 * fps)
    assert s.level(700) >= P


@pytest.mark.parametrize("wait", [5, 15, 25])
def test_reset_before_an_item_has_its_id(wait):
    s = Scene().run([plate(400)], 30).run([plate(400), fork(600, 250, confidence=0.4)], wait)
    s.p.reset()
    s.run([plate(400), fork(600, 250, confidence=0.4)], 90)
    s.p.mark_source("plate-1")
    s.run([plate(400), fork(600, 250, confidence=0.4)], 10)
    assert s.level(600, "fork") == C


def test_a_camera_gap_does_not_hand_contacts_to_a_new_item():
    s = Scene().run([plate(400)], 30)
    s.p.mark_source("plate-1")
    s.run([plate(400), fork(600, 250, confidence=0.4)], 20)
    s.f += 36
    s.p.view_interrupted(s.f / 30)
    s.run([plate(400), knife(1000)], 10).run([plate(400), knife(1000), fork(660, 250)], 60)
    assert s.level(660) == P and s.level(1000) != C
    assert all("Cannot tell An" not in e["text"] for e in s.p.log())


def test_two_outlines_of_one_item_do_not_touch_each_other():
    s = Scene().run([det("spoon", 300, 200, 40, 190)], 20)
    s.run([det("spoon", 300, 200, 40, 190), det("knife", 314, 202, 22, 143, 0.32)], 60)
    s.run([fork(700)], 40).run([det("fork", 700, 300, 30, 60), det("fork", 700, 365, 30, 130)], 40, hand(690, 480, 60))
    assert not [e for e in s.p.log() if e["kind"] == "contact"] and len(s.p.identity.tracks) == 2


@pytest.mark.parametrize("first,then", [(400, 495), (495, 400)])
def test_a_contact_goes_on_after_a_hand_rested_on_it(first, then):
    items = [plate(300, 200), fork(495, 310)]
    s = Scene().run(items, 30).run(items, 30, hand(450, 250, 120, 570)).run(items, 60)
    s.p.mark_source("plate-1" if first == 400 else "fork-1")
    s.run(items, 30)
    assert s.p.graph.level("plate-1") == C and s.p.graph.level("fork-1") == C


def carried(start, end, fps, seconds):
    """Where a hand has something while it moves smoothly from start to end."""
    n = round(seconds * fps)
    q = np.arange(1, n + 1) / n
    return start + (end - start) * (10 * q**3 - 15 * q**4 + 6 * q**5)


@pytest.mark.parametrize("fps,seconds", [(30, 0.5), (30, 0.9), (10, 0.7), (10, 1.2)])
@pytest.mark.parametrize("top,under", [("cup", "cup"), ("bowl", "bowl"), ("plate", "bowl"), ("plate", "cup"), ("plate", "plate")])
def test_a_source_dish_put_on_another_dish(top, under, fps, seconds):
    size = {"cup": 90, "bowl": 160, "plate": 220}
    a, b = size[top], size[under]
    low, s = det(under, 400 - b / 2, 220 - b / 2, b, b), Scene()
    s.fps = fps
    dish = lambda x: det(top, x - a / 2, 220 - a / 2, a, a)
    grip = lambda x: hand(x - 40, 220 + a / 2 - 25, 80, 720)

    def show(x, h=True, frames=1, below=True):
        hidden = abs(x - 400) < (a + b) / 2 - 0.7 * b
        s.run([dish(x), *([] if hidden or not below else [low])], frames, grip(x) if h else None)

    show(850, False, 2 * fps)
    s.mark(850 - a / 2)
    show(850, True, fps // 2)
    for x in carried(850, 400, fps, seconds):
        show(x)
    show(400, True, fps // 2)
    show(400, False, 2 * fps)
    assert s.level(400 - a / 2) >= P
    show(400, True, fps // 2)
    for x in carried(400, 900, fps, seconds):
        show(x)
    show(900, True, fps // 2)
    show(900, False, 2 * fps)
    assert s.level(900 - a / 2) >= P and s.level(400 - b / 2) >= P


def test_the_empty_place_of_a_dish_that_left_in_a_stack_touches_nothing():
    low, high = lambda x: plate(x, 200), lambda x: det("plate", x + 10, 210, 200, 200)
    s = Scene().run([low(200), high(700), knife(1200, 450)], 45)
    s.p.mark_source(s.at(710))
    grip = lambda x: hand(x + 70, 385, 80, 720)
    for x in range(700, 200, -13):
        s.run([high(x), *([low(200)] if x > 260 else [])], 1, grip(x)).run([], 0)
    s.run([high(200)], 15, grip(200)).run([high(200)], 45)
    for x in range(200, 700, 13):
        s.run([high(x)], 1, grip(x))
    s.run([high(700)], 15, grip(700)).run([high(700)], 60)
    s.run([high(700), knife(300, 250)], 60)
    assert s.level(300, "knife") != C


@pytest.mark.parametrize("fps", [10, 30])
def test_two_hands_swap_a_fork_and_a_knife_on_the_source(fps):
    s = Scene()
    s.fps = fps
    dish = plate(310, 190)
    s.run([dish, fork(405, 200), knife(640, 280)], fps)
    s.p.mark_source("plate-1")
    s.run([dish, fork(405, 200), knife(640, 280)], fps // 2)
    n = round(0.6 * fps)
    a, b = carried(405, 900, fps, 0.6), carried(640, 405, fps, 0.6)
    for i in range(n + fps // 5):
        f, k = a[min(i, n - 1)], b[max(0, min(i - fps // 5, n - 1))]
        s.run([dish, fork(f, 200), knife(k, 280)], 1, [hand(f - 20, 370, 70, 720), hand(k - 20, 450, 70, 720)])
    s.run([dish, fork(900, 200), knife(405, 280)], 2 * fps)
    assert s.level(900) >= P


def test_a_contaminated_item_without_an_id_is_remembered_past_many_misreads():
    s = Scene().run([plate(400)], 30)
    s.p.mark_source("plate-1")
    s.run([plate(400), fork(615, 250)], 12, hand(600, 400, 60)).run([plate(400)], 40)
    for i in range(30):
        s.run([plate(400), knife(900 + 5 * i, 60)], 4).run([plate(400)], 40)
    s.run([plate(400), fork(700, 250)], 60)
    assert s.level(700) >= P and len(s.p.identity.shadows) < 30


def test_a_weak_cup_on_a_plate_is_listed():
    s = Scene().run([plate(400), det("cup", 460, 160, 90, 90, 0.4)], 90)
    assert "cup-1" in s.p.identity.tracks


@pytest.mark.parametrize("dark", [40, 300])
def test_the_light_going_out_counts_as_a_gap(dark):
    items = [plate(200), plate(700), fork(1000)]
    s = Scene().run(items, 30)
    s.mark(200)
    s.run(items, 10).run([], dark)
    assert s.p.blind
    s.run(items, 60)
    assert not s.p.blind and s.level(200) == P and s.level(700) == P and s.unsure(200) and s.level(1000) == N
    gap = [e for e in s.p.log() if e["kind"] == "gap"]
    assert len(gap) == 1 and f"{(dark + 1) / 30:.1f} s" in gap[0]["text"]


def test_clearing_the_counter_by_hand_is_not_a_gap():
    s = Scene().run([plate(200), fork(500)], 30)
    s.run([plate(200), fork(500)], 10, hand(150, 50, 500, 670)).run([], 90).run([fork(500)], 30)
    assert not [e for e in s.p.log() if e["kind"] == "gap"]
