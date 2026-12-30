"""Stable object identity on top of ByteTrack.

ByteTrack links detections over a few frames. This layer owns the long term identity. When an object goes missing it
is kept in memory, together with the area where it could be: its last position, plus everything a hand touching that
area has covered since. When something appears, it is matched to the missing objects that could have reached that spot.
One possible object: keep its ID. Several look alike objects: assign the nearest but report all of them as uncertain.
None: it is a new object, reported as uncertain together with any missing look alike.
"""
from collections import Counter, deque
from dataclasses import dataclass, field
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics.trackers.byte_tracker import BYTETracker

from .detect import GROUP, Detection, box_iou, raster

SCALE = 1 / 8


@dataclass
class IdentityConfig:
    high: float = 0.30          # ByteTrack: confident detection
    low: float = 0.10           # ByteTrack: weak detection, only extends a track
    match: float = 0.80         # ByteTrack: maximum association cost
    pad: float = 0.25           # boxes grow by this share of object size for overlap matching, so thin objects can move fast
    buffer: int = 4             # frames before a missing track ends and the object counts as hidden
    hold: bool = True           # remember hidden objects and use hands to explain where they went
    birth_frames: int = 5       # sightings before a new object is announced
    birth_confidence: float = 0.45
    steady_frames: int = 30     # an object seen lying still this often is announced at a lower confidence
    steady_confidence: float = 0.30
    settle_frames: int = 10     # how long to wait before choosing between look alikes that a hand still touches
    solid_frames: int = 8       # sightings needed before the class of a returning object is trusted
    settle_seconds: float = 0.5 # a returned object that vanishes again this soon keeps its hidden history
    trail_seconds: float = 5.0  # a hand that uncovered an object may still be carrying a second one for this long
    hand_margin: int = 2        # cells of 8 px added around hands
    near: float = 0.45          # reachable distance without a hand, as a share of object size
    still: float = 0.20         # an object no hand touched and that reappears this close to its place is surely the same
    covered: float = 0.02       # an object a hand never covered by more than this share was not moved
    overlap: float = 0.10       # share of a returning object that must lie where the hand has been
    use_look: bool = False      # let appearance settle an ambiguous match
    look_margin: float = 0.08


def main_class(votes):
    return votes.most_common(1)[0][0]


def classes(votes):
    """Every class with a real share of the votes. Two objects are look alikes when they share one."""
    total = sum(votes.values())
    return {c for c, v in votes.items() if v >= 0.2 * total}


@dataclass
class Track:
    id: str
    cls: str
    det: Detection
    time: float
    votes: Counter = field(default_factory=Counter)
    visible: bool = True
    size: float = 0.0
    reach: np.ndarray | None = None
    covered: float = 0.0
    outside: bool = False
    returned: float = -1e9      # when it last came back from being hidden, and what was known until then
    before: tuple | None = None
    look: np.ndarray | None = None
    calm: int = 0               # frames in a row that it was seen in place with no hand on it
    recent: deque = field(default_factory=lambda: deque(maxlen=12))
    path: deque = field(default_factory=lambda: deque(maxlen=5))    # its last sightings
    grips: deque = field(default_factory=lambda: deque(maxlen=5))   # the hand that held it in each of them, if any
    home: np.ndarray | None = None                      # its box since it came to rest, and for how many sightings
    rest: int = 0
    anchor: tuple | None = None                         # the last place where it really rested, and until which step
    since: Counter = field(default_factory=Counter)     # classes seen since the ID was assigned
    expected: str = ""
    others: list = field(default_factory=list)          # what else it could have been at that moment


@dataclass
class Candidate:
    det: Detection
    hits: int = 0
    seen: int = 0                                       # step of the last sighting
    age: int = 0
    votes: Counter = field(default_factory=Counter)
    confidence: float = 0.0
    rest: int = 0                                       # sightings in a row in the same place
    first: np.ndarray | None = None                     # its box when it came to rest
    past: dict = field(default_factory=dict)            # missing objects it could have been at any time
    origin: Track | None = None

    @property
    def solid(self):
        return self.votes[main_class(self.votes)] >= 0.8 * sum(self.votes.values())


@dataclass
class Trail:
    """Where a second object could still be that was hidden together with the one that came back."""
    track: Track
    reach: np.ndarray
    until: float
    origin: np.ndarray          # the place where the object went missing, unless it came back right there
    anywhere: bool = False      # it was out of view, so it may be another object that came back


@dataclass
class Knot:
    """Two look alikes so close together that ByteTrack may swap them."""
    places: dict                # where each one lay still before they met, or None if it was moving
    broken: bool = False        # one of them was not seen for a moment


class ByteBoxes:
    """The minimal results interface BYTETracker reads."""

    def __init__(self, dets, pad=0.0):
        self.conf = np.array([d.confidence for d in dets], np.float32)
        self.cls = np.array([GROUP[d.cls] for d in dets], np.float32)
        b = np.array([d.box for d in dets], np.float32).reshape(-1, 4)
        self.xywh = np.concatenate([(b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2]], 1)
        self.xywh[:, 2:] += 2 * pad * np.hypot(self.xywh[:, 2:3], self.xywh[:, 3:4])

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, i):
        out = object.__new__(ByteBoxes)
        out.conf, out.cls, out.xywh = self.conf[i], self.cls[i], self.xywh[i]
        return out


def grow(mask, cells):
    return cv2.dilate(mask, np.ones((2 * cells + 1, 2 * cells + 1), np.uint8)) if cells else mask


def spread_by_hands(reach, hands):
    """Add every hand region that touches the area."""
    if (hands & reach).any():
        _, labels = cv2.connectedComponents(hands)
        touching = np.unique(labels[(reach > 0) & (labels > 0)])
        reach |= np.isin(labels, touching).astype(np.uint8)
        return True
    return False


def provisional(key):
    return f"?{key[0]}-{key[1]}"


def holding(spot, hands):
    """The hand regions that touch a spot."""
    if not (spot & hands).any():
        return np.zeros_like(hands)
    _, labels = cv2.connectedComponents(hands)
    return np.isin(labels, np.unique(labels[(spot > 0) & (labels > 0)])).astype(np.uint8)


class IdentityTracker:
    def __init__(self, size=(1280, 720), config=None):
        self.size, self.cfg = size, config or IdentityConfig()
        self.tracks, self.count = {}, Counter()
        self.last = self.previous = -1e9
        self.hands = raster([], size, SCALE)
        self.lately = deque(maxlen=15)      # where hands were in the last frames
        self._restart()

    def _restart(self):
        c = self.cfg
        args = SimpleNamespace(track_high_thresh=c.high, track_low_thresh=c.low, new_track_thresh=c.high,
                               track_buffer=c.buffer, match_thresh=c.match, fuse_score=True)
        self.byte = {0: BYTETracker(args), 1: BYTETracker(args)}
        self.link, self.waiting, self.trails, self.doubts, self.knots = {}, {}, [], [], {}
        self.steps, self.named, self.faded, self.expired = 0, [], {}, []

    def interrupted(self):
        """The view was gone for a while. Everything may have been moved, so nothing continues by position alone."""
        self._restart()
        for t in self.tracks.values():
            t.visible, t.covered, t.outside, t.before = False, 1.0, True, None
            t.reach = np.ones_like(self.hands)

    def visible(self):
        return [t for t in self.tracks.values() if t.visible]

    def missing(self):
        return [t for t in self.tracks.values() if t.time < self.last]

    def under_hand(self):
        """Objects that went missing under a hand which is still around."""
        return [t for t in self.missing() if t.covered >= 0.3 and (t.reach & self.hands).any()]

    def veiled(self):
        """Objects seen now that a hand partly covers, or did so in the last sighting."""
        return [t for t in self.tracks.values() if t.time == self.last and (raster([t.det.polygon], self.size, SCALE) & self.hands).any()]

    def step(self, time, detections):
        """Advance one frame. Returns groups of IDs whose identity can no longer be told apart."""
        c = self.cfg
        self.hands = near_hands = grow(raster([d.polygon for d in detections if GROUP[d.cls] == 2], self.size, SCALE), c.hand_margin)
        self.lately.append(self.hands)
        self.previous, live = self.last, {}
        self.steps, self.named = self.steps + 1, []
        for group, tracker in self.byte.items():
            dets = [d for d in detections if GROUP[d.cls] == group]
            for row in tracker.update(ByteBoxes(dets, c.pad)):
                live[group, int(row[4])] = dets[int(row[-1])]

        gone = [t for t in self.tracks.values() if t.time < self.last]
        for key, det in live.items():
            track = self.link.get(key)
            if track and c.hold and self._mistrust(track, det, gone):
                track.visible = False
                del self.link[key]
                self.waiting[key] = Candidate(det, origin=None if track in gone or det.cls in classes(track.votes) else track)
                track = None
            if track:
                self._see(track, det, time)
                continue
            w = self.waiting.setdefault(key, Candidate(det))
            w.det, w.hits, w.seen = det, w.hits + 1, self.steps
            w.votes[det.cls] += det.confidence
            w.confidence += det.confidence
            if w.first is None or box_iou(w.first, det.box) < 0.6:
                w.first, w.rest = det.box, 0
            w.rest += 1

        self._chain()
        known = {(g, t.track_id) for g, b in self.byte.items() for t in (*b.tracked_stracks, *b.lost_stracks)}
        for key in [k for k in self.link if k not in known]:
            self.link.pop(key).visible = False
        for key in list(self.waiting):
            self.waiting[key].age += 1
            if key not in known:
                self.faded[key] = self.waiting.pop(key), time
        self.expired = [k for k, (_, since) in self.faded.items() if time - since > 1.0]
        for key in self.expired:
            del self.faded[key]
        for t in self.tracks.values():
            if t.time < time:
                self._follow_hands(t, near_hands)
        self.trails = [t for t in self.trails if t.until > time]
        for t in self.trails:
            spread_by_hands(t.reach, near_hands)
            if (t.origin & near_hands).any():
                t.until = max(t.until, time + c.trail_seconds)
        self.last = time
        lost = self._resolve(time, live, near_hands) + self.doubts
        lost += self._untie(time, lost)
        self.doubts = []
        return [list(ids) for ids in dict.fromkeys(tuple(sorted(set(ids))) for ids in lost)]

    def _chain(self):
        """A fast item without an ID yet breaks into several short tracks. What the last one touched goes on to the next."""
        for key, w in list(self.waiting.items()):
            if w.hits != 1 or w.seen != self.steps:
                continue
            for old, o in [*self.waiting.items(), *((k, c) for k, (c, _) in self.faded.items())]:
                gap = self.steps - o.seen
                far = np.hypot(*(w.det.center - o.det.center)) / max(w.det.diagonal, o.det.diagonal)
                if gap > 0 and key[0] == old[0] and far < 1.5 * max(1, gap / 5):
                    self.named.append((provisional(old), provisional(key)))
                    w.past.update(o.past)
                    self.waiting.pop(old, None)
                    self.faded.pop(old, None)

    def candidates(self):
        """Things seen now that have no ID yet."""
        return {provisional(k): w.det for k, w in self.waiting.items() if w.seen == self.steps}

    def _untie(self, time, lost):
        """When two look alikes met and part again, the one that lay still must still lie there. Otherwise they may be swapped."""
        c, out = self.cfg, []
        if not c.hold:
            return out
        for ids in lost:
            for pair in [p for p in self.knots if p <= set(ids)]:
                del self.knots[pair]
        tracks = [t for t in self.tracks.values() if t.time == time or self.knots or t.visible]
        for i, a in enumerate(tracks):
            for b in tracks[i + 1:]:
                pair = frozenset((a.id, b.id))
                knot = self.knots.get(pair)
                seen = a.time == time and b.time == time
                if knot is None and not (GROUP[a.cls] == GROUP[b.cls] and (a.time == time or b.time == time) and classes(a.votes) & classes(b.votes)):
                    continue
                near = self._close(a, b)
                if knot is None:
                    if near:
                        self.knots[pair] = Knot({t.id: t.anchor[0] if t.anchor and self.steps - t.anchor[1] <= 12 else None for t in (a, b)}, not seen)
                    continue
                knot.broken |= not seen
                if not seen or (near and min(a.rest, b.rest) < c.settle_frames):
                    continue
                del self.knots[pair]
                if self._maybe_swapped(knot, a, b):
                    out.append([a.id, b.id])
        return out

    def _close(self, a, b):
        pa, pb = self.cfg.pad * a.size / 2, self.cfg.pad * b.size / 2
        return bool((a.det.box[:2] - pa < b.det.box[2:] + pb).all() and (b.det.box[:2] - pb < a.det.box[2:] + pa).all())

    def _maybe_swapped(self, knot, a, b):
        at = lambda t, box: np.hypot(*(t.det.center - (box[:2] + box[2:]) / 2)) < self.cfg.still * max(t.size, 1.0)
        still = [(t, o, knot.places[t.id]) for t, o in ((a, b), (b, a)) if knot.places[t.id] is not None]
        if any(at(t, box) for t, _, box in still):
            return False
        return knot.broken or any(at(o, box) for _, o, box in still)

    def _mistrust(self, track, det, gone):
        """ByteTrack goes by position. Do not follow it onto something that may be another object."""
        # Measured over a few frames, because one box around two neighbours can lead from one to the other in small steps.
        jumped = any(box_iou(d.box, det.box) < 0.1 for d in track.path)
        if (track in gone or jumped) and any(o is not track and GROUP[o.cls] == GROUP[det.cls] and self._can_reach(o, det) for o in gone):
            if jumped:
                track.det = track.path[0]       # remember where it was before the jump
            return True
        # Something in plain sight that nobody touched is the same object, whatever the detector calls it.
        if len(track.recent) == track.recent.maxlen and track.calm < 2 * track.recent.maxlen:
            cls, n = Counter(track.recent).most_common(1)[0]
            return n >= 10 and cls == det.cls and cls not in classes(track.votes)
        return False

    def _see(self, track, det, time):
        touched = self._touches_hand(det, self.hands)
        still = track.time == self.previous and box_iou(track.det.box, det.box) > 0.5 and not touched
        track.calm = track.calm + 1 if still else 0
        track.det, track.time, track.visible = det, time, True
        track.votes[det.cls] += det.confidence
        track.recent.append(det.cls)
        track.path.append(det)
        track.grips.append(self._grip(track, det))
        if track.home is None or box_iou(track.home, det.box) < 0.6:
            track.home, track.rest = det.box, 0
        track.rest += 1
        if track.rest >= 5:
            track.anchor = track.home, self.steps
        track.size = max(track.size * (1.0 if touched else 0.98), det.diagonal)     # a hand hides a part of it
        track.reach, track.covered, track.outside = None, 0.0, False
        if det.look is not None:
            track.look = det.look if track.look is None else 0.9 * track.look + 0.1 * det.look
        if track.others:
            track.since[det.cls] += 1
            n, cls = sum(track.since.values()), main_class(track.since)
            suspects = [o.id for o in track.others if cls in classes(o.votes)]
            if n >= 15 and cls != track.expected and suspects:
                self.doubts.append([track.id, *suspects])
                track.others = []
            elif n > 90:
                track.others = []

    def _grip(self, track, det):
        """When only a part of an item is outlined and a hand is where the rest should be, that hand holds it."""
        unseen = track.size - det.diagonal
        if unseen <= 0.15 * track.size:
            return None
        grip = holding(grow(raster([det.polygon], self.size, SCALE), int(unseen * SCALE)), self.hands)
        return grip if grip.any() else None

    def _follow_hands(self, track, near_hands):
        """Grow the area where a missing object could be by everything the hand on top of it covers."""
        own = raster([track.det.polygon], self.size, SCALE)
        if track.reach is None:
            track.reach = grow(own, 1)
            for grip in track.grips:
                if grip is not None:
                    track.reach, track.covered = track.reach | grip, self.cfg.covered
            if track.before and track.time - track.returned < self.cfg.settle_seconds:
                track.reach |= track.before[0]
                track.covered = track.before[1]
        track.covered = max(track.covered, float((own & near_hands).sum() / max(1, own.sum())))
        if track.covered < self.cfg.covered:
            return
        if track.outside:
            track.reach |= near_hands
        elif not spread_by_hands(track.reach, near_hands):
            r = track.reach
            track.outside = bool(r[0].any() or r[-1].any() or r[:, 0].any() or r[:, -1].any())

    def _away(self, track, det):
        return float(np.hypot(*(det.center - track.det.center)) / max(track.size, 1.0))

    def _can_reach(self, track, det, strict=False):
        in_place = self._away(track, det) < self.cfg.near
        if in_place or track.reach is None or track.covered < self.cfg.covered:
            return in_place
        spot = raster([det.polygon], self.size, SCALE)
        if float((spot & track.reach).sum()) > self.cfg.overlap * max(1, spot.sum()):
            return True
        if strict:
            return False
        # Held at the fingertips, an item sticks out where the hand has never been. What counts is that it is the same hand.
        # The detector may outline only a part of it, so the rest of its known length may bridge the way to the hand.
        unseen = max(0.0, track.size - det.diagonal)
        return bool((holding(grow(spot, int(unseen * SCALE)), self.hands) & track.reach).any())

    def _touches_hand(self, det, near_hands):
        return (raster([det.polygon], self.size, SCALE) & near_hands).any()

    def _resolve(self, time, live, near_hands):
        c = self.cfg
        hidden = [t for t in self.tracks.values() if t.time < time] if c.hold else []
        ready, options, lost = [], {}, []
        for key, w in self.waiting.items():
            if key not in live or w.hits < 2:
                continue
            found = [t for t in hidden if GROUP[t.cls] == GROUP[w.det.cls] and self._can_reach(t, w.det)]
            w.past.update({t.id: t for t in found})
            alike = [t for t in found if classes(t.votes) & classes(w.votes)]
            unclear = found and (not alike or len({main_class(t.votes) for t in found}) > 1)
            # Whatever it is called now, something that lies exactly where an item went missing may well be that item.
            alike = alike or [t for t in found if self._away(t, w.det) < c.still]
            solid = w.solid and w.hits >= c.solid_frames and w.confidence / w.hits >= c.birth_confidence
            if unclear and not solid and w.age < 2 * c.settle_frames:
                continue
            options[key] = found if unclear and not solid else alike
            # While a hand is still on it, wait before choosing between look alikes.
            if len(options[key]) > 1 and w.age < c.settle_frames and self._touches_hand(w.det, near_hands):
                continue
            ready.append(key)
        # An object that no hand covered is still where it was, so it is nobody else's candidate.
        for key in ready:
            fixed = [t for t in options[key] if t.covered < c.covered and self._away(t, self.waiting[key].det) < c.still]
            if len(fixed) == 1:
                options[key] = fixed
                for other in ready:
                    if other != key:
                        options[other] = [t for t in options[other] if t is not fixed[0]]

        claimed = [k for k in ready if options[k]]
        if claimed:
            cost = np.full((len(claimed), len(hidden)), 1e6)
            for i, key in enumerate(claimed):
                for t in options[key]:
                    cost[i, hidden.index(t)] = np.hypot(*(self.waiting[key].det.center - t.det.center))
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] >= 1e6:
                    continue
                key, track = claimed[i], hidden[j]
                rivals = options[key]
                if len(rivals) > 1 and c.use_look:
                    track, rivals = self._by_look(self.waiting[key].det, track, rivals)
                if track.time == time:
                    continue
                if len(rivals) == 1 and not self._can_reach(track, self.waiting[key].det, strict=True):
                    # Only the hand suggests this one. Any other missing look alike may be in that hand too.
                    rivals = [track, *(t for t in hidden if t is not track and t.time < time and classes(t.votes) & classes(track.votes))]
                if len(rivals) > 1:
                    lost.append([t.id for t in rivals])
                self._attach(key, track, time, [t for t in self.waiting[key].past.values() if t is not track], main_class(track.votes))

        # An arm whose hand is not recognised for a moment can look like cutlery.
        lately = np.max(self.lately, axis=0)
        for key in ready:
            w = self.waiting.get(key)
            if w is None or options[key]:
                continue
            touching = self._touches_hand(w.det, lately)
            confidence = w.confidence / w.hits
            steady = w.rest >= c.steady_frames and confidence >= c.steady_confidence
            if not steady and (w.hits < c.birth_frames * (4 if touching else 1) or confidence < c.birth_confidence):
                continue
            others = [t.det for t in self.visible() if GROUP[t.cls] == GROUP[w.det.cls]]
            if any(box_iou(d.box, w.det.box) > 0.6 for d in others):
                continue
            if confidence < c.birth_confidence and any(self._part_of(w.det, d) for d in others):
                continue
            lost += self._birth(key, w, hidden, time)
        return lost

    def _part_of(self, det, other):
        """A faint detection on top of a known item is most likely that item, misread."""
        spot, item = raster([det.polygon], self.size, SCALE), grow(raster([other.polygon], self.size, SCALE), 1)
        return (spot & item).sum() >= 0.7 * max(1, spot.sum())

    def _birth(self, key, w, hidden, time):
        cls = main_class(w.votes)
        spot = raster([w.det.polygon], self.size, SCALE)
        still_missing = [t for t in hidden if t.time < time and GROUP[t.cls] == GROUP[cls]]
        suspects = [t for t in still_missing if classes(t.votes) & set(w.votes)]
        suspects += w.past.values()
        suspects += [t.track for t in self.trails if classes(t.track.votes) & classes(w.votes) and (t.anywhere or (t.reach & spot).any())]
        if w.origin:
            suspects.append(w.origin)
        # A neighbour that a suspect got entangled with may carry the wrong ID too.
        names = {t.id for t in suspects}
        suspects += [self.tracks[i] for pair, knot in self.knots.items() if knot.broken and pair & names for i in pair - names]
        self.count[cls] += 1
        track = Track(f"{cls}-{self.count[cls]}", cls, w.det, time)
        self.tracks[track.id] = track
        self._attach(key, track, time, still_missing, cls)
        return [[track.id, *(t.id for t in suspects)]] if suspects else []

    def _by_look(self, det, track, rivals):
        if det.look is None or any(t.look is None for t in rivals):
            return track, rivals
        scored = sorted(((float(1 - det.look @ t.look), t.id, t) for t in rivals))
        if scored[1][0] - scored[0][0] > self.cfg.look_margin:
            self.knots = {p: k for p, k in self.knots.items() if track.id not in p}
            return scored[0][2], [scored[0][2]]
        return track, rivals

    def _attach(self, key, track, time, others, expected):
        self.link = {k: t for k, t in self.link.items() if t is not track}
        self.link[key] = track
        w = self.waiting.pop(key)
        if track.reach is not None:
            track.before, track.returned = (track.reach, track.covered), time
            if track.covered >= self.cfg.covered:
                own = raster([track.det.polygon], self.size, SCALE)
                back = self._away(track, w.det) < self.cfg.still
                replaced = track.outside and (not back or time - track.time > self.cfg.settle_seconds)
                self.trails.append(Trail(track, track.reach.copy(), np.inf if replaced else time + self.cfg.trail_seconds,
                                         np.zeros_like(own) if back else own, replaced))
        self.named.append((provisional(key), track.id))
        track.path.clear()
        track.grips.clear()
        track.home, track.rest = w.first, w.rest
        track.others, track.expected, track.since = others, expected, Counter()
        self._see(track, w.det, time)
