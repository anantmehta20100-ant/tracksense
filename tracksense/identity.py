"""Stable object identity on top of ByteTrack.

ByteTrack links detections over a few frames. This layer owns the long term identity. When an object goes missing it
is kept in memory, together with the area where it could be: its last position, plus everything a hand touching that
area has covered since. When something appears, it is matched to the missing objects that could have reached that spot.
One possible object: keep its ID. Several look alike objects: assign the nearest but report all of them as uncertain.
None: it is a new object, reported as uncertain together with any missing look alike.
"""
from collections import Counter, deque
from dataclasses import dataclass, field, replace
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
    arms: set = field(default_factory=set)      # the arms that may have it
    buried: bool = False        # it vanished under a dish, not under a hand
    gone: bool = False          # its last place was seen empty
    ended: bool = False         # for things without an ID: it has been away for a while
    given: float = 0.0          # first sighting of what now carries this ID, and the state before that
    saved: "Track | None" = None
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
    start: float = 0.0                                  # when this track appeared
    born: float = 0.0                                   # time of the first and the last sighting
    time: float = 0.0
    earlier: int = 0                                    # sightings in the short tracks before this one
    split: Track | None = None                          # the item that broke into two outlines when this one appeared
    edge: bool = False                                  # it was seen at the border of the frame
    votes: Counter = field(default_factory=Counter)
    confidence: float = 0.0
    rest: int = 0                                       # sightings in a row in the same place
    first: np.ndarray | None = None                     # its box when it came to rest
    past: dict = field(default_factory=dict)            # missing objects it could have been at any time
    origin: Track | None = None                         # the ID that was taken away from it, and since when it had it
    former: tuple | None = None

    @property
    def solid(self):
        return self.votes[main_class(self.votes)] >= 0.8 * sum(self.votes.values())


@dataclass
class Arm:
    box: np.ndarray
    time: float
    mask: np.ndarray


@dataclass
class Trail:
    """Where a second object could still be that was hidden together with the one that came back."""
    track: Track
    reach: np.ndarray
    until: float
    origin: np.ndarray          # the place where the object went missing, unless it came back right there
    anywhere: bool = False      # it was out of view, so it may be another object that came back


@dataclass
class Loss:
    ids: list
    since: float                # when the doubt began
    moved: bool = True          # they may have been swapped at any moment from then on
    touched: str | None = None  # it matters only if this object touched something since then


@dataclass
class Knot:
    """Two look alikes so close together that ByteTrack may swap them."""
    places: dict                # where each one lay still before they met, or None if it was moving
    since: float
    broken: bool = False        # one of them was not seen for a moment
    told: bool = False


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


def holding(spot, hands):
    """The hand regions that touch a spot."""
    if not (spot & hands).any():
        return np.zeros_like(hands)
    _, labels = cv2.connectedComponents(hands)
    return np.isin(labels, np.unique(labels[(spot > 0) & (labels > 0)])).astype(np.uint8)


class IdentityTracker:
    def __init__(self, size=(1280, 720), config=None, matters=lambda name: False):
        self.size, self.cfg = size, config or IdentityConfig()
        self.matters = matters              # tells whether something without an ID is contaminated
        self.tracks, self.count = {}, Counter()
        self.last = self.previous = -1e9
        self.hands = raster([], size, SCALE)
        self.arms, self.arm_count = {}, 0
        self.lately = deque(maxlen=15)      # where hands were in the last frames
        self.shadows, self.starts, self.pace, self.waiting = {}, 0, 1 / 30, {}
        self._restart()

    def _restart(self):
        c = self.cfg
        args = SimpleNamespace(track_high_thresh=c.high, track_low_thresh=c.low, new_track_thresh=c.high,
                               track_buffer=c.buffer, match_thresh=c.match, fuse_score=True)
        self.byte = {0: BYTETracker(args), 1: BYTETracker(args)}
        self.link, self.waiting, self.trails, self.doubts, self.knots = {}, {}, [], [], {}
        self.steps, self.named, self.expired, self.losses = 0, [], [], []
        self.starts += 1

    def interrupted(self):
        """The view was gone for a while. Everything may have been moved, so nothing continues by position alone."""
        for key, w in self.waiting.items():
            self._fade(key, w)
        ended = [(name, t.time) for name, t in self.shadows.items() if not t.ended]
        self._restart()
        self.expired = ended
        for t in [*self.tracks.values(), *self.shadows.values()]:
            t.visible, t.covered, t.outside, t.before, t.ended = False, 1.0, True, None, True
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
        if 0 < time - self.last < 0.5:
            self.pace += 0.1 * (time - self.last - self.pace)
        self.hands = near_hands = grow(raster([d.polygon for d in detections if GROUP[d.cls] == 2], self.size, SCALE), c.hand_margin)
        self.lately.append(self.hands)
        self._follow_arms([d for d in detections if GROUP[d.cls] == 2], time)
        self.previous, live = self.last, {}
        self.steps, self.named, self.expired = self.steps + 1, [], []
        for group, tracker in self.byte.items():
            dets = [d for d in detections if GROUP[d.cls] == group]
            for row in tracker.update(ByteBoxes(dets, c.pad)):
                live[group, int(row[4])] = dets[int(row[-1])]
        self._bridge(live, detections, time)

        gone = [t for t in self.tracks.values() if t.time < self.last]
        for key, det in live.items():
            track = self.link.get(key)
            if track and track.time == time:
                continue
            if track and c.hold and self._mistrust(track, det, gone):
                track.visible = False
                del self.link[key]
                self.waiting[key] = w = Candidate(det, start=time, born=time)
                if track not in gone and det.cls not in classes(track.votes):
                    # The ID was wrong from the start, so everything since then belongs to this item under its next ID.
                    w.origin, w.born = track, track.given
                    self.named.append((track.id, self.provisional(key), track.given))
                    if track.saved:
                        old = track.saved
                        track.det, track.time, track.votes, track.size = old.det, old.time, old.votes, old.size
                        track.reach, track.covered, track.outside, track.gone = old.reach, old.covered, old.outside, old.gone
                elif track.saved and time - track.given < 3.0:
                    w.former = track, track.given       # it moved on, or that ID was wrong from the start
                track = None
            if track:
                self._see(track, det, time)
                continue
            w = self.waiting.setdefault(key, Candidate(det, start=time, born=time))
            w.det, w.hits, w.seen, w.time = det, w.hits + 1, self.steps, time
            w.edge |= self._at_edge(det)
            w.votes[det.cls] += det.confidence
            w.confidence += det.confidence
            if w.first is None or box_iou(w.first, det.box) < 0.6:
                w.first, w.rest = det.box, 0
            w.rest += 1

        for w in self.waiting.values():
            if w.hits == 1 and w.seen == self.steps:
                w.split = next((t for t in self._seen_with(w) if t.det.diagonal < 0.85 * t.size and any(self._part_of(w.det, d) for d in t.path)), None)
        self._chain()
        known = {(g, t.track_id) for g, b in self.byte.items() for t in (*b.tracked_stracks, *b.lost_stracks)}
        for key in [k for k in self.link if k not in known]:
            self.link.pop(key)
        linked = {t.id for t in self.link.values()}
        for t in self.tracks.values():
            t.visible &= t.time == time or t.id in linked
        for key in list(self.waiting):
            self.waiting[key].age += 1
            if key not in known:
                self._fade(key, self.waiting.pop(key))
        for name, t in self.shadows.items():
            if not t.ended and time - t.time > 1.0:
                t.ended = True
                self.expired.append((name, t.time))
        self._thin_out()
        for t in [*self.tracks.values(), *self.shadows.values()]:
            if t.time < time:
                self._follow_hands(t, near_hands, time)
        self.trails = [t for t in self.trails if t.until > time]
        for t in self.trails:
            spread_by_hands(t.reach, near_hands)
            if (t.origin & near_hands).any():
                t.until = max(t.until, time + c.trail_seconds)
        self.last = time
        lost = self._resolve(time, live, near_hands)
        lost += self.doubts
        lost += self._untie(time, lost)
        self.doubts, self.losses = [], []
        for ids in dict.fromkeys(tuple(sorted(set(x.ids))) for x in lost):
            same = [x for x in lost if set(x.ids) == set(ids)]
            firm = [x for x in same if not x.touched] or same
            self.losses.append(Loss(list(ids), min(x.since for x in same), any(x.moved for x in same), firm[0].touched))
        known = [[i for i in x.ids if i in self.tracks] for x in self.losses if not x.touched]
        return [ids for ids in known if len(ids) > 1]

    def frames(self, count):
        """Counts are meant for 30 frames per second. A slower video needs fewer, but at least a few."""
        return count if self.pace < 0.04 else min(count, max(4, round(count / 30 / self.pace)))

    def provisional(self, key):
        return f"?{self.starts}-{key[0]}-{key[1]}"

    def settle(self, name):
        """The user pointed at this object, so it does not matter any more what it was before."""
        track = self.tracks[name]
        if track.time == self.last:
            self.trails = [t for t in self.trails if t.track is not track]
            track.others = []

    def _fade(self, key, w):
        """Something vanished before it got an ID. Remember it, because it may have touched the source."""
        if w.hits >= 3:
            name = self.provisional(key)
            self.shadows[name] = Track(name, main_class(w.votes), w.det, w.time, w.votes, False, w.det.diagonal, given=w.born)

    def _bridge(self, live, detections, time):
        """At a low frame rate a carried item moves further between two frames than ByteTrack follows. If there is only one
        way to explain what turned up nearby, it is that item."""
        if not self.cfg.hold or not 0 < time - self.last < 0.5:
            return
        # A link that leads to another class may have jumped to the item that was just put there.
        odd = [k for k, d in live.items() if k in self.link and d.cls not in classes(self.link[k].votes)]
        seen = {self.link[k].id: (self.link[k], d) for k, d in live.items() if k in self.link and k not in odd}
        robbed = {self.link[k].id: live[k] for k in odd}
        moved = [o for o, d in seen.values() if box_iou(o.det.box, d.box) < 0.5]
        lost = [t for t in self.tracks.values() if t.id not in seen]
        linked = [d for k, d in live.items() if k not in odd and (k in self.link or k in self.waiting)]
        loose = [d for d in detections if GROUP[d.cls] != 2 and d.confidence >= self.cfg.high and not any(d is x for x in linked)]
        far = 1.6 * self.size[0] * (time - self.last)
        near = lambda t, d: np.hypot(*(d.center - t.det.center)) < far and GROUP[t.cls] == GROUP[d.cls]
        for t in [t for t in lost if t.time == self.last]:
            found = [d for d in loose if near(t, d) and d is not robbed.get(t.id)]
            if len(found) != 1 or found[0].cls not in classes(t.votes) or not self._touches_hand(found[0], self.hands):
                continue
            det = found[0]
            if any(o is not t and det.cls in classes(o.votes) and (o.time == self.last and near(o, det) or self._can_reach(o, det)) for o in lost):
                continue
            if any(GROUP[o.cls] == GROUP[det.cls] and near(o, det) for o in moved):
                continue
            self.link = {k: o for k, o in self.link.items() if o is not t}
            for k, d in live.items():
                if d is det:
                    self.link[k] = t
            self._see(t, det, time)

    def _thin_out(self):
        """Forget old things without an ID, but not that one of their kind was contaminated."""
        for name in list(self.shadows)[:-20]:
            t = self.shadows[name]
            if not t.ended:
                continue
            if self.matters(name):
                other = next((o for n, o in self.shadows.items() if n != name and o.ended and o.cls == t.cls and self.matters(n)), None)
                if other is None:
                    continue
                other.votes.update(t.votes)
                other.reach, other.covered, other.outside = other.reach | t.reach, max(other.covered, t.covered), other.outside or t.outside
            del self.shadows[name]

    def _at_edge(self, det):
        return bool((det.box[:2] <= 2).any() or (det.box[2:] >= np.array(self.size) - 2).any())

    def _chain(self):
        """A fast item without an ID breaks into several short tracks. What the last one touched goes on to the next."""
        fresh = [(k, w) for k, w in self.waiting.items() if w.hits == 1 and w.seen == self.steps and not w.origin]
        pairs = []
        for key, w in fresh:
            old = [(self.provisional(k), o.det, o.votes, o.time, k) for k, o in self.waiting.items() if o.seen < self.steps and k[0] == key[0]]
            old += [(n, t.det, t.votes, t.time, None) for n, t in self.shadows.items() if not t.ended and GROUP[t.cls] == key[0]]
            for name, det, votes, seen, waiting in old:
                gap = w.time - seen
                far = np.hypot(*(w.det.center - det.center)) / max(w.det.diagonal, det.diagonal)
                spot = raster([det.polygon], self.size, SCALE)
                hidden = (spot & self.hands).sum() >= 0.6 * max(1, spot.sum())
                if gap <= 0.4 and far < 1.5 * max(1, gap / 0.17) and w.det.cls in classes(votes) and not hidden:
                    pairs.append((far, key, name, waiting))
        done = set()
        for _, key, name, waiting in sorted(pairs, key=lambda p: p[0]):
            if key in done or name in done:
                continue
            done |= {key, name}
            w, o = self.waiting[key], self.waiting.pop(waiting, None) if waiting else None
            t = self.shadows.pop(name, None)
            self.named.append((name, self.provisional(key), -1e9))
            w.born = o.born if o else t.given
            if o:
                w.earlier, w.edge = o.hits + o.earlier, w.edge or o.edge
                w.past.update(o.past)

    def candidates(self):
        """Things seen now that have no ID yet."""
        return {self.provisional(k): w.det for k, w in self.waiting.items() if w.seen == self.steps and not self._piece(w)}

    def _seen_with(self, w):
        return [t for t in self.tracks.values() if t.visible and t.time == w.time and GROUP[t.cls] == GROUP[w.det.cls]]

    def _piece(self, w):
        """A second outline of an item that is in view anyway: a faint one on top of it, or the other half of it."""
        items = self._seen_with(w)
        sure, c = w.confidence / w.hits, self.cfg
        steady = GROUP[w.det.cls] == 1 and w.rest >= self.frames(c.steady_frames) and sure >= c.steady_confidence
        if sure < c.birth_confidence and not steady and any(self._part_of(w.det, t.det) for t in items):
            return True
        if w.split not in items:
            return False
        a, b = w.det.box, w.split.det.box
        return bool(np.hypot(*(np.maximum(a[2:], b[2:]) - np.minimum(a[:2], b[:2]))) < 1.1 * w.split.size)

    def _untie(self, time, lost):
        """When two look alikes met and part again, the one that lay still must still lie there. Otherwise they may be swapped."""
        c, out = self.cfg, []
        if not c.hold:
            return out
        for x in lost:
            for pair in [p for p in self.knots if p <= set(x.ids)]:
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
                        self.knots[pair] = Knot({t.id: t.anchor[0] if t.anchor and self.steps - t.anchor[1] <= 12 else None for t in (a, b)}, time, not seen)
                    continue
                knot.broken |= not seen
                late = a if a.time < b.time else b
                lay = knot.places[late.id]
                if not seen and not knot.told and GROUP[a.cls] == 1 and 0.3 < time - late.time < 1 and (lay is None or not self._at(late, lay)):
                    # A dish on the move vanished right at another one, so it may stand on top of that one now.
                    knot.told = True
                    out.append(Loss([a.id, b.id], knot.since))
                if not seen or (near and min(a.rest, b.rest) < self.frames(c.settle_frames)):
                    continue
                del self.knots[pair]
                if self._maybe_swapped(knot, a, b):
                    out.append(Loss([a.id, b.id], knot.since))
        return out

    def _close(self, a, b):
        pa, pb = (self.cfg.pad * t.size / 2 + (np.hypot(*(t.path[-1].center - t.path[-2].center)) if t.time < self.last and len(t.path) > 1 else 0)
                  for t in (a, b))
        return bool((a.det.box[:2] - pa < b.det.box[2:] + pb).all() and (b.det.box[:2] - pb < a.det.box[2:] + pa).all())

    def _at(self, track, box):
        return np.hypot(*(track.det.center - (box[:2] + box[2:]) / 2)) < self.cfg.still * max(track.size, 1.0)

    def _maybe_swapped(self, knot, a, b):
        at = self._at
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
                # Remember where it was before the jump. It may also have moved fast and still be the same.
                track.reach = grow(raster([det.polygon, *(d.polygon for d in track.path)], self.size, SCALE), 1)
                track.det, track.covered, track.buried = track.path[0], self.cfg.covered, False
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
        track.reach, track.covered, track.outside, track.arms, track.gone = None, 0.0, False, set(), False
        if det.look is not None:
            track.look = det.look if track.look is None else 0.9 * track.look + 0.1 * det.look
        if track.others:
            track.since[det.cls] += 1
            n, cls = sum(track.since.values()), main_class(track.since)
            suspects = [o.id for o in track.others if cls in classes(o.votes)]
            if n >= 15 and cls != track.expected and suspects:
                self.doubts.append(Loss([track.id, *suspects], track.given, False))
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

    def _follow_hands(self, track, near_hands, time):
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
            moved = np.hypot(*(track.path[-1].center - track.path[0].center)) if track.path else 0
            dish = own & self._dishes(track)
            track.buried = dish.sum() >= max(0.3 * own.sum(), (own & near_hands).sum())
            if self._at_edge(track.det) and moved > 0.05 * track.size:
                track.covered, track.outside = 1.0, True        # it left the frame after the hand that pulled it out
        track.covered = max(track.covered, float((own & near_hands).sum() / max(1, own.sum())))
        if not track.gone and time - track.time > 0.2 and not (own & near_hands).any():
            # A dish is too big to be missed at a place that is in plain view.
            touched = track.covered >= 0.3 or GROUP[track.cls] == 1 and (track.covered > 0 or track.buried)
            track.gone = bool(touched) and (own & self._dishes(track)).sum() < 0.3 * own.sum()
        if track.covered < self.cfg.covered:
            return
        if track.outside:
            track.reach |= near_hands
            return
        spread_by_hands(track.reach, near_hands)
        track.arms |= {i for i, arm in self.arms.items() if arm.time == time and (arm.mask & track.reach).any()}
        track.outside = any(i not in self.arms for i in track.arms)

    def _dishes(self, track):
        dets = [t.det for t in self.tracks.values() if t is not track and t.time >= self.last] + [w.det for w in self.waiting.values() if w.seen == self.steps]
        return raster([d.polygon for d in dets if GROUP[d.cls] == 1], self.size, SCALE)

    def _follow_arms(self, hands, time):
        """Tell arms apart, to notice when one of several leaves the picture and may have taken something with it."""
        middle, reach = lambda b: (b[:2] + b[2:]) / 2, lambda b: np.hypot(*(b[2:] - b[:2])) / 2
        masks = [grow(raster([d.polygon], self.size, SCALE), self.cfg.hand_margin) for d in hands]
        near = sorted((float(np.hypot(*(middle(d.box) - middle(arm.box)))), i, k) for i, arm in self.arms.items() for k, d in enumerate(hands))
        taken, found = set(), set()
        for far, i, k in near:
            if i not in taken and k not in found and far < max(reach(hands[k].box), reach(self.arms[i].box)):
                taken.add(i)
                found.add(k)
                self.arms[i] = Arm(hands[k].box, time, masks[k])
        for k, d in enumerate(hands):
            if k not in found:
                self.arm_count += 1
                self.arms[self.arm_count] = Arm(d.box, time, masks[k])
        for i, arm in list(self.arms.items()):
            size = np.prod(arm.box[2:] - arm.box[:2])
            if i not in taken and any(np.prod(np.clip(np.minimum(arm.box[2:], d.box[2:]) - np.maximum(arm.box[:2], d.box[:2]), 0, None)) > 0.7 * size for d in hands):
                arm.time = time         # two arms seen as one
            if time - arm.time > 0.15:
                del self.arms[i]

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
            if key not in live or w.hits < 2 or self._piece(w):
                continue
            found = [t for t in hidden if not self._met(t, w) and GROUP[t.cls] == GROUP[w.det.cls] and (self._can_reach(t, w.det) or t.outside and w.edge)]
            w.past.update({t.id: t for t in found})
            alike = [t for t in found if classes(t.votes) & classes(w.votes)]
            unclear = found and (not alike or len({main_class(t.votes) for t in found}) > 1)
            # Whatever it is called now, something that lies exactly where an item went missing may well be that item.
            alike = alike or [t for t in found if self._away(t, w.det) < c.still]
            solid = w.solid and w.hits >= self.frames(c.solid_frames) and w.confidence / w.hits >= c.birth_confidence
            if unclear and not solid and w.age < 2 * self.frames(c.settle_frames):
                continue
            options[key] = found if unclear and not solid else alike
            # While a hand is still on it, wait before choosing between look alikes.
            if len(options[key]) > 1 and w.age < self.frames(c.settle_frames) and self._touches_hand(w.det, near_hands):
                continue
            ready.append(key)
        ghosts = {key: self._ghosts(self.waiting[key]) for key in ready}
        # An object that no hand covered is still where it was, so it is nobody else's candidate.
        for key in ready:
            fixed = [t for t in options[key] if t.covered < c.covered and self._away(t, self.waiting[key].det) < c.still]
            if len(fixed) == 1:
                options[key] = fixed
                for other in ready:
                    if other != key:
                        options[other] = [t for t in options[other] if t is not fixed[0]]

        misfits = []            # items that get their ID back now, but look like something else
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
                rivals = [*rivals, *(t for t in ghosts[key] if t.outside or self._can_reach(t, self.waiting[key].det))]
                if len(rivals) > 1:
                    former = self.waiting[key].former
                    since = former[1] if former and former[0] in rivals else self.waiting[key].born
                    lost.append(Loss([t.id for t in rivals], since - 1e-6))
                if main_class(self.waiting[key].votes) not in classes(track.votes):
                    misfits.append(track)
                self._attach(key, track, time, [t for t in self.waiting[key].past.values() if t is not track], main_class(track.votes))

        # An arm whose hand is not recognised for a moment can look like cutlery.
        lately = np.max(self.lately, axis=0)
        for key in ready:
            w = self.waiting.get(key)
            if w is None or options[key]:
                continue
            touching = self._touches_hand(w.det, lately)
            confidence = w.confidence / w.hits
            steady = w.rest >= self.frames(c.steady_frames) and confidence >= c.steady_confidence
            if not steady and (w.hits + w.earlier < self.frames(c.birth_frames * (4 if touching else 1)) or confidence < c.birth_confidence):
                continue
            others = [t.det for t in self.visible() if GROUP[t.cls] == GROUP[w.det.cls]]
            if any(box_iou(d.box, w.det.box) > 0.6 for d in others):
                continue
            lost += self._birth(key, w, [*hidden, *ghosts[key]], misfits, time)
        return lost

    def _met(self, track, w):
        """Two things seen in different places at the same moment are two things."""
        return track.time >= w.start and box_iou(track.det.box, w.first) < 0.1

    def _ghosts(self, w):
        """Things that vanished before they had an ID, and that this could be."""
        found = [t for t in self.shadows.values() if not self._met(t, w) and GROUP[t.cls] == GROUP[w.det.cls] and t.time < w.time]
        return [t for t in found if classes(t.votes) & set(w.votes) or self._can_reach(t, w.det) or t.outside and w.edge]

    def _part_of(self, det, other):
        """A faint detection on top of a known item is most likely that item, misread."""
        spot, item = raster([det.polygon], self.size, SCALE), grow(raster([other.polygon], self.size, SCALE), 1)
        return (spot & item).sum() >= 0.7 * max(1, spot.sum())

    def _birth(self, key, w, hidden, misfits, time):
        cls = main_class(w.votes)
        spot = raster([w.det.polygon], self.size, SCALE)
        still_missing = [t for t in hidden if t.time < time and not self._met(t, w) and GROUP[t.cls] == GROUP[cls]]
        suspects = [t for t in still_missing if classes(t.votes) & set(w.votes) or t.id in self.shadows]
        still_missing = [t for t in still_missing if t.id in self.tracks]
        suspects += [*w.past.values(), *(t for t in misfits if classes(t.votes) & set(w.votes))]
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
        return [Loss([track.id, *(t.id for t in suspects)], w.born - 1e-6)] if suspects else []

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
        cls = main_class(w.votes)
        if w.former and w.former[0] is not track:
            self.doubts.append(Loss([w.former[0].id, track.id], w.former[1] - 1e-6, False, w.former[0].id))
        track.saved, track.given = replace(track, votes=track.votes.copy(), saved=None) if track.time < time else None, w.born
        if track.votes and cls not in classes(track.votes):
            # It came back exactly in place under another name. Accept the new name too.
            track.votes[cls] += 0.3 * sum(track.votes.values())
            track.recent.clear()
        if track.reach is not None:
            track.before, track.returned = (track.reach, track.covered), time
            if track.covered >= self.cfg.covered:
                own = raster([track.det.polygon], self.size, SCALE)
                back = self._away(track, w.det) < self.cfg.still
                replaced = track.outside and (not back or time - track.time > self.cfg.settle_seconds)
                self.trails = [t for t in self.trails if t.track is not track or not t.anywhere or not replaced]
                self.trails.append(Trail(track, track.reach.copy(), np.inf if replaced else time + self.cfg.trail_seconds,
                                         np.zeros_like(own) if back else own, replaced))
        self.named.append((self.provisional(key), track.id, -1e9))
        track.path.clear()
        track.grips.clear()
        track.home, track.rest = w.first, w.rest
        track.others, track.expected, track.since = others, expected, Counter()
        self._see(track, w.det, time)
