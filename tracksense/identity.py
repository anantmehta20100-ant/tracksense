"""Stable object identity on top of ByteTrack.

ByteTrack links detections over a few frames. This layer owns the long term identity. When a track ends, the
object is kept in memory as hidden, together with the area where it could be: its last position, plus everything
a hand touching that area has covered since. When a new track starts, it is matched to the hidden objects that
could have reached that spot. One possible object: keep its ID. Several look alike objects: assign the nearest
but report all of them as uncertain. None: it is a new object.
"""
from collections import Counter
from dataclasses import dataclass, field
from types import SimpleNamespace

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
    buffer: int = 4             # frames before a missing track ends and the object counts as hidden
    hold: bool = True           # remember hidden objects and use hands to explain where they went
    birth_frames: int = 5       # sightings before a new object is announced
    birth_confidence: float = 0.45
    settle_frames: int = 12     # how long a track that still touches a hand may wait before it gets an ID
    hand_margin: int = 2        # cells of 8 px added around hands
    near: float = 0.45          # reachable distance without a hand, as a share of object size
    covered: float = 0.75       # an object never covered more than this cannot have been moved unseen
    use_look: bool = False      # let appearance settle an ambiguous match
    look_margin: float = 0.08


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
    look: np.ndarray | None = None


@dataclass
class Candidate:
    det: Detection
    hits: int = 0
    age: int = 0
    votes: Counter = field(default_factory=Counter)
    confidence: float = 0.0


class ByteBoxes:
    """The minimal results interface BYTETracker reads."""

    def __init__(self, dets):
        self.conf = np.array([d.confidence for d in dets], np.float32)
        self.cls = np.array([GROUP[d.cls] for d in dets], np.float32)
        b = np.array([d.box for d in dets], np.float32).reshape(-1, 4)
        self.xywh = np.concatenate([(b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2]], 1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, i):
        out = object.__new__(ByteBoxes)
        out.conf, out.cls, out.xywh = self.conf[i], self.cls[i], self.xywh[i]
        return out


def grow(mask, cells):
    import cv2
    return cv2.dilate(mask, np.ones((2 * cells + 1, 2 * cells + 1), np.uint8)) if cells else mask


class IdentityTracker:
    def __init__(self, size=(1280, 720), config=None):
        self.size, self.cfg = size, config or IdentityConfig()
        self.reset()

    def reset(self):
        c = self.cfg
        args = SimpleNamespace(track_high_thresh=c.high, track_low_thresh=c.low, new_track_thresh=c.high,
                               track_buffer=c.buffer, match_thresh=c.match, fuse_score=True)
        self.byte = {0: BYTETracker(args), 1: BYTETracker(args)}
        self.link = {}
        self.waiting = {}
        self.tracks = {}
        self.count = Counter()

    def visible(self):
        return [t for t in self.tracks.values() if t.visible]

    def step(self, time, detections):
        """Advance one frame. Returns groups of IDs whose identity can no longer be told apart."""
        c = self.cfg
        hands = raster([d.polygon for d in detections if GROUP[d.cls] == 2], self.size, SCALE)
        near_hands = grow(hands, c.hand_margin)
        live = {}
        for group, tracker in self.byte.items():
            dets = [d for d in detections if GROUP[d.cls] == group]
            for row in tracker.update(ByteBoxes(dets)):
                live[group, int(row[4])] = dets[int(row[-1])]

        for key, det in live.items():
            if key in self.link:
                self._see(self.link[key], det, time)
            else:
                w = self.waiting.setdefault(key, Candidate(det))
                w.det, w.hits = det, w.hits + 1
                w.votes[det.cls] += det.confidence
                w.confidence += det.confidence

        known = {(g, t.track_id) for g, b in self.byte.items() for t in (*b.tracked_stracks, *b.lost_stracks)}
        for key in [k for k in self.link if k not in known]:
            self._hide(self.link.pop(key))
        for key in list(self.waiting):
            self.waiting[key].age += 1
            if key not in known:
                del self.waiting[key]
        for t in self.tracks.values():
            if not t.visible:
                self._follow_hands(t, hands, near_hands)
        return self._resolve(time, near_hands)

    def _see(self, track, det, time):
        track.det, track.time, track.visible = det, time, True
        track.votes[det.cls] += det.confidence
        track.size = max(track.size * 0.98, det.diagonal)
        track.reach, track.covered = None, 0.0
        if det.look is not None:
            track.look = det.look if track.look is None else 0.9 * track.look + 0.1 * det.look

    def _hide(self, track):
        track.visible = False
        track.reach = grow(raster([track.det.polygon], self.size, SCALE), 1)

    def _follow_hands(self, track, hands, near_hands):
        import cv2
        own = raster([track.det.polygon], self.size, SCALE)
        track.covered = max(track.covered, float((own & near_hands).sum() / max(1, own.sum())))
        if near_hands.any() and (near_hands & track.reach).any():
            _, labels = cv2.connectedComponents(near_hands)
            touching = np.unique(labels[(track.reach > 0) & (labels > 0)])
            track.reach |= np.isin(labels, touching).astype(np.uint8)

    def _can_reach(self, track, det):
        size = max(track.size, 1.0)
        in_place = np.hypot(*(det.center - track.det.center)) < self.cfg.near * size
        if track.covered < self.cfg.covered:
            return in_place
        spot = raster([det.polygon], self.size, SCALE)
        return in_place or float((spot & track.reach).sum()) > 0.5 * max(1, spot.sum())

    def _resolve(self, time, near_hands):
        c = self.cfg
        ready, lost = [], []
        for key, w in self.waiting.items():
            if w.hits < 2:
                continue
            spot = raster([w.det.polygon], self.size, SCALE)
            if (spot & near_hands).any() and w.age < c.settle_frames:
                continue
            ready.append(key)
        hidden = [t for t in self.tracks.values() if not t.visible] if c.hold else []
        options = {}
        for key in ready:
            w = self.waiting[key]
            cls = w.votes.most_common(1)[0][0]
            found = [t for t in hidden if GROUP[t.cls] == GROUP[cls] and self._can_reach(t, w.det)]
            options[key] = [t for t in found if t.cls == cls] or found
        # An object that was never really covered is still where it was, so it is nobody else's candidate.
        for key in ready:
            fixed = [t for t in options[key] if t.covered < c.covered]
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
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if cost[i, j] >= 1e6:
                    continue
                key, track = claimed[i], hidden[j]
                rivals = [t for t in options[key] if t.cls == track.cls]
                if len(rivals) > 1 and c.use_look:
                    track, rivals = self._by_look(self.waiting[key].det, track, rivals)
                if track.visible:
                    continue
                if len(rivals) > 1:
                    lost.append(sorted(t.id for t in rivals))
                self._attach(key, track, time)

        for key in ready:
            w = self.waiting.get(key)
            if w is None or options[key]:
                continue
            touching = (raster([w.det.polygon], self.size, SCALE) & near_hands).any()
            if w.hits < c.birth_frames * (4 if touching else 1) or w.confidence / w.hits < c.birth_confidence:
                continue
            if any(GROUP[t.cls] == GROUP[w.det.cls] and box_iou(t.det.box, w.det.box) > 0.6 for t in self.visible()):
                continue
            cls = w.votes.most_common(1)[0][0]
            self.count[cls] += 1
            track = Track(f"{cls}-{self.count[cls]}", cls, w.det, time)
            missing = [t.id for t in hidden if t.cls == cls and not t.visible]
            self.tracks[track.id] = track
            self._attach(key, track, time)
            if missing:
                lost.append(sorted([track.id, *missing]))
        return [list(ids) for ids in dict.fromkeys(map(tuple, lost))]

    def _by_look(self, det, track, rivals):
        if det.look is None or any(t.look is None for t in rivals):
            return track, rivals
        scored = sorted(((float(1 - det.look @ t.look), t.id, t) for t in rivals))
        if scored[1][0] - scored[0][0] > self.cfg.look_margin:
            return scored[0][2], [scored[0][2]]
        return track, rivals

    def _attach(self, key, track, time):
        self.link[key] = track
        self._see(track, self.waiting.pop(key).det, time)
