"""Decide when two tracked objects touch, from the distance between their outlines over several frames.

A top down camera cannot see height, so an object held just above another looks the same as a touch.
Every contact therefore carries a confidence, and it is a heuristic score, not a probability.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .detect import raster
from .graph import HANDS

REFERENCE_WIDTH = 1280


@dataclass
class ContactConfig:
    on: float = 3.0            # outlines this close count as near, in pixels at 1280 wide
    off: float = 9.0           # outlines further than this count as apart
    start: float = 0.20        # seconds of near frames needed to confirm a contact
    end: float = 0.25          # seconds of apart frames needed to end it
    share: float = 0.7         # share of recent frames that must be near


def outline_gap(a, b, reach=40.0, scale=0.5):
    """(distance, overlap depth) between two lists of polygons in pixels, distance capped at reach."""
    pa, pb = np.concatenate(a), np.concatenate(b)
    lo = np.maximum(pa.min(0), pb.min(0)) - reach
    hi = np.minimum(pa.max(0), pb.max(0)) + reach
    if (hi - lo).min() <= 0:
        return reach, 0.0
    size = np.ceil((hi - lo) * scale).astype(int) + 1
    masks = []
    for polygons in (a, b):
        m = np.zeros((size[1], size[0]), np.uint8)
        for p in polygons:
            cv2.fillPoly(m, [np.round((p - lo) * scale).astype(np.int32)], 1)
        masks.append(m)
    if not masks[0].any() or not masks[1].any():
        return reach, 0.0
    both = masks[0] & masks[1]
    if both.any():
        return 0.0, float(cv2.distanceTransform(np.pad(both, 1), cv2.DIST_L2, 5).max()) / scale
    d = cv2.distanceTransform(1 - masks[0], cv2.DIST_L2, 5)
    return min(reach, max(0.0, float(d[masks[1] > 0].min()) / scale - 1 / scale)), 0.0


@dataclass
class Pair:
    near: list = field(default_factory=list)
    apart_since: float | None = None
    active: bool = False
    seen: tuple = (0, 0.0)          # step number and time of the last observation
    outlines: dict | None = None    # both outlines when they were last near


class ContactDetector:
    def __init__(self, size=(1280, 720), config=None):
        self.cfg, self.size = config or ContactConfig(), size
        self.unit = size[0] / REFERENCE_WIDTH
        self.pairs, self.steps, self.late = {}, 0, []

    def forget(self, ids):
        """Drop everything about these objects. Returns the pairs that were in contact."""
        gone = [p for p in self.pairs if set(p) & set(ids)]
        return [p for p in gone if self.pairs.pop(p).active]

    def rename(self, old, new):
        """Something without an ID got one, so its contacts go on under the new name. Older ones of the new name end.
        Returns those with the time from which they were seen again, if they were."""
        ended = []
        for pair in [p for p in self.pairs if old in p]:
            state = self.pairs.pop(pair)
            other = pair[0] if pair[1] == old else pair[1]
            if other != new:
                key = tuple(sorted((new, other)))
                past = self.pairs.get(key)
                if past and past.active:
                    ended.append((*key, state.near[0][0] if state.near else np.inf))
                elif past and past.near and state.near and not state.active and 0 <= state.near[0][0] - past.seen[1] <= 0.4:
                    state.near = [n for n in past.near if n[0] < state.near[0][0]] + state.near
                    if self._long_enough(state.near):
                        self.late.append(self._begin(key, state))
                self.pairs[key] = state
        return ended

    def step(self, time, shapes, assumed=(), veiled=()):
        """shapes = {id: ([polygons], confidence)} for objects seen now. Returns (started, ended).

        started = [(a, b, start time, confidence)], ended = [(a, b, end time)].
        A contact is neither started nor ended while one of the two objects is hidden, with one exception:
        assumed = pairs that must be touching although one is hidden, for example an object inside a hand.
        veiled = objects partly covered by a hand. Their outline shrinks without them moving."""
        self.steps += 1
        started, ended, self.late = self.late, [], []
        ids = sorted(shapes)
        views = {}
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                gap, depth = outline_gap(shapes[a][0], shapes[b][0], 40 * self.unit)
                views[a, b] = gap / self.unit, depth, min(shapes[a][1], shapes[b][1])
        for pair in assumed:
            views[tuple(sorted(pair))] = 0.0, 6 * self.unit, 0.5
        for a, b in self.pairs:
            # Hands out of view touch nothing. Any other missing object pauses the contact.
            if HANDS in (a, b) and HANDS not in shapes and (a if b == HANDS else b) in shapes:
                views[a, b] = 40.0, 0.0, 0.5
        for (a, b), (gap, depth, sure) in views.items():
            self._update(time, a, b, gap, depth, sure, shapes, veiled, started, ended)
        return started, ended

    def _update(self, time, a, b, gap, depth, sure, shapes, veiled, started, ended):
        c = self.cfg
        pair = self.pairs.get((a, b))
        if pair is None:
            if gap > c.on:
                return
            pair = self.pairs[a, b] = Pair(seen=(self.steps, time))
        if self.steps - pair.seen[0] > 3 and time - pair.seen[1] > 0.15:
            pair.near, pair.apart_since = [], None
        pair.seen = self.steps, time
        if gap <= c.on and a in shapes and b in shapes:
            pair.outlines = {a: shapes[a][0], b: shapes[b][0]}
        if pair.active:
            if gap <= c.off or ({a, b} & set(veiled) and self._unmoved(pair, a, b, shapes)):
                pair.apart_since = None
            elif pair.apart_since is None:
                pair.apart_since = time
            elif time - pair.apart_since >= c.end:
                ended.append((a, b, pair.apart_since))
                del self.pairs[a, b]
            return
        pair.near.append((time, gap <= c.on, depth, sure))
        while pair.near and not pair.near[0][1]:
            pair.near.pop(0)
        if not pair.near:
            del self.pairs[a, b]
            return
        if self._share(pair.near) < c.share:
            pair.near = pair.near[1:]
        elif gap <= c.on and self._long_enough(pair.near):
            started.append(self._begin((a, b), pair))

    def _share(self, near):
        """Share of the latest frames in which they were near."""
        recent = [n for n in near if n[0] >= near[-1][0] - 2 * self.cfg.start]
        return sum(n[1] for n in recent) / len(recent)

    def _long_enough(self, near):
        hits = [n[0] for n in near if n[1]]
        return self._share(near) >= self.cfg.share and hits[-1] - hits[0] >= self.cfg.start

    def _begin(self, key, pair):
        pair.active, pair.apart_since = True, None
        hits = [n for n in pair.near if n[1]]
        deep = np.median([n[2] for n in hits]) / self.unit
        score = 0.45 + 0.35 * min(1.0, deep / 12) + 0.20 * self._share(pair.near)
        return *key, pair.near[0][0], round(float(score * min(1.0, 0.3 + np.mean([n[3] for n in hits]))), 2)

    def _unmoved(self, pair, a, b, shapes):
        """True when both outlines still lie inside the ones from the last touch, so they only look smaller."""
        if HANDS in (a, b) or pair.outlines is None or a not in shapes or b not in shapes:
            return False
        for obj in (a, b):
            if obj not in pair.outlines:
                return False
            new, old = raster(shapes[obj][0], self.size, 1 / 8), raster(pair.outlines[obj], self.size, 1 / 8)
            if (new & cv2.dilate(old, np.ones((3, 3), np.uint8))).sum() < 0.95 * new.sum():
                return False
        return True
