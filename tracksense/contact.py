"""Decide when two tracked objects touch, from the distance between their outlines over several frames.

A top down camera cannot see height, so an object held just above another looks the same as a touch.
Every contact therefore carries a confidence, and it is a heuristic score, not a probability.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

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
    depth: float = 0.0


class ContactDetector:
    def __init__(self, size=(1280, 720), config=None):
        self.cfg = config or ContactConfig()
        self.unit = size[0] / REFERENCE_WIDTH
        self.pairs = {}

    def reset(self):
        self.pairs = {}

    def step(self, time, shapes):
        """shapes = {id: ([polygons], confidence)} for objects seen now. Returns (started, ended).

        started = [(a, b, start time, confidence)], ended = [(a, b, end time)].
        A contact is neither started nor ended while one of the two objects is hidden."""
        c = self.cfg
        started, ended = [], []
        ids = sorted(shapes)
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                gap, depth = outline_gap(shapes[a][0], shapes[b][0], 40 * self.unit)
                gap /= self.unit
                pair = self.pairs.get((a, b))
                if pair is None:
                    if gap > c.on:
                        continue
                    pair = self.pairs[a, b] = Pair()
                sure = min(shapes[a][1], shapes[b][1])
                if pair.active:
                    if gap <= c.off:
                        pair.apart_since = None
                    elif pair.apart_since is None:
                        pair.apart_since = time
                    elif time - pair.apart_since >= c.end:
                        ended.append((a, b, pair.apart_since))
                        del self.pairs[a, b]
                    continue
                pair.near.append((time, gap <= c.on, depth, sure))
                while pair.near and not pair.near[0][1]:
                    pair.near.pop(0)
                if not pair.near:
                    del self.pairs[a, b]
                    continue
                recent = [n for n in pair.near if n[0] >= time - 2 * c.start]
                share = sum(n[1] for n in recent) / len(recent)
                if share < c.share:
                    pair.near = pair.near[1:]
                elif time - pair.near[0][0] >= c.start and gap <= c.on:
                    pair.active, pair.apart_since = True, None
                    hits = [n for n in pair.near if n[1]]
                    deep = np.median([n[2] for n in hits]) / self.unit
                    score = 0.45 + 0.35 * min(1.0, deep / 12) + 0.20 * share
                    started.append((a, b, pair.near[0][0], round(float(score * min(1.0, 0.3 + np.mean([n[3] for n in hits]))), 2)))
        return started, ended
