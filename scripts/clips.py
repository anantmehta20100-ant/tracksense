"""Shared helpers for scoring trackers on the synthetic clips."""
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tracksense.detect import box_iou  # noqa: E402

import numpy as np  # noqa: E402


def load(groups, tag="finetuned"):
    clips = []
    for group in groups:
        for path in sorted((ROOT / "data/scenes" / group).glob("*.json")):
            cache = ROOT / "data/cache" / tag / f"{path.stem}.pkl"
            if cache.exists():
                clip = json.loads(path.read_text())
                clip["detections"] = pickle.loads(cache.read_bytes())
                clip["boxes"] = [{o["id"]: np.array(o["box"], float) for o in f if o["box"] and o["visible"] > 0.3} for f in clip["frames"]]
                clips.append(clip)
    return clips


def match(boxes, seen, threshold=0.4):
    """Best predicted ID for every true object in one frame. seen = [(id, box)]"""
    out = {}
    for name, box in boxes.items():
        best = max(seen, key=lambda s: box_iou(box, s[1]), default=None)
        if best is not None and box_iou(box, best[1]) >= threshold:
            out[name] = best[0]
    return out


def majority(matches, name, frames):
    votes = Counter(matches[f][name] for f in frames if 0 <= f < len(matches) and name in matches[f])
    return votes.most_common(1)[0][0] if votes else None
