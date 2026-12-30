"""Check that every synthetic clip is readable and that its ground truth is consistent with its group."""
import json
import sys
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
bad, counts = [], Counter()


def hidden_in_each(c):
    """Every listed occlusion must contain a frame where a fork is really hidden, and they must not overlap."""
    spans = [(int(e["start"] * c["fps"]), int(e["end"] * c["fps"])) for e in c["occlusions"]]
    hidden = [any(o["visible"] < 0.1 for o in f if o["id"].startswith("fork")) for f in c["frames"]]
    return all(any(hidden[a:b + 1]) for a, b in spans) and all(x[1] < y[0] for x, y in zip(spans, spans[1:]))


for path in sorted((ROOT / "data/scenes").rglob("*.json")):
    c = json.loads(path.read_text())
    frames = int(cv2.VideoCapture(str(path.with_suffix(".mp4"))).get(cv2.CAP_PROP_FRAME_COUNT))
    pairs = [frozenset((k["a"], k["b"])) for k in c["contacts"]]
    g = c["group"]
    expect = {
        "contact_chain": pairs == [frozenset(p) for p in (("fork", "plate_a"), ("fork", "bowl"), ("fork", "plate_b"))],
        "near_miss": not pairs, "moving": not pairs, "identical_forks": not pairs and len(c["occlusions"]) == 5 and hidden_in_each(c),
        "wrong_order": pairs == [frozenset(p) for p in (("fork", "plate_b"), ("fork", "plate_a"))],
    }.get(g, True)
    if frames != len(c["frames"]) or not expect:
        bad.append(path.stem)
    counts[g, c["split"]] += 1
    counts["frames"] += frames
    counts["occlusions", c["split"]] += len(c["occlusions"])
print(dict(counts))
print("bad clips:", bad or "none")
sys.exit(bool(bad))
