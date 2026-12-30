"""Speed of the full pipeline (decode, detect, identity, contact, graph, draw, JPEG) on one clip, without pacing."""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from cache_detections import digest  # noqa: E402
from tracksense.detect import Detector  # noqa: E402
from tracksense.draw import annotate  # noqa: E402
from tracksense.pipeline import Pipeline  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="weights/tracksense-seg.pt")
    p.add_argument("--clip", default="data/scenes/contact_chain/contact_chain_01.mp4")
    p.add_argument("--frames", type=int, default=300)
    a = p.parse_args()
    detector, capture = Detector(ROOT / a.weights), cv2.VideoCapture(str(ROOT / a.clip))
    pipe, parts, stamps = None, {"detect": [], "track": [], "draw": []}, [time.perf_counter()]
    for i in range(a.frames):
        ok, frame = capture.read()
        if not ok:
            break
        pipe = pipe or Pipeline((frame.shape[1], frame.shape[0]))
        t0 = time.perf_counter()
        dets = detector(frame)
        t1 = time.perf_counter()
        pipe.step(i / 30, dets)
        t2 = time.perf_counter()
        cv2.imencode(".jpg", annotate(frame, pipe.objects()))
        t3 = time.perf_counter()
        for k, v in zip(parts, (t1 - t0, t2 - t1, t3 - t2)):
            parts[k].append(v * 1000)
        stamps.append(t3)
    total = np.diff(stamps)[10:]
    row = {"device": detector.label, "weights": digest(ROOT / a.weights), "machine": platform.system(), "size": list(pipe.size), "frames": len(total),
           "fps": round(float(1 / total.mean()), 1), "ms_p95": round(float(np.percentile(total, 95) * 1000), 1),
           **{f"{k}_ms": round(float(np.median(v[10:])), 1) for k, v in parts.items()}}
    path = ROOT / "results/fps.json"
    path.parent.mkdir(exist_ok=True)
    out = json.loads(path.read_text()) if path.exists() else {}
    out[row["device"]] = row
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(row))


if __name__ == "__main__":
    main()
