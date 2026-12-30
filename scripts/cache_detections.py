"""Run the detector once over every synthetic clip and store the results, so tracking can be tuned quickly."""
import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tracksense.detect import GROUP, Detector  # noqa: E402


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


class ReID:
    """Learned appearance: features of a YOLO image classifier, the way Ultralytics uses one for ReID."""

    def __init__(self, weights):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.layer = [len(self.model.model.model) - 2]

    def __call__(self, frame, dets):
        """One unit vector for every piece of cutlery, None for everything else."""
        out = [None] * len(dets)
        chosen = [i for i, d in enumerate(dets) if GROUP[d.cls] == 0]
        crops = []
        for i in chosen:
            x0, y0, x1, y1 = np.maximum(dets[i].box, 0).astype(int)
            crops.append(frame[y0:y1 + 1, x0:x1 + 1])
        for i, v in zip(chosen, self.model.predict(crops, embed=self.layer, verbose=False) if crops else []):
            v = np.asarray(v.cpu(), np.float32).ravel()
            out[i] = v / np.linalg.norm(v)
        return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="weights/tracksense-seg.pt")
    p.add_argument("--tag", default="finetuned")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--threads", type=int)
    p.add_argument("--split", choices=["tune", "test", "second", "final"])
    a = p.parse_args()
    if a.threads:
        import torch
        torch.set_num_threads(a.threads)
        cv2.setNumThreads(1)
    out = ROOT / "data/cache" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    weights = digest(ROOT / a.weights)
    detector = Detector(ROOT / a.weights)
    reid = ReID(ROOT / "weights/yolo26n-cls.pt")
    k, n = map(int, a.shard.split("/"))
    clips = [q for q in sorted((ROOT / "data/scenes").rglob("*.mp4"))
             if a.split in (None, json.loads(q.with_suffix(".json").read_text())["split"])]
    for path in clips[k::n]:
        target = out / f"{path.stem}.pkl"
        made_from = {"weights": weights, "clip": digest(path)}
        if target.exists() and pickle.loads(target.read_bytes())["made_from"] == made_from:
            continue
        capture, frames, learned, start = cv2.VideoCapture(str(path)), [], [], time.time()
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(detector(frame, looks=True))
            if path.stem.startswith("identical_forks"):
                learned.append(reid(frame, frames[-1]))
        tmp = target.with_suffix(".part")
        tmp.write_bytes(pickle.dumps({"made_from": made_from, "frames": frames, "learned": learned}))
        tmp.rename(target)
        print(path.stem, len(frames), f"{(time.time() - start) / max(1, len(frames)) * 1000:.0f} ms per frame", flush=True)


if __name__ == "__main__":
    main()
