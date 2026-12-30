"""Run the detector once over every synthetic clip and store the results, so tracking can be tuned quickly."""
import argparse
import pickle
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tracksense.detect import Detector  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="weights/tracksense-seg.pt")
    p.add_argument("--tag", default="finetuned")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--threads", type=int)
    a = p.parse_args()
    if a.threads:
        import torch
        torch.set_num_threads(a.threads)
        cv2.setNumThreads(1)
    out = ROOT / "data/cache" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    detector = Detector(ROOT / a.weights)
    k, n = map(int, a.shard.split("/"))
    for path in sorted((ROOT / "data/scenes").rglob("*.mp4"))[k::n]:
        target = out / f"{path.stem}.pkl"
        if target.exists():
            continue
        capture, frames, start = cv2.VideoCapture(str(path)), [], time.time()
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(detector(frame, looks=True))
        tmp = target.with_suffix(".part")
        tmp.write_bytes(pickle.dumps(frames))
        tmp.rename(target)
        print(path.stem, len(frames), f"{(time.time() - start) / max(1, len(frames)) * 1000:.0f} ms per frame", flush=True)


if __name__ == "__main__":
    main()
