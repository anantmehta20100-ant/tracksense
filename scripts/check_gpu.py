"""Prove that a tensor operation and a YOLO inference run on the GPU. Exits 1 if they do not."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO, settings


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--allow-cpu", action="store_true", help="run the same checks on CPU instead of failing")
    args = p.parse_args()

    print(f"python {sys.version.split()[0]}  torch {torch.__version__}  cuda build {torch.version.cuda}")
    if torch.cuda.is_available():
        device = "cuda:0"
        print("gpu:", torch.cuda.get_device_name(0))
    elif args.allow_cpu:
        device = "cpu"
        print("gpu: NONE, running on CPU")
    else:
        print("gpu: NONE. Update the NVIDIA driver, delete .venv and run run.ps1 again, or pass --allow-cpu.")
        return 1

    settings.update({"sync": False})  # no usage analytics
    a = torch.rand(2000, 2000, device=device)
    start = time.perf_counter()
    total = float((a @ a).sum())
    print(f"tensor op on {a.device}: sum={total:.0f} in {(time.perf_counter() - start) * 1000:.1f} ms")

    tuned = Path(__file__).resolve().parents[1] / "weights/tracksense-seg.pt"
    model = YOLO(str(tuned) if tuned.exists() else "yolo26n-seg.pt")
    frame = np.random.randint(0, 255, (720, 1280, 3), np.uint8)
    model.predict(frame, device=device, verbose=False)
    start = time.perf_counter()
    for _ in range(20):
        model.predict(frame, device=device, verbose=False)
    ms = (time.perf_counter() - start) * 50
    print(f"yolo inference on {next(model.model.parameters()).device}: {ms:.1f} ms per frame")
    return 0


if __name__ == "__main__":
    sys.exit(main())
