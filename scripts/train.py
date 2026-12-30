"""Fine tune YOLO segmentation on fork, knife, spoon, bowl, cup, plate and person (used as the hand)."""
import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "data/yolo_config"))

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="weights/yolo26n-seg.pt")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--name", default="finetuned")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    device = 0 if torch.cuda.is_available() else "cpu"
    data = ROOT / "data/detect/data.yaml"
    for folder, command in (("real", "scripts/get_data.py"), ("stills", "make_scenes.py --stills 1000")):
        if not (data.parent / folder / "images/train").exists():
            sys.exit(f"The training pictures are missing. Run python {command} first.")
    data.write_text(
        f"path: {(ROOT / 'data/detect').as_posix()}\n"
        "train: [real/images/train, stills/images/train]\nval: real/images/val\n"
        "names: [fork, knife, spoon, bowl, cup, plate, person]\n")
    run = ROOT / "runs" / a.name
    model = YOLO(str(run / "weights/last.pt") if a.resume else str(ROOT / a.base))
    model.train(data=str(data), epochs=a.epochs, imgsz=640, batch=a.batch, device=device, workers=2 if device == "cpu" else 8,
                close_mosaic=2, flipud=0.5, seed=0, project=str(ROOT / "runs"), name=a.name, exist_ok=True,
                plots=False, resume=a.resume)
    out = ROOT / "weights" / f"{a.name}.pt"
    shutil.copy(run / "weights/best.pt", out)
    print(f"Saved {out}. The app still uses weights/tracksense-seg.pt. Compare both with scripts/eval_detection.py before you replace it.")


if __name__ == "__main__":
    main()
