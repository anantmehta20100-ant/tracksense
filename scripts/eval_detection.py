"""Box mAP on COCO val2017 images (LVIS minival), which neither model was trained on.

Two label sources on the same held out images:
  lvis  LVIS labels, all 6 classes. Per class, only images where LVIS checked that class are scored, and
        unmatched detections in images marked not exhaustive are ignored.
  coco  COCO labels, exhaustive, 5 classes (COCO has no plate).
Plus one frame per second of the synthetic test half and final set, scored against the rendered truth. Objects less than 30% visible
are ignored. The fine tuned model saw other scenes from the same renderer, so its synthetic score is optimistic.
Writes results/detection.json.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "data/yolo_config"))

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from tracksense.classes import COCO_IDS, OBJECTS  # noqa: E402

RAW = ROOT / "data/raw"
IOUS = np.arange(0.5, 0.96, 0.05)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def load_truth():
    """truth[source][class] = (images scored, images not exhaustive, {image: boxes xywh}, {image: crowd boxes})"""
    d = json.loads((RAW / "lvis_v1_val.json").read_text())
    images = {i["id"]: i for i in d["images"] if "val2017" in i["coco_url"]}
    names = {c["id"]: c["name"] for c in d["categories"] if c["name"] in OBJECTS}
    truth = {"lvis": {}, "coco": {}}
    boxes = {n: defaultdict(list) for n in OBJECTS}
    for a in d["annotations"]:
        if a["image_id"] in images and a["category_id"] in names:
            boxes[names[a["category_id"]]][a["image_id"]].append(a["bbox"])
    for cid, n in names.items():
        scored = {i for i, im in images.items() if cid in im["neg_category_ids"]} | set(boxes[n])
        loose = {i for i, im in images.items() if cid in im["not_exhaustive_category_ids"]}
        truth["lvis"][n] = (scored, loose, boxes[n], {})
    coco = json.loads((RAW / "annotations/instances_val2017.json").read_text())
    back = {v: k for k, v in COCO_IDS.items() if k in OBJECTS}
    got = {n: (defaultdict(list), defaultdict(list)) for n in back.values()}
    for a in coco["annotations"]:
        if a["category_id"] in back and a["image_id"] in images:
            got[back[a["category_id"]]][a["iscrowd"]][a["image_id"]].append(a["bbox"])
    for n, (real, crowd) in got.items():
        truth["coco"][n] = (set(images), set(), real, crowd)
    return truth


def iou(a, b, crowd=False):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, :2] + a[:, None, 2:], b[None, :, :2] + b[None, :, 2:])
    inter = np.clip(hi - lo, 0, None).prod(2)
    area_a, area_b = a[:, 2:].prod(1)[:, None], b[:, 2:].prod(1)[None]
    return inter / (area_a if crowd else area_a + area_b - inter)


def average_precision(dets, truth):
    """COCO style 101 point AP at each IoU threshold. dets = {image: [(score, box)]}"""
    scored, loose, real, crowd = truth
    total = sum(len(real[i]) for i in scored if i in real)
    out = []
    for t in IOUS:
        rows = []
        for i in scored:
            ds = sorted(dets.get(i, []), key=lambda d: -d[0])[:100]
            if not ds:
                continue
            gt = real.get(i, [])
            m = iou([d[1] for d in ds], gt) if gt else np.zeros((len(ds), 0))
            c = iou([d[1] for d in ds], crowd[i], True).max(1) if crowd.get(i) else np.zeros(len(ds))
            used = np.zeros(len(gt), bool)
            for k, (score, _) in enumerate(ds):
                row = np.where(used, -1, m[k]) if len(gt) else np.array([])
                if len(row) and row.max() >= t:
                    used[row.argmax()] = True
                    rows.append((score, 1))
                elif c[k] < t and i not in loose:
                    rows.append((score, 0))
        if not rows or not total:
            out.append(0.0)
            continue
        rows.sort(key=lambda r: -r[0])
        hit = np.array([r[1] for r in rows])
        tp = hit.cumsum()
        recall, precision = tp / total, tp / np.arange(1, len(hit) + 1)
        precision = np.maximum.accumulate(precision[::-1])[::-1]
        at = np.searchsorted(recall, np.linspace(0, 1, 101))
        out.append(float(np.mean([precision[k] if k < len(precision) else 0.0 for k in at])))
    return out, total


def load_synthetic():
    import cv2
    frames, real, hidden = {}, {n: defaultdict(list) for n in OBJECTS}, {n: defaultdict(list) for n in OBJECTS}
    for path in sorted((ROOT / "data/scenes").rglob("*.json")):
        clip = json.loads(path.read_text())
        if clip["split"] == "tune":
            continue
        capture = cv2.VideoCapture(str(path.with_suffix(".mp4")))
        for f in range(15, len(clip["frames"]), 30):
            capture.set(cv2.CAP_PROP_POS_FRAMES, f)
            i = len(frames)
            frames[i] = capture.read()[1]
            for o in clip["frames"][f]:
                n = clip["objects"].get(o["id"])
                if n in OBJECTS and o["box"]:
                    x0, y0, x1, y1 = o["box"]
                    (real if o["visible"] > 0.3 else hidden)[n][i].append([x0, y0, x1 - x0, y1 - y0])
    return frames, {n: (set(frames), set(), real[n], hidden[n]) for n in OBJECTS if real[n]}


def detect_frames(weights, frames):
    model = YOLO(str(ROOT / weights))
    keep = {k: v for k, v in model.names.items() if v in OBJECTS}
    dets = {n: defaultdict(list) for n in keep.values()}
    for i, frame in frames.items():
        r = model.predict(frame, conf=0.001, imgsz=640, classes=list(keep), verbose=False,
                          device=0 if torch.cuda.is_available() else "cpu")[0]
        for box, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            dets[keep[int(c)]][i].append((s, [box[0], box[1], box[2] - box[0], box[3] - box[1]]))
    return dets


def table_of(dets, classes):
    table = {}
    for n, t in classes.items():
        if n in dets:
            ap, total = average_precision(dets[n], t)
            table[n] = {"map50": round(ap[0], 4), "map50_95": round(float(np.mean(ap)), 4), "instances": total, "images": len(t[0])}
        else:
            table[n] = None
    return table


def detect(weights, images):
    model = YOLO(str(ROOT / weights))
    keep = {k: v for k, v in model.names.items() if v in OBJECTS}
    dets = {n: defaultdict(list) for n in keep.values()}
    for i in images:    # one at a time, because a list of paths is loaded into memory as a whole
        r = model.predict(str(RAW / "val2017" / f"{i:012d}.jpg"), conf=0.001, imgsz=640, classes=list(keep), verbose=False,
                          device=0 if torch.cuda.is_available() else "cpu")[0]
        for box, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            dets[keep[int(c)]][i].append((s, [box[0], box[1], box[2] - box[0], box[3] - box[1]]))
    return dets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", help="name=weights")
    a = p.parse_args()
    truth = load_truth()
    images = sorted(set().union(*(t[0] for t in truth["lvis"].values()))
                    | {i for t in truth["coco"].values() for i in t[2]})
    # Photos without any of the classes stay in, because that is where false detections show.
    images += sorted(set().union(*(t[0] for t in truth["coco"].values())) - set(images))
    frames, rendered = load_synthetic()
    path = ROOT / "results/detection.json"
    path.parent.mkdir(exist_ok=True)
    out = json.loads(path.read_text()) if path.exists() else {}
    for spec in a.models:
        name, weights = spec.split("=")
        dets = detect(weights, images)
        out[name] = {"weights": digest(ROOT / weights), "file": weights, "images": len(images)}
        for source, classes in truth.items():
            out[name][source] = table_of(dets, classes)
        out[name]["synthetic"] = table_of(detect_frames(weights, frames), rendered)
        for source in ("lvis", "coco", "synthetic"):
            print(name, source, {n: v and (v["map50"], v["map50_95"], v["instances"]) for n, v in out[name][source].items()}, flush=True)
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
