"""YOLO segmentation wrapper that returns plain Detection records in frame pixels."""
import os
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from .classes import CLASSES, HAND

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "data/yolo_config"))
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
GROUP = {"fork": 0, "knife": 0, "spoon": 0, "bowl": 1, "cup": 1, "plate": 1, HAND: 2}


@dataclass
class Detection:
    cls: str
    confidence: float
    box: np.ndarray
    polygon: np.ndarray
    look: np.ndarray | None = None

    @property
    def center(self):
        return (self.box[:2] + self.box[2:]) / 2

    @property
    def diagonal(self):
        return float(np.hypot(*(self.box[2:] - self.box[:2])))


def box_iou(a, b):
    lo, hi = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    inter = np.prod(np.clip(hi - lo, 0, None))
    return float(inter / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - inter + 1e-9))


def raster(polygons, size, scale):
    """Fill polygons into a small binary mask covering the whole frame."""
    mask = np.zeros((int(size[1] * scale), int(size[0] * scale)), np.uint8)
    for p in polygons:
        cv2.fillPoly(mask, [np.round(p * scale).astype(np.int32)], 1)
    return mask


def polygon_overlap(a, b, size):
    """Overlap over union, and the shares of a and of b that lie inside the other."""
    x, y = raster([a], size, 0.25), raster([b], size, 0.25)
    both = float((x & y).sum())
    return both / max(1, (x | y).sum()), both / max(1, x.sum()), both / max(1, y.sum())


def inside(now, then, size):
    """True when one outline lies within another, give or take 4 px. So the object did not move, it is only partly covered."""
    new, old = raster([now], size, 0.25), raster([then], size, 0.25)
    return (new & cv2.dilate(old, np.ones((3, 3), np.uint8))).sum() >= 0.97 * new.sum()


def remove_duplicates(dets, size):
    """The same object is sometimes reported twice, for example as a fork and as a knife, or whole and as a fragment.
    A bowl standing on a plate also overlaps a lot, so two different dishes must match almost exactly."""
    limit = lambda k, d: 0.85 if GROUP[d.cls] == 1 and k.cls != d.cls else 0.6
    kept = []
    for d in sorted(dets, key=lambda d: -d.confidence):
        near = [(i, k, *polygon_overlap(k.polygon, d.polygon, size)) for i, k in enumerate(kept)
                if GROUP[k.cls] == GROUP[d.cls] and box_iou(k.box, d.box) > 0]
        if any(iou > limit(k, d) for _, k, iou, _, _ in near):
            continue
        if GROUP[d.cls] == 0:
            if any(d_inside > 0.85 for *_, d_inside in near):
                continue
            fragments = [(i, k) for i, k, _, k_inside, _ in near if k_inside > 0.85]
            if fragments:       # the whole item was the less confident one. A blob over two items is dropped.
                i, k = fragments[0]
                if len(fragments) == 1 and d.confidence >= 0.25:
                    kept[i] = replace(d, cls=k.cls, confidence=k.confidence)
                continue
        kept.append(d)
    return kept


def appearance(frame, polygon):
    """Small colour histogram of the pixels inside the polygon."""
    x0, y0 = np.maximum(polygon.min(0).astype(int), 0)
    x1, y1 = polygon.max(0).astype(int) + 1
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(polygon - (x0, y0)).astype(np.int32)], 255)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    hist = cv2.calcHist([lab], [0, 1, 2], mask, [6, 6, 6], [0, 256, 96, 160, 96, 160]).ravel()
    return np.sqrt(hist / max(hist.sum(), 1))


class Detector:
    def __init__(self, weights, confidence=0.1, device=None):
        import torch
        from ultralytics import YOLO, settings
        if settings["sync"]:
            settings.update({"sync": False})  # no usage analytics
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.label = torch.cuda.get_device_name(0) if self.device.startswith("cuda") else "CPU"
        self.model = YOLO(str(weights), task="segment")
        self.names = {i: n for i, n in self.model.names.items() if n in CLASSES}
        if HAND not in self.names.values() or "fork" not in self.names.values():
            raise ValueError(f"{weights} does not detect the TrackSense classes")
        self.confidence = confidence
        self(np.zeros((720, 1280, 3), np.uint8))

    def __call__(self, frame, looks=False):
        r = self.model.predict(frame, conf=self.confidence, classes=list(self.names), device=self.device, imgsz=640,
                               quantize=None if self.device == "cpu" else 16, verbose=False)[0]
        if r.masks is None:
            return []
        dets = []
        for box, conf, cls, poly in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.tolist(), r.boxes.cls.tolist(), r.masks.xy):
            if len(poly) >= 3:
                dets.append(Detection(self.names[int(cls)], conf, box, np.asarray(poly, np.float32)))
        h, w = frame.shape[:2]
        dets = remove_duplicates(dets, (w, h))
        if looks:
            for d in dets:
                d.look = appearance(frame, d.polygon)
        return dets
