"""List clean, roughly top down cutout candidates and draw numbered contact sheets to pick from by eye.

test candidates come from COCO val2017 (LVIS minival), train candidates from train2017.
Images with a no derivatives licence are skipped.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tracksense.classes import COCO_IDS  # noqa: E402

RAW = ROOT / "data/raw"
OUT = ROOT / "data/cutouts"
NO_DERIVATIVES = {3, 6}
ROUND = {"plate": 90, "bowl": 90, "cup": 45}
LONG = {"fork": 130, "knife": 130, "spoon": 110}


def shape_ok(name, poly, w, h):
    pts = np.array(poly, np.float32).reshape(-1, 2)
    x, y, bw, bh = cv2.boundingRect(pts)
    edge = x < 3 or y < 3 or x + bw > w - 3 or y + bh > h - 3
    area = cv2.contourArea(pts)
    if name in ROUND:
        if name == "plate":
            hull = cv2.convexHull(pts)
            if len(hull) < 12:
                return False
            (_, (a, b), _), ratio = cv2.fitEllipse(hull), 0.55
        else:
            a, b, ratio = bw, bh, 0.80
        fill = area / (np.pi / 4 * a * b)
        return not edge and min(a, b) >= ROUND[name] and min(a, b) / max(a, b) > ratio and 0.92 < fill < 1.06
    if name in LONG:
        a, b = sorted(cv2.minAreaRect(pts)[1])
        return not edge and b >= LONG[name] and b / max(a, 1) > 4 and area / (a * b) > 0.3
    return edge and area > 9000 and max(bw, bh) > 170


def candidates(split):
    coco = json.loads((RAW / f"annotations/instances_{split}.json").read_text())
    people = json.loads((RAW / f"annotations/person_keypoints_{split}.json").read_text())
    licence = {i["id"]: i["license"] for i in coco["images"]}
    size = {i["id"]: (i["width"], i["height"]) for i in coco["images"]}
    found = []

    def add(name, a, source):
        im = a["image_id"]
        if licence.get(im, 3) in NO_DERIVATIVES or a.get("iscrowd") or len(a["segmentation"]) != 1:
            return
        if shape_ok(name, a["segmentation"][0], *size[im]):
            found.append(dict(name=name, image=im, split=split, licence=licence[im], source=source,
                              ann=a["id"], polygon=a["segmentation"][0]))

    by_id = {v: k for k, v in COCO_IDS.items() if k != "person"}
    for a in coco["annotations"]:
        if a["category_id"] in by_id:
            add(by_id[a["category_id"]], a, "coco")
    for a in people["annotations"]:
        k = np.array(a["keypoints"]).reshape(-1, 3)[:, 2]
        if not a["iscrowd"] and k[:5].sum() == 0 and k[11:].sum() == 0 and k[9:11].sum() > 0:
            add("hand", a, "coco")
    lvis = "val" if split == "val2017" else "train"
    d = json.loads((RAW / f"lvis_v1_{lvis}.json").read_text())
    plate = next(c["id"] for c in d["categories"] if c["name"] == "plate")
    for a in d["annotations"]:
        if a["category_id"] == plate:
            add("plate", a, "lvis")
    return found


def crop(c, side=200):
    path = RAW / c["split"] / f"{c['image']:012d}.jpg"
    if not path.exists():
        return None
    im = cv2.imread(str(path))
    pts = np.array(c["polygon"]).reshape(-1, 2).round().astype(np.int32)
    mask = np.zeros(im.shape[:2], np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    im[mask == 0] = (150, 110, 150)
    x, y, w, h = cv2.boundingRect(pts)
    part = im[y:y + h, x:x + w]
    s = side / max(w, h)
    part = cv2.resize(part, (max(1, int(w * s)), max(1, int(h * s))))
    tile = np.full((side + 18, side, 3), 255, np.uint8)
    tile[18:18 + part.shape[0], :part.shape[1]] = part
    return tile


def main():
    split = sys.argv[1]
    cands = [c for c in candidates(split) if (RAW / split / f"{c['image']:012d}.jpg").exists()]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"candidates_{split}.json").write_text(json.dumps(cands))
    for name in [*ROUND, *LONG, "hand"]:
        tiles = []
        for i, c in enumerate(cands):
            if c["name"] == name:
                t = crop(c)
                cv2.putText(t, str(i), (2, 14), 0, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
                tiles.append(t)
        print(split, name, len(tiles))
        for page in range(0, min(len(tiles), 120), 60):
            part = tiles[page:page + 60]
            part += [np.full_like(tiles[0], 255)] * (-len(part) % 10)
            sheet = np.vstack([np.hstack(part[r:r + 10]) for r in range(0, len(part), 10)])
            cv2.imwrite(str(OUT / f"sheet_{split}_{name}_{page // 60}.jpg"), sheet)


if __name__ == "__main__":
    main()
