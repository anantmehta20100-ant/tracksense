"""Download LVIS and COCO annotations plus only the images we need, and write YOLO segmentation labels.

Training labels: fork, knife, spoon, bowl, cup and person come from COCO, which labels them exhaustively.
Plate comes from LVIS. Only images where LVIS says plate is fully labelled or verified absent are used.
An image that has only a paper or salad plate label was never checked for plain plates, so it is left out.
No image from COCO val2017 (LVIS minival) is ever used for training.
With --cutouts, download only the photos that make_scenes.py needs.
"""
import json
import random
import shutil
import sys
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tracksense.classes import CLASSES, COCO_IDS  # noqa: E402

RAW = ROOT / "data/raw"
DET = ROOT / "data/detect"
COCO = "https://s3.amazonaws.com/images.cocodataset.org"
LVIS = "https://s3-us-west-2.amazonaws.com/dl.fbaipublicfiles.com/LVIS"
PLATES = {"plate", "paper_plate", "salad_plate"}
SEED = 0


def fetch(url, path):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for block in r.iter_content(1 << 20):
                        f.write(block)
            tmp.rename(path)
            return path
        except requests.RequestException:
            if attempt == 3:
                raise


def unzip(url, member, out=RAW):
    if not (out / member).exists():
        with zipfile.ZipFile(fetch(url, RAW / url.rsplit("/", 1)[1])) as z:
            z.extractall(out)
    return out / member


def fetch_images(names, split):
    out = RAW / split
    with ThreadPoolExecutor(32) as pool:
        list(pool.map(lambda n: fetch(f"{COCO}/{split}/{n}", out / n), names))


def polygon_line(cls, polygons, w, h):
    parts = [p for p in polygons if len(p) >= 6]
    if not parts:
        return None
    if len(parts) > 1:
        from ultralytics.data.converter import merge_multi_segment
        points = [xy for seg in merge_multi_segment(parts) for xy in seg.tolist()]
    else:
        points = list(zip(parts[0][::2], parts[0][1::2]))
    return f"{cls} " + " ".join(f"{min(max(x / w, 0), 1):.5f} {min(max(y / h, 0), 1):.5f}" for x, y in points)


def fetch_cutouts():
    """Only the photos needed to render the synthetic clips, about 25 MB."""
    items = json.loads((ROOT / "assets/cutouts.json").read_text())
    for split in ("train2017", "val2017"):
        fetch_images(sorted({f"{i['image']:012d}.jpg" for i in items if i["split"] == split}), split)


def main():
    if "--cutouts" in sys.argv:
        return fetch_cutouts()
    if shutil.disk_usage(ROOT).free < 15e9:
        sys.exit("Need at least 15 GB free.")
    unzip(f"{LVIS}/lvis_v1_val.json.zip", "lvis_v1_val.json")
    unzip(f"{LVIS}/lvis_v1_train.json.zip", "lvis_v1_train.json")
    unzip(f"{COCO}/annotations/annotations_trainval2017.zip", "annotations/instances_train2017.json")
    unzip(f"{COCO}/zips/val2017.zip", "val2017")

    images, plates = {}, defaultdict(list)
    for split in ("train", "val"):
        d = json.loads((RAW / f"lvis_v1_{split}.json").read_text())
        ids = {c["id"] for c in d["categories"] if c["name"] in PLATES}
        main_id = next(c["id"] for c in d["categories"] if c["name"] == "plate")
        local, checked = defaultdict(list), set()
        for a in d["annotations"]:
            if a["category_id"] in ids:
                local[a["image_id"]].append(a["segmentation"])
            if a["category_id"] == main_id:
                checked.add(a["image_id"])
        for im in d["images"]:
            if "val2017" in im["coco_url"]:
                continue
            complete = main_id not in im["not_exhaustive_category_ids"]
            if (im["id"] in checked and complete) or main_id in im["neg_category_ids"]:
                images[im["id"]] = im
                plates[im["id"]] = local.get(im["id"], [])

    coco = json.loads((RAW / "annotations/instances_train2017.json").read_text())
    index = {COCO_IDS[n]: CLASSES.index(n) for n in COCO_IDS}
    anns = defaultdict(list)
    for a in coco["annotations"]:
        if a["image_id"] in images and a["category_id"] in index and not a["iscrowd"]:
            anns[a["image_id"]].append((index[a["category_id"]], a["segmentation"]))

    keep = [i for i in images if plates[i] or any(c < 6 for c, _ in anns[i])]
    random.Random(SEED).shuffle(keep)
    print("training images:", len(keep))
    fetch_images([f"{i:012d}.jpg" for i in keep], "train2017")

    shutil.rmtree(DET / "real", ignore_errors=True)
    n_val = 150
    counts = defaultdict(int)
    for k, i in enumerate(keep):
        part = "val" if k < n_val else "train"
        for kind in ("images", "labels"):
            (DET / "real" / kind / part).mkdir(parents=True, exist_ok=True)
        im = images[i]
        lines = [polygon_line(c, s, im["width"], im["height"]) for c, s in anns[i]]
        lines += [polygon_line(CLASSES.index("plate"), s, im["width"], im["height"]) for s in plates[i]]
        lines = [x for x in lines if x]
        for x in lines:
            counts[CLASSES[int(x.split()[0])]] += 1
        (DET / "real/labels" / part / f"{i:012d}.txt").write_text("\n".join(lines))
        (DET / "real/images" / part / f"{i:012d}.jpg").hardlink_to(RAW / "train2017" / f"{i:012d}.jpg")
    print(dict(counts))


if __name__ == "__main__":
    main()
