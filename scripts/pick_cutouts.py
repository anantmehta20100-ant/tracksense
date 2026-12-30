"""Write assets/cutouts.json from the candidates chosen by eye on the contact sheets."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CUT = ROOT / "data/cutouts"

TEST = {
    "fork": [685714, 687965, 686732, 690085, 686121, 689509, 690530, 1516453],
    "spoon": [1529722, 703920, 702569, 1527114],
    "knife": [693003, 695876, 693439, 695695, 696978],
    "bowl": [713508, 715349, 1533127, 1539218, 714533, 1538400, 1540936],
    "hand": [450499, 432993, 1719075, 1730708, 432155, 475935, 1247069],
}
TEST_CUP_INDEX = [71, 107, 58, 36]
TEST_PLATES = [25506, 5155, 35225, 9568]
UPSIDE_DOWN = {1730708, 1756220, 527396}
TRAIN_INDEX = {
    "fork": [8, 17, 21, 22, 26, 27, 32, 101, 102, 104, 106, 177, 181, 182, 184, 186, 187, 188, 189, 191, 198, 200, 201, 202],
    "spoon": [47, 48, 50, 53, 54, 83, 318, 319, 321, 324, 325, 328, 332, 333, 335, 337, 343, 344, 346],
    "knife": [9, 10, 11, 34, 38, 39, 44, 110, 133, 246, 247, 248, 252, 253, 254, 257, 258, 261, 264],
    "bowl": [56, 123, 138, 351, 353, 354, 356, 358, 359, 360, 365, 368, 377, 384, 422, 427],
    "cup": [0, 68, 87, 89, 95, 97, 99, 128, 154, 158, 159, 162, 165, 168, 174],
    "plate": [538, 539, 540, 541, 542, 544, 546, 547, 549, 551, 552, 554, 558, 564, 566, 567, 570, 571, 573, 575, 578, 579, 581, 582, 583],
    "hand": [457, 459, 460, 462, 463, 466, 469, 470, 473, 475, 478, 479, 482, 487, 488, 499, 501, 504, 512],
}


def main():
    val = json.loads((CUT / "candidates_val2017.json").read_text())
    train = json.loads((CUT / "candidates_train2017.json").read_text())
    picks = [c for n, ids in TEST.items() for i in ids for c in val if c["name"] == n and c["ann"] == i]
    picks += [val[i] for i in TEST_CUP_INDEX]
    lvis = json.loads((ROOT / "data/raw/lvis_v1_val.json").read_text())
    images = {i["id"]: i for i in lvis["images"]}
    for a in lvis["annotations"]:
        if a["id"] in TEST_PLATES:
            biggest = max(a["segmentation"], key=len)
            picks.append(dict(name="plate", image=a["image_id"], split="val2017", licence=images[a["image_id"]]["license"],
                              source="lvis", ann=a["id"], polygon=biggest))
    picks += [train[i] for ids in TRAIN_INDEX.values() for i in ids]
    for name, ids in TRAIN_INDEX.items():
        assert all(train[i]["name"] == name for i in ids), name
    assert all(val[i]["name"] == "cup" for i in TEST_CUP_INDEX)
    for p in picks:
        p["role"] = "test" if p["split"] == "val2017" else "train"
        p["polygon"] = [round(v, 1) for v in p["polygon"]]
        p["turn"] = int(p["name"] == "hand" and p["ann"] in UPSIDE_DOWN)
    path = ROOT / "assets/cutouts.json"
    path.write_text("[\n" + ",\n".join(json.dumps(p) for p in picks) + "\n]\n")
    print(len(picks), "cutouts,", path.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
