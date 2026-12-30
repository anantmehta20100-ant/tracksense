"""Write RESULTS.md from the files in results/. No number in RESULTS.md is typed by hand."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    path = ROOT / "results" / name
    return json.loads(path.read_text()) if path.exists() else None


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + " --- |" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows)]) + "\n"


def ap_table(detection, source):
    base, tuned = detection["baseline"][source], detection["finetuned"][source]
    f = lambda t, k: "no such class" if t is None else f"{t[k]:.3f}"
    rows = [[n, tuned[n]["instances"], f(base[n], "map50"), f(tuned[n], "map50"), f(base[n], "map50_95"), f(tuned[n], "map50_95")] for n in tuned]
    shared = [n for n in tuned if base[n]]
    mean = lambda t, k: f"{sum(t[n][k] for n in shared) / len(shared):.3f}"
    rows.append([f"mean of {len(shared)} shared classes", "", mean(base, "map50"), mean(tuned, "map50"), mean(base, "map50_95"), mean(tuned, "map50_95")])
    return table(["Class", "Objects", "Baseline mAP50", "Fine tuned mAP50", "Baseline mAP50-95", "Fine tuned mAP50-95"], rows)


def fps_table(fps):
    return table(["Device", "Frame", "Frames per second", "95th percentile ms", "Detect ms", "Track and contact ms", "Draw and encode ms"],
                 [[r["device"], "x".join(map(str, r["size"])), r["fps"], r["ms_p95"], r["detect_ms"], r["track_ms"], r["draw_ms"]] for r in fps.values()])


def main():
    detection, identity, contact, fps, live = map(read, ("detection.json", "identity.json", "contact.json", "fps.json", "live_check.json"))
    out = ["# Results\n", "Written by `scripts/make_results.py` from the files in `results/`. Every number was measured in this rebuild. "
           "Settings were chosen on the tune half of the clips. All tables below use the test half.\n",
           "**None of these numbers were measured in a real kitchen.** That needs `live_check.py`.\n"]

    out += ["# Part 1: real footage and photos\n", "## Detection on real photos\n",
            f"COCO val2017 photos, {detection['finetuned']['images']} images. Neither model was trained on them.\n",
            "LVIS labels. A class is scored only on photos where LVIS checked it.\n", ap_table(detection, "lvis"),
            "COCO labels. Complete labels, but COCO has no plate class.\n", ap_table(detection, "coco"),
            "## Identity, contact and contamination on real video\n"]
    if live:
        keys = ["date", "device", "fps", "objects_seen_on_empty_counter", "detected", "occlusions", "false_contacts_in_near_miss", "chain"]
        out += [table(["Measure", *(r["date"] for r in live)], [[k, *(json.dumps(r.get(k, "not reached")) for r in live)] for k in keys[1:]])]
    else:
        out += ["Not measured. There is no recording and no webcam here. Run `live_check.py`.\n"]

    out += ["# Part 2: synthetic clips\n", "Rendered from photo cutouts. They test the logic, not real kitchen accuracy. The detector was partly trained on "
            "stills from the same renderer, with other cutouts, so these scores are optimistic.\n",
            "## Detection on synthetic frames\n", ap_table(detection, "synthetic"), "## Identity with two identical forks\n"]
    rows = []
    for name, r in identity.items():
        if name == "defaults":
            continue
        t = r["test"]
        rows.append([name, r["tried"], t["id_switches"], t["id_switches_per_10"], f"{t['silent_guesses_on_ambiguous']} of {t['ambiguous']}", t["errors_per_10"],
                     f"{t['knowable_kept']} of {t['knowable']}", f"{t['knowable_flagged_uncertain']} of {t['knowable']}"])
    n = next(iter(identity.values()))["test"]["occlusions"]
    out += [f"{n} occlusions in 10 test clips. Target: at most 1 switch per 10 occlusions.\n",
            table(["Attempt", "Settings tried", "Unflagged ID switches", "Switches per 10", "Silent guesses when both were hidden", "All errors per 10",
                   "ID kept when one was hidden", "Needlessly marked uncertain"], rows),
            "- An unflagged ID switch means a fork came back with another ID, or none, and the app did not say it was unsure.\n"
            "- A silent guess means both forks were hidden and no warning was given. It counts as an error even if the guess was right.\n"
            "- Plain trackers have no way to say they are unsure, so every case with both forks hidden counts against them.\n"]
    t = contact["test"]
    out += ["## Contact\n", f"{t['clips']} test clips with {t['true_contacts']} true contacts, through the full pipeline from pixels.\n",
            table(["Group", "Clips", "True contacts", "Correct", "False", "Missed", "Precision", "Recall", "F1"],
                  [[g, r["clips"], r["true_contacts"], r["tp"], r["fp"], r["fn"], *(("-",) * 3 if not r["true_contacts"] else (r["precision"], r["recall"], r["f1"]))]
                   for g, r in [*contact["test_by_group"].items(), ("**all**", t)]]),
            f"A GRU was to be added only below F1 0.85. F1 is {t['f1']}, so " + ("none was added.\n" if t["f1"] >= 0.85 else "see DECISIONS.md.\n"),
            "## Contamination outcome\n", f"Final states fully correct in {t['outcomes_correct']} of {t['outcomes']} test clips that have a source.\n"]

    out += ["# Part 3: speed\n", "Full pipeline from decoding to the drawn frame, on a synthetic 1280x720 clip.\n", fps_table(fps)]
    if not any("NVIDIA" in d for d in fps):
        out += ["**Speed on the RTX 5060 is not measured.** This rebuild had no GPU. On the laptop, run `scripts/bench_fps.py` and then `scripts/make_results.py`.\n"]
    (ROOT / "RESULTS.md").write_text("\n".join(out))
    print("wrote RESULTS.md")


if __name__ == "__main__":
    main()
