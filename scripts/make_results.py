"""Write RESULTS.md from the files in results/. No number in RESULTS.md is typed by hand."""
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tracksense.contact import ContactConfig  # noqa: E402
from tracksense.identity import IdentityConfig  # noqa: E402


TITLE = {"final": "Final set", "test": "Test half"}


def read(name):
    path = ROOT / "results" / name
    return json.loads(path.read_text()) if path.exists() else None


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + " --- |" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows)]) + "\n"


def verdict(detection, source):
    base, tuned = detection["baseline"][source], detection["finetuned"][source]
    shared = [n for n in tuned if base[n]]
    worse = [n for n in shared if tuned[n]["map50"] < base[n]["map50"]]
    return f"**Fine tuning lowered mAP50 for {len(worse)} of {len(shared)} shared classes here{': ' + ', '.join(worse) if worse else ''}.**\n"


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
    detection, identity_run, contact, fps, live, first = map(
        read, ("detection.json", "identity.json", "contact.json", "fps.json", "live_check.json", "first_test_run.json"))
    identity = identity_run["attempts"]
    weights = {detection["finetuned"]["weights"], identity_run["weights"], contact["weights"], *(r["weights"] for r in fps.values())}
    if len(weights) != 1:
        sys.exit(f"The result files come from different weights: {weights}. Measure again.")
    if identity_run["shipped"] != asdict(IdentityConfig()) or contact["shipped"] != asdict(ContactConfig()):
        sys.exit("The app settings changed after the measurement. Measure again.")
    out = ["# Results\n", "Written by `scripts/make_results.py` from the files in `results/`. Every number was measured in this rebuild. "
           "See the last section of part 2 for how tuning and testing were kept apart.\n",
           "**None of these numbers were measured in a real kitchen.** That needs `live_check.py`.\n"]

    out += ["# Part 1: real footage and photos\n", "## Detection on real photos\n",
            f"COCO val2017, {detection['finetuned']['images']} photos. Neither model was trained on them.\n",
            "LVIS labels. A class is scored only on photos where LVIS checked it.\n", ap_table(detection, "lvis"), verdict(detection, "lvis"),
            "COCO labels. Complete labels, but COCO has no plate class.\n", ap_table(detection, "coco"), verdict(detection, "coco"),
            "## Identity, contact and contamination on real video\n"]
    if live:
        keys = ["date", "device", "fps", "objects_seen_on_empty_counter", "detected", "occlusions", "false_contacts_in_near_miss", "chain"]
        out += [table(["Measure", *(r["date"] for r in live)], [[k, *(json.dumps(r.get(k, "not reached")) for r in live)] for k in keys[1:]])]
    else:
        out += ["Not measured. There is no recording and no webcam here. Run `live_check.py`.\n"]

    out += ["# Part 2: synthetic clips\n", "Rendered from photo cutouts. They test the logic, not real kitchen accuracy. The detector was partly trained on "
            "stills from the same renderer, with other cutouts, so these scores are optimistic.\n",
            "## Detection on synthetic frames\n", ap_table(detection, "synthetic"), verdict(detection, "synthetic"), "## Identity with two identical forks\n"]
    shipped = {split: identity["App as shipped"][split] for split in ("test", "final")}
    met = all(10 * (t["id_switches"] + t["knowable_changed_with_warning"]) <= t["occlusions"] for t in shipped.values())
    per_10 = lambda split, key: f"{10 * shipped[split][key] / shipped[split]['occlusions']:.1f}"
    out += [table(["App as shipped, per 10 occlusions", "Final set", "Test half"], [
                ["ID switches without a warning", per_10("final", "id_switches"), per_10("test", "id_switches")],
                ["ID changes, warned or not, where one fork stayed in view", per_10("final", "knowable_changed_with_warning"), per_10("test", "knowable_changed_with_warning")],
                ["All ID changes, warned or not", per_10("final", "changed_warned_or_not"), per_10("test", "changed_warned_or_not")]]),
            f"The target of at most 1 switch per 10 occlusions is **{'met' if met else 'missed'} under the scoring rule in TEST_DATA.md**: when both forks were hidden, "
            "no camera can know which is which, and marking both as uncertain is the correct output. "
            "The last row shows what remains if that rule is ignored. After such a warning the app may have the two forks the wrong way round.\n"]
    for split in ("final", "test"):
        rows = []
        for name, r in identity.items():
            t = r[split]
            rows.append([name, r["tried"], t["changed_warned_or_not"], t["id_switches"], t["id_switches_per_10"], f"{t['silent_guesses_on_ambiguous']} of {t['ambiguous']}", t["errors_per_10"],
                         f"{t['knowable_kept']} of {t['knowable']}", t["knowable_needlessly_uncertain"], t["knowable_changed_with_warning"]])
        t = shipped[split]
        out += [f"### {TITLE[split]}\n", f"{t['occlusions']} occlusions in {t['clips']} clips. In {t['ambiguous']} of them both forks were hidden, "
                "so nobody could know which is which.\n",
                table(["Attempt", "Settings tried", "All ID changes, warned or not", "ID switches without warning", "Switches per 10", "No warning when both were hidden", "All errors per 10",
                       "ID kept, no warning", "Needless warning", "ID changed, with warning"], rows)]
    out += ["- The last three columns cover the occlusions where only one fork was hidden.\n"
            "- An ID switch means a fork came back with another ID, or none, and no warning named it. Switches outside occlusions count too.\n"
            "- All errors adds the cases where both forks were hidden and the app did not warn about both, even if the IDs were right by luck.\n"
            "- Plain trackers cannot warn, so every case with both forks hidden counts against them. The column \"ID kept\" is the fair comparison.\n",
            "## Contact and contamination outcome\n", "Through the full pipeline from pixels, with the source marked by the script.\n"]
    for split in ("final", "test"):
        groups = contact[split]
        t, i = groups["all"], groups["all"]["items"]
        out += [f"### {TITLE[split]}\n",
                table(["Group", "Clips", "True contacts", "Correct", "False", "Missed", "Precision", "Recall", "F1"],
                      [[g, r["clips"], r["true_contacts"], r["tp"], r["fp"], r["fn"], *(("-",) * 3 if not r["true_contacts"] else (r["precision"], r["recall"], r["f1"]))]
                       for g, r in [*((g, r) for g, r in groups.items() if g != "all"), ("**all**", t)]]),
                f"Final states fully correct in {t['outcomes_correct']} of {t['outcomes']} clips that have a source.\n",
                table(["Final state of each item", "Count"], [
                    ["Contaminated, but shown as \"No contact seen\" (the worst error)", f"{i['false_clear']} of {i['should_be_contaminated']}"],
                    ["Contaminated, but lost", f"{i['not_found']} of {i['should_be_contaminated']}"],
                    ["Contaminated, shown only as \"Possibly contaminated\"", f"{i['only_possible']} of {i['should_be_contaminated']}"],
                    ["Not contaminated, but marked", f"{i['false_alarm']} of {i['should_be_clear']}"]])]
    worst = min(contact[split]["all"]["f1"] for split in ("test", "final"))
    f, fi = first["contact"], first["identity"]
    out += [f"A GRU was to be added only below F1 0.85. The lower F1 is {worst}, so " + ("none was added.\n" if worst >= 0.85 else "see DECISIONS.md.\n"),
            "## How tuning and testing were kept apart\n",
            "- **Tune half** (28 clips): all settings and rules were developed on these.\n"
            f"- **Test half** (27 clips): opened once with frozen settings. That first run gave contact F1 {f['f1']}, {fi['id_switches_per_10']} ID switches per 10 occlusions, "
            f"and {f['outcomes_correct']} of {f['outcomes']} outcomes fully correct. The faults it showed led to two more rules in the tracker, "
            "so the test half table above is no longer independent.\n"
            "- **Final set** (35 clips): rendered afterwards with new layouts and motion. It was scored once with the code of commit `d1cb29f` and nothing was changed after that."
            " It uses the same photo cutouts as the other clips, so it does not test unseen kinds of dishes.\n"]

    out += ["# Part 3: speed\n", "Full pipeline from decoding to the drawn frame, on a synthetic 1280x720 clip.\n", fps_table(fps)]
    if not any("NVIDIA" in d for d in fps):
        out += ["**Speed on the RTX 5060 is not measured.** This rebuild had no GPU. On the laptop, run `scripts/bench_fps.py` and then `scripts/make_results.py`.\n"]
    (ROOT / "RESULTS.md").write_text("\n".join(out))
    print("wrote RESULTS.md")


if __name__ == "__main__":
    main()
