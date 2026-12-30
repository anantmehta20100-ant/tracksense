"""Contact precision, recall and F1 plus contamination outcomes on the synthetic clips, end to end.

Predicted contacts come from the full pipeline: detector, identity, contact. A prediction is correct when it names
the same two objects as a true contact and overlaps it in time (0.5 s tolerance). Hands are left out: the scenes
have no ground truth for whether an arm passing over an object touches it.
Writes results/contact.json.
"""
import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clips import ROOT, load, majority, match  # noqa: E402

from tracksense.contact import ContactConfig  # noqa: E402
from tracksense.graph import HANDS, Level, unnamed  # noqa: E402
from tracksense.pipeline import Pipeline  # noqa: E402

GROUPS = ["moving", "contact_chain", "near_miss", "wrong_order"]
SLACK = 0.5
CLIPS = []


def watch(clip):
    """Identities and outlines per frame. The contact settings do not change them, so this runs once per clip."""
    pipe, clip["seen"], clip["matches"] = Pipeline(tuple(clip["size"])), [], []
    for f, dets in enumerate(clip["detections"]):
        clip["seen"].append(pipe.observe(f / clip["fps"], dets))
        clip["matches"].append(match(clip["boxes"][f], [(t.id, t.det.box) for t in pipe.identity.visible()]))


def run(clip, settings):
    fps = clip["fps"]
    pipe = Pipeline(tuple(clip["size"]), contact=ContactConfig(**settings))
    if "seen" not in clip:
        watch(clip)
    outcome, matches, source = clip["outcome"], clip["matches"], None
    for f, seen in enumerate(clip["seen"]):
        pipe.connect(f / fps, *seen)
        if outcome and source is None and f >= 10 and outcome["source"] in matches[f]:
            source = matches[f][outcome["source"]]
            pipe.graph.mark_source(f / fps, source)
    ends = {}
    contacts = []
    for e in sorted(pipe.graph.events, key=lambda e: e.time):
        if HANDS in e.ids or e.kind not in (0, 3) or any(unnamed(i) and not pipe.graph.level(i) for i in e.ids):
            continue
        pair = frozenset(e.ids)
        if e.kind == 0:
            ends[pair] = {"ids": tuple(e.ids), "start": e.time, "end": len(matches) / fps, "confidence": e.confidence}
            contacts.append(ends[pair])
        elif pair in ends:
            ends.pop(pair)["end"] = e.time

    names = list(clip["objects"])
    def true_name(obj, start, end):
        window = range(int(start * fps), int(end * fps) + 1)
        votes = {n: sum(f < len(matches) and matches[f].get(n) == obj for f in window) for n in names}
        best = max(votes, key=votes.get)
        return best if votes[best] else f"unmatched {obj}"

    predicted = [{**c, "pair": sorted(true_name(i, c["start"], c["end"]) for i in c["ids"])} for c in contacts]
    truth, used = clip["contacts"], set()
    for c in predicted:
        c["correct"] = False
        for i, t in enumerate(truth):
            if i not in used and sorted((t["a"], t["b"])) == c["pair"] and c["start"] <= t["end"] + SLACK and c["end"] >= t["start"] - SLACK:
                used.add(i)
                c["correct"], c["delay"] = True, round(c["start"] - t["start"], 2)
                break
    row = {"clip": clip["clip"], "group": clip["group"], "tp": len(used), "fp": len(predicted) - len(used), "fn": len(truth) - len(used),
           "wrong": [c for c in predicted if not c["correct"]], "missed": [t for i, t in enumerate(truth) if i not in used],
           "delays": [c["delay"] for c in predicted if c["correct"]]}
    if outcome:
        last = range(len(matches) - 25, len(matches))
        final = {n: majority(matches, n, last) for n in names if n != "hand"}
        level = {n: pipe.graph.level(i).name if i else "MISSING" for n, i in final.items()}
        row["final"] = level
        want = [level[n] for n in outcome["contaminated"]]
        row["items"] = {"should_be_contaminated": len(want), "false_clear": want.count("NONE"), "not_found": want.count("MISSING"),
                        "only_possible": want.count("POSSIBLE"), "should_be_clear": len(outcome["clear"]),
                        "false_alarm": sum(level[n] in ("POSSIBLE", "CONTAMINATED") for n in outcome["clear"])}
        row["outcome_correct"] = (all(level[n] == Level.CONTAMINATED.name for n in outcome["contaminated"])
                                  and all(level[n] == Level.NONE.name for n in outcome["clear"]))
    return row


def summary(rows):
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    precision, recall = tp / max(1, tp + fp), tp / max(1, tp + fn)
    chains = [r for r in rows if "outcome_correct" in r]
    return {"clips": len(rows), "true_contacts": tp + fn, "tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 3),
            "recall": round(recall, 3), "f1": round(2 * precision * recall / max(1e-9, precision + recall), 3),
            "items": {k: sum(r["items"][k] for r in chains) for k in (chains[0]["items"] if chains else ())},
            "outcomes_correct": sum(r["outcome_correct"] for r in chains), "outcomes": len(chains)}


def evaluate(job):
    settings, split = job
    return [run(c, settings) for c in CLIPS if c["split"] == split]


def init(tag):
    CLIPS.extend(load(GROUPS, tag))


def cost(s):
    """Contaminated items shown as clear or lost come first, then F1, then the other wrong states."""
    i = s["items"]
    return i["false_clear"] + i["not_found"], -s["f1"], i["only_possible"] + i["false_alarm"]


SPLITS = ("test", "second", "final")


def by_group(rows):
    return {"all": summary(rows), **{g: summary([r for r in rows if r["group"] == g]) for g in GROUPS}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="finetuned")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    shipped = asdict(ContactConfig())
    options = [{}] + [dict(zip(("on", "start", "share"), v)) for v in itertools.product((1.0, 3.0, 5.0, 8.0), (0.1, 0.2, 0.3), (0.6, 0.7, 0.8))]
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.tag,)) as pool:
        rows = list(pool.map(evaluate, [(o, "tune") for o in options]))
        tuned = [summary(r) for r in rows]
        best = min(range(len(options)), key=lambda i: cost(tuned[i]))
        scored = dict(zip(SPLITS, pool.map(evaluate, [({}, split) for split in SPLITS])))
    init(a.tag)
    out = {"weights": CLIPS[0]["weights"], "shipped": shipped, "best_on_tune": {**shipped, **options[best]}, "tune": tuned[0],
           **{k: by_group(v) for k, v in scored.items()}, "rows": scored, "tune_problems": [r for r in rows[0] if r["fp"] or r["fn"] or not r.get("outcome_correct", True)],
           "grid": [{"settings": o, **{k: t[k] for k in ("precision", "recall", "f1", "items")}} for o, t in zip(options, tuned)]}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/contact.json").write_text(json.dumps(out, indent=1))
    print("best on tune", options[best], cost(tuned[best]), " shipped", cost(tuned[0]))
    print("tune", tuned[0])
    for split in SPLITS:
        for g, t in out[split].items():
            print(split, g, t)
    for r in out["tune_problems"] + [r for r in sum(scored.values(), []) if r["fp"] or r["fn"] or not r.get("outcome_correct", True)]:
        print("   problem", r["clip"], [(c["pair"], round(c["start"], 1)) for c in r["wrong"]], [(m["a"], m["b"], round(m["start"], 1)) for m in r["missed"]], r.get("final"))


if __name__ == "__main__":
    main()
