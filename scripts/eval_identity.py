"""Count identity errors on the identical fork clips for every attempt in SPEC.md stage 4.

Settings are chosen on the tune half only. For each occlusion:
  one fork covered      the camera can know which is which. Error: a fork comes back with another ID, unflagged.
  both forks covered    nobody can know. Correct: flagged uncertain. Error: any unflagged answer, right or wrong.
Writes results/identity.json.
"""
import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clips import ROOT, load, majority, match  # noqa: E402

from tracksense.detect import GROUP  # noqa: E402
from tracksense.identity import ByteBoxes, IdentityConfig, IdentityTracker  # noqa: E402

CLIPS = []


def run_plain(clip, kind, settings):
    """ByteTrack or BoT-SORT alone. They have no way to say uncertain."""
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.byte_tracker import BYTETracker
    base = dict(track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.25, track_buffer=30, match_thresh=0.8,
                fuse_score=True, gmc_method="none", proximity_thresh=0.5, appearance_thresh=0.8, with_reid=False, model="auto")
    args = SimpleNamespace(**{**base, **settings})
    tracker = (BYTETracker if kind == "bytetrack" else BOTSORT)(args)
    frames = []
    for dets in clip["detections"]:
        dets = [d for d in dets if GROUP[d.cls] == 0]
        feats = np.array([d.look for d in dets], np.float32) if args.with_reid and dets else None
        rows = tracker.update(ByteBoxes(dets), np.zeros((720, 1280, 3), np.uint8), feats)
        frames.append([(int(r[4]), r[:4]) for r in rows])
    return frames, []


def run_ours(clip, settings):
    tracker = IdentityTracker(config=IdentityConfig(**settings))
    frames, flags = [], []
    for f, dets in enumerate(clip["detections"]):
        for ids in tracker.step(f / clip["fps"], dets):
            flags.append((f, set(ids)))
        frames.append([(t.id, t.det.box) for t in tracker.visible() if GROUP[t.cls] == 0])
    return frames, flags


def score(clip, frames, flags):
    fps, n = clip["fps"], len(frames)
    matches = [match(b, s) for b, s in zip(clip["boxes"], frames)]
    forks = [k for k, c in clip["objects"].items() if c == "fork"]
    visible = {k: np.array([next((o["visible"] for o in f if o["id"] == k), 0) for f in clip["frames"]]) for k in forks}
    clear = np.min([visible[k] > 0.97 for k in forks], axis=0)
    # Forks that reappear a moment apart give two back to back entries. Without clear frames between them it is one event.
    events = []
    for e in clip["occlusions"]:
        if events and clear[int(events[-1]["end"] * fps):int(e["start"] * fps)].sum() < 8:
            events[-1] = {**events[-1], "end": e["end"], "ambiguous": events[-1]["ambiguous"] or e["ambiguous"]}
        else:
            events.append(e)
    rows, previous = [], -1
    for i, e in enumerate(events):
        start, end = int(e["start"] * fps), int(e["end"] * fps)
        limit = int(events[i + 1]["start"] * fps) if i + 1 < len(events) else n
        before = [f for f in range(max(0, start - 60), start) if clear[f]][-8:]
        after = [f for f in range(end, limit) if clear[f]][8:28]
        was = {k: majority(matches, k, before) for k in forks}
        now = {k: majority(matches, k, after) for k in forks}
        last = after[-1] if after else limit
        flagged = any(previous < f <= last for f, _ in flags)
        previous = last
        same = all(was[k] == now[k] and now[k] is not None for k in forks)
        rows.append({"clip": clip["clip"], "kind": e["kind"], "ambiguous": e["ambiguous"], "flagged": flagged, "same": same,
                     "missing": any(now[k] is None for k in forks)})
    return rows


def summary(rows):
    n = max(1, len(rows))
    known = [r for r in rows if not r["ambiguous"]]
    unknown = [r for r in rows if r["ambiguous"]]
    wrong = sum(not r["same"] and not r["flagged"] for r in rows)
    silent = sum(not r["flagged"] for r in unknown)
    errors = sum(not r["same"] and not r["flagged"] for r in known) + silent
    return {
        "occlusions": len(rows), "knowable": len(known), "ambiguous": len(unknown),
        "id_switches": wrong, "id_switches_per_10": round(10 * wrong / n, 2),
        "silent_guesses_on_ambiguous": silent, "errors": errors, "errors_per_10": round(10 * errors / n, 2),
        "knowable_kept": sum(r["same"] and not r["flagged"] for r in known),
        "knowable_flagged_uncertain": sum(r["flagged"] for r in known),
        "ambiguous_flagged": sum(r["flagged"] for r in unknown), "id_missing_after": sum(r["missing"] for r in rows),
    }


def evaluate(job):
    kind, settings, split = job
    rows = []
    for clip in CLIPS:
        if split in (None, clip["split"]):
            out = run_ours(clip, settings) if kind == "ours" else run_plain(clip, kind, settings)
            rows += score(clip, *out)
    return rows


def grid(**axes):
    return [dict(zip(axes, v)) for v in itertools.product(*axes.values())]


def init(tag):
    CLIPS.extend(load(["identical_forks"], tag))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="finetuned")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    track = grid(track_buffer=[30, 90, 300], match_thresh=[0.7, 0.8, 0.95], track_high_thresh=[0.25, 0.45])
    track = [{**t, "new_track_thresh": t["track_high_thresh"]} for t in track]
    hold = grid(buffer=[4, 8], near=[0.3, 0.45], covered=[0.6, 0.75, 0.9], settle_frames=[12, 24], high=[0.3, 0.45])
    attempts = [
        ("0a ByteTrack defaults", "bytetrack", [{}]),
        ("0b BoT-SORT defaults", "botsort", [{}]),
        ("1a ByteTrack tuned", "bytetrack", track),
        ("1b BoT-SORT tuned", "botsort", track),
        ("2 Hand aware hold", "ours", hold),
        ("3a BoT-SORT tuned with ReID", "botsort", [{**t, "with_reid": True, "appearance_thresh": s, "proximity_thresh": q}
                                                   for t in track[::2] for s in (0.8, 0.5) for q in (0.5, 0.05)]),
        ("3b Hand aware hold with ReID", "ours", [{"use_look": True, "look_margin": m} for m in (0.02, 0.05, 0.1)]),
    ]
    results, best_hold = {}, {}
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.tag,)) as pool:
        for name, kind, options in attempts:
            if name.startswith("3b"):
                options = [{**best_hold, **o} for o in options]
            tuned = [summary(r) for r in pool.map(evaluate, [(kind, o, "tune") for o in options])]
            best = min(range(len(options)), key=lambda i: (tuned[i]["errors"], tuned[i]["knowable_flagged_uncertain"], tuned[i]["id_missing_after"]))
            if name.startswith("2"):
                best_hold = options[best]
            rows = pool.submit(evaluate, (kind, options[best], "test")).result()
            results[name] = {"settings": options[best], "tried": len(options), "tune": tuned[best], "test": summary(rows),
                             "test_failures": [r for r in rows if (r["ambiguous"] and not r["flagged"]) or (not r["ambiguous"] and not r["same"])]}
            t = results[name]["test"]
            print(f"{name:32} tune {tuned[best]['errors']}/{tuned[best]['occlusions']}  test errors {t['errors']}/{t['occlusions']}"
                  f"  id switches {t['id_switches']}  silent {t['silent_guesses_on_ambiguous']}/{t['ambiguous']}"
                  f"  kept {t['knowable_kept']}/{t['knowable']}  needlessly uncertain {t['knowable_flagged_uncertain']}  {options[best]}", flush=True)
    results["defaults"] = asdict(IdentityConfig())
    path = ROOT / "results/identity.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
