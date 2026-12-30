"""Count identity errors on the identical fork clips for every attempt in SPEC.md stage 4.

Settings are chosen on the tune half only. Each true fork has one reference ID through the whole clip. For each occlusion:
  one fork covered      the camera can know which is which. Error: a fork comes back with another ID or none, without a warning.
  both forks covered    nobody can know. Error: no warning that names both forks, even if the IDs happen to be right.
A warning counts only when it is given between the start of the occlusion and the end of its scoring window, and names
the forks concerned. ID changes at any other time count as errors too.
Writes results/identity.json.
"""
import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clips import ROOT, load, majority, match  # noqa: E402

from tracksense.detect import GROUP  # noqa: E402
from tracksense.identity import ByteBoxes, IdentityConfig, IdentityTracker  # noqa: E402

CLIPS = []
SPLITS = ("test", "second", "final")
SKIP, WINDOW = 8, 20       # clear frames after an occlusion: skipped, then used to read the new IDs


def seen(clip, learned):
    """The detections of a clip, with learned ReID features in place of the colour histograms if asked."""
    if not learned:
        return clip["detections"]
    return [[replace(d, look=v) for d, v in zip(dets, looks)] for dets, looks in zip(clip["detections"], clip["learned"])]


def run_plain(clip, kind, settings):
    """ByteTrack or BoT-SORT alone. They have no way to say uncertain."""
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.byte_tracker import BYTETracker
    base = dict(track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.25, track_buffer=30, match_thresh=0.8,
                fuse_score=True, gmc_method="none", proximity_thresh=0.5, appearance_thresh=0.8, with_reid=False, model="auto")
    settings = dict(settings)
    learned = settings.pop("learned", False)
    args = SimpleNamespace(**{**base, **settings})
    tracker = (BYTETracker if kind == "bytetrack" else BOTSORT)(args)
    frames = []
    for dets in seen(clip, learned):
        dets = [d for d in dets if GROUP[d.cls] == 0]
        feats = np.array([d.look for d in dets], np.float32) if args.with_reid and dets else None
        rows = tracker.update(ByteBoxes(dets), np.zeros((720, 1280, 3), np.uint8), feats)
        frames.append([(int(r[4]), dets[int(r[-1])].box) for r in rows])
    return frames, []


def run_ours(clip, settings):
    settings = dict(settings)
    dets_of = seen(clip, settings.pop("learned", False))
    tracker = IdentityTracker(config=IdentityConfig(**settings))
    frames, flags = [], []
    for f, dets in enumerate(dets_of):
        for ids in tracker.step(f / clip["fps"], dets):
            flags.append((f, set(ids)))
        frames.append([(t.id, t.det.box) for t in tracker.visible() if GROUP[t.cls] == 0])
    return frames, flags


def score(clip, frames, flags):
    fps, n = clip["fps"], len(frames)
    matches = [match(b, s) for b, s in zip(clip["boxes"], frames)]
    forks = [k for k, c in clip["objects"].items() if c == "fork"]
    visible = {k: np.array([next((o["visible"] for o in f if o["id"] == k), 0) for f in clip["frames"]]) for k in forks}
    clear = np.flatnonzero(np.min([visible[k] > 0.97 for k in forks], axis=0))
    events = clip["occlusions"]
    edges = [(int(e["start"] * fps), int(e["end"] * fps)) for e in events] + [(n, n)]
    named_in = lambda a, b: set().union(*(ids for f, ids in flags if a <= f <= b))

    def compare(now, named):
        """Returns (changed, changed without a warning) and moves the reference."""
        changed = [k for k in forks if now[k] != ref[k]]
        silent = [k for k in changed if now[k] is None or now[k] not in named]
        ref.update({k: v for k, v in now.items() if v is not None})
        return changed, silent

    first = clear[clear < edges[0][0]]
    ref = {k: majority(matches, k, first[:SKIP + WINDOW]) for k in forks}
    rows, outside = [], 0
    outside += bool(compare({k: majority(matches, k, first[-SKIP:]) for k in forks}, named_in(0, edges[0][0]))[1])
    for i, e in enumerate(events):
        start, end = edges[i]
        after = clear[(clear >= end) & (clear < edges[i + 1][0])]
        window, rest = after[SKIP:SKIP + WINDOW], after[SKIP + WINDOW:]
        assert len(window) >= 10, f"{clip['clip']}: too few clear frames after occlusion {i}"
        named = named_in(start - 15, window[-1])
        now = {k: majority(matches, k, window) for k in forks}
        changed, silent = compare(now, named)
        both = all(now[k] in named for k in forks)
        rows.append({"clip": clip["clip"], "kind": e["kind"], "start": e["start"], "ambiguous": e["ambiguous"], "changed": bool(changed),
                     "silent": bool(silent), "both_named": both, "any_named": any(v in named for v in now.values()),
                     "missing": None in now.values(), "outside": False})
        if len(rest) >= SKIP and compare({k: majority(matches, k, rest[-SKIP:]) for k in forks}, named_in(window[-1], rest[-1]))[1]:
            rows[-1]["outside"] = True
    rows[0]["outside"] |= bool(outside)
    return rows


def summary(rows):
    n = len(rows)
    if not n:
        raise SystemExit("No occlusions were scored")
    known = [r for r in rows if not r["ambiguous"]]
    unknown = [r for r in rows if r["ambiguous"]]
    outside = sum(r["outside"] for r in rows)
    switches = sum(r["silent"] for r in rows) + outside
    guesses = sum(not r["both_named"] for r in unknown)
    errors = sum(r["silent"] for r in known) + guesses + outside
    return {
        "clips": len({r["clip"] for r in rows}), "occlusions": n, "knowable": len(known), "ambiguous": len(unknown),
        "id_switches": switches, "id_switches_per_10": round(10 * switches / n, 2), "of_which_outside_occlusions": outside,
        "silent_guesses_on_ambiguous": guesses, "errors": errors, "errors_per_10": round(10 * errors / n, 2),
        "knowable_kept": sum(not r["changed"] and not r["any_named"] for r in known),
        "knowable_needlessly_uncertain": sum(not r["changed"] and r["any_named"] for r in known),
        "knowable_changed_with_warning": sum(r["changed"] and not r["silent"] for r in known),
        "changed_warned_or_not": sum(r["changed"] for r in rows),
        "id_missing_after": sum(r["missing"] for r in rows),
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


def cost(s):
    """Errors first. Then warnings where the camera could have known, so that always being unsure never wins a tie."""
    return s["errors"], s["knowable_needlessly_uncertain"] + s["knowable_changed_with_warning"], s["id_missing_after"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="finetuned")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    track = grid(track_buffer=[30, 90, 300], match_thresh=[0.7, 0.8, 0.95], track_high_thresh=[0.25, 0.45])
    track = [{**t, "new_track_thresh": t["track_high_thresh"]} for t in track]
    hold = [{}] + grid(high=[0.2, 0.25, 0.3, 0.45], buffer=[4, 8], near=[0.3, 0.45], covered=[0.02, 0.1], settle_frames=[10, 20])
    reid = lambda learned, limits: [{**t, "with_reid": True, "appearance_thresh": s, "proximity_thresh": q, **({"learned": True} if learned else {})}
                                    for t in track[::2] for s in limits for q in (0.5, 0.05)]
    look = lambda learned: [{"use_look": True, "look_margin": m, **({"learned": True} if learned else {})} for m in (0.02, 0.05, 0.1)]
    attempts = [
        ("0a ByteTrack defaults", "bytetrack", [{}]),
        ("0b BoT-SORT defaults", "botsort", [{}]),
        ("1a ByteTrack tuned", "bytetrack", track),
        ("1b BoT-SORT tuned", "botsort", track),
        ("2 Hand aware hold", "ours", hold),
        ("3a BoT-SORT with ReID network", "botsort", reid(True, (0.8, 0.5))),
        ("3b Hand aware hold with ReID network", "ours", look(True)),
        ("3c BoT-SORT with colour histogram", "botsort", reid(False, (0.8, 0.5))),
        ("3d Hand aware hold with colour histogram", "ours", look(False)),
        ("App as shipped", "ours", [{}]),
    ]
    results, best_hold = {}, {}
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.tag,)) as pool:
        for name, kind, options in attempts:
            if name[:2] in ("3b", "3d"):
                options = [{**best_hold, **o} for o in options]
            tuned = [summary(r) for r in pool.map(evaluate, [(kind, o, "tune") for o in options])]
            best = min(range(len(options)), key=lambda i: cost(tuned[i]))
            if name.startswith("2"):
                best_hold = options[best]
            scored = dict(zip(SPLITS, pool.map(evaluate, [(kind, options[best], split) for split in SPLITS])))
            t = summary(scored["final"])
            results[name] = {"settings": options[best], "tried": len(options), "tune": tuned[best], **{k: summary(v) for k, v in scored.items()},
                             "failures": [r for r in sum(scored.values(), []) if r["silent"] or r["outside"] or (r["ambiguous"] and not r["both_named"])]}
            print(f"{name:42} tune {cost(tuned[best])}  final errors {t['errors']}/{t['occlusions']}  switches {t['id_switches']}"
                  f"  silent {t['silent_guesses_on_ambiguous']}/{t['ambiguous']}  kept {t['knowable_kept']}/{t['knowable']}"
                  f"  needless {t['knowable_needlessly_uncertain']}  changed+warned {t['knowable_changed_with_warning']}  {options[best]}", flush=True)
    init(a.tag)
    out = {"weights": CLIPS[0]["weights"], "shipped": asdict(IdentityConfig()), "attempts": results}
    path = ROOT / "results/identity.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
