"""Play the synthetic contact chain clip through the running app and compare the final states with the ground truth.

Start the app with run.ps1 -Demo, then in a second window: .venv\\Scripts\\python scripts/check_chain.py
Saves results/chain_check.json. Exits with 1 when a state is wrong, and says whether a GPU was used.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CLIP = "contact_chain_01"
CUTLERY = {"fork", "knife", "spoon"}


def centre(points):
    xs, ys = zip(*points)
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


def assign(truth, frame, objects):
    """Truth name to the object the app shows there. Only the position and dish or cutlery are used. None unless exactly one fits."""
    out, (w, h) = {}, truth["size"]
    for o in truth["frames"][frame]:
        if o["id"] == "hand" or not o["box"]:
            continue
        x0, y0, x1, y1 = o["box"]
        inside = [s["id"] for s in objects if s["visible"] and (s["cls"] in CUTLERY) == (truth["objects"][o["id"]] in CUTLERY)
                  for x, y in [centre(s["polygon"])] if x0 < x * w < x1 and y0 < y * h < y1]
        out[o["id"]] = inside[0] if len(inside) == 1 else None
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:5000")
    p.add_argument("--timeout", type=int, default=900)
    a = p.parse_args()
    truth = json.loads((ROOT / f"data/scenes/contact_chain/{CLIP}.json").read_text())
    state = lambda: requests.get(f"{a.url}/api/state", timeout=10).json()

    def post(path, **body):
        requests.post(f"{a.url}/api/{path}", json=body, timeout=10).raise_for_status()

    def wait(*statuses):
        end = time.monotonic() + a.timeout
        while time.monotonic() < end:
            s = state()
            if s["status"] in statuses:
                return s
            if s["status"] == "error":
                sys.exit(s["message"])
            time.sleep(0.2)
        sys.exit(f"Timed out waiting for {statuses}")

    post("input", type="file", id=f"{CLIP}.mp4")
    time.sleep(0.5)
    s = wait("paused")
    source = assign(truth, 0, s["objects"])[truth["outcome"]["source"]]
    if not source:
        sys.exit("The source plate was not detected in the first frame")
    post("source", id=source)
    post("play", playing=True)
    began = time.monotonic()
    s = wait("ended")
    seconds = time.monotonic() - began
    ids, states = assign(truth, len(truth["frames"]) - 1, s["objects"]), {o["id"]: o for o in s["objects"]}
    want = {truth["outcome"]["source"]: "source", **{n: "contaminated" for n in truth["outcome"]["contaminated"][1:]},
            **{n: "none" for n in truth["outcome"]["clear"]}}
    rows, correct = [], True
    for name, expected in want.items():
        got = states[ids[name]]["state"] if ids[name] else "not found"
        correct &= got == expected
        named_right = bool(ids[name]) and states[ids[name]]["cls"] == truth["objects"][name]
        rows.append({"item": name, "id": ids[name], "expected": expected, "got": got, "class_correct": named_right})
        print(f"{name:8} {ids[name] or '-':9} expected {expected:13} got {got:13} {'ok' if got == expected else 'WRONG'}"
              f"{'' if named_right else '   (the app calls it another kind of item)'}")
    for e in s["events"]:
        print(f"  {e['time']:6.2f}  {e['text']}")
    gpu = s["device"] != "CPU"
    print(f"device {s['device']}, {len(truth['frames'])} frames in {seconds:.1f} s, all states correct: {correct}, ran on a GPU: {gpu}")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/chain_check.json").write_text(json.dumps(
        {"clip": CLIP, "device": s["device"], "seconds": round(seconds, 1), "correct": correct, "items": rows}, indent=1))
    sys.exit(0 if correct else 1)


if __name__ == "__main__":
    main()
