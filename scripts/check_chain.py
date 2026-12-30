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


def centre(points):
    xs, ys = zip(*points)
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


def assign(truth, frame, objects):
    """Truth name to the object the app shows there. Only position and class are used. None when nothing is there."""
    out, (w, h) = {}, truth["size"]
    for o in truth["frames"][frame]:
        if o["id"] == "hand" or not o["box"]:
            continue
        x0, y0, x1, y1 = o["box"]
        x, y = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
        near = [(abs(a - x) + abs(b - y), s["id"]) for s in objects
                if s["visible"] and s["cls"] == truth["objects"][o["id"]] for a, b in [centre(s["polygon"])]]
        out[o["id"]] = min(near)[1] if near and min(near)[0] < 0.06 else None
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
    post("play")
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
        rows.append({"item": name, "id": ids[name], "expected": expected, "got": got})
        print(f"{name:8} {ids[name] or '-':9} expected {expected:13} got {got:13} {'ok' if got == expected else 'WRONG'}")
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
