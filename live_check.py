"""Guided webcam test. Start run.ps1 first and keep the browser open beside this window, then run:

    .venv\\Scripts\\python live_check.py

It takes about five minutes, uses what the app reports, and saves the numbers to results/live_check.json.
These are the first real kitchen numbers for TrackSense. Everything in RESULTS.md before that is synthetic or photos.
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
ITEMS = {"plate": 2, "bowl": 1, "cup": 1, "spoon": 1, "fork": 1}


class App:
    def __init__(self, url):
        self.url = url

    def state(self):
        return requests.get(f"{self.url}/api/state", timeout=10).json()

    def post(self, path, **body):
        r = requests.post(f"{self.url}/api/{path}", json=body, timeout=10)
        r.raise_for_status()


def left(obj):
    return min(x for x, _ in obj["polygon"])


def watch(app, seconds, pause=0.2):
    out, end = [], time.monotonic() + seconds
    while time.monotonic() < end:
        out.append(app.state())
        time.sleep(pause)
    return out


def contacts_since(state, seq):
    return [e for e in state["events"] if e["kind"] == "contact" and e["seq"] >= seq and "hands" not in e["ids"]]


def next_seq(state):
    return max((e["seq"] for e in state["events"]), default=-1) + 1


def check(app, ask, say, repeats=5):
    result = {"date": time.strftime("%Y-%m-%d %H:%M")}
    s = app.state()
    if s["status"] != "running" or s["source"]["type"] != "camera":
        raise SystemExit("The app is not showing a webcam. Choose the camera in the browser, then run this again.")

    ask("1/5  Clear the counter completely, hands out of view. Press Enter.")
    app.post("input", type="camera", id=s["source"]["id"])
    time.sleep(3)
    seen = watch(app, 5)
    result["device"], result["fps"] = seen[-1]["device"], round(sum(x["fps"] for x in seen) / len(seen), 1)
    result["objects_seen_on_empty_counter"] = len(seen[-1]["objects"])

    ask("2/5  Place two plates (left and right), a bowl, a cup, a spoon and a fork. Nothing touching. Hands away. Press Enter.")
    app.post("input", type="camera", id=s["source"]["id"])
    time.sleep(3)
    s = watch(app, 6)[-1]
    found = Counter(o["cls"] for o in s["objects"] if o["visible"])
    result["placed"], result["detected"] = ITEMS, dict(found)
    say(f"     Detected: {dict(found)}")
    plates = sorted((o for o in s["objects"] if o["cls"] == "plate"), key=left)
    if len(plates) < 2 or not found["fork"] or not found["bowl"]:
        result["stopped"] = "The plates, bowl or fork were not detected, so the remaining steps could not run"
        return result

    count = Counter()
    for i in range(repeats):
        before = {o["id"] for o in app.state()["objects"] if o["visible"] and o["cls"] == "fork"}
        seq = next_seq(app.state())
        ask(f"3/5  ({i + 1} of {repeats}) Cover the fork with your hand for three seconds, take the hand away, then press Enter.")
        s = watch(app, 2)[-1]
        after = {o["id"] for o in s["objects"] if o["visible"] and o["cls"] == "fork"}
        flagged = any(e["kind"] == "uncertain" and e["seq"] >= seq for e in s["events"])
        count["not_measured" if not before else "marked_uncertain" if flagged else "id_kept" if before == after else "lost" if not after else "id_switches"] += 1
    result["occlusions"] = {"total": repeats, **{k: count[k] for k in ("id_kept", "marked_uncertain", "id_switches", "lost", "not_measured")}}

    seq = next_seq(app.state())
    ask("4/5  Move the fork slowly past the left plate, 3 cm to its side, without touching anything. Put it back. Press Enter.")
    result["false_contacts_in_near_miss"] = len(contacts_since(app.state(), seq))

    app.post("reset")
    app.post("source", id=plates[0]["id"])
    seq = next_seq(app.state())
    ask("5/5  Touch the fork on the LEFT plate for one second, then on the BOWL, then on the RIGHT plate.\n"
        "     Keep it away from the cup and spoon. Put it down on the counter. Press Enter.")
    s = watch(app, 2)[-1]
    levels = {o["id"]: o["state"] for o in s["objects"]}
    fork_ids = [o["id"] for o in s["objects"] if o["cls"] == "fork"]
    bowl_ids = [o["id"] for o in s["objects"] if o["cls"] == "bowl"]
    others = [o for o in s["objects"] if o["cls"] in ("cup", "spoon")]
    hot = {"source", "contaminated"}
    result["chain"] = {
        "fork_contaminated": any(levels[i] in hot for i in fork_ids),
        "bowl_contaminated": any(levels[i] in hot for i in bowl_ids),
        "right_plate_contaminated": levels.get(plates[1]["id"]) in hot,
        "cup_and_spoon_untouched": all(levels[o["id"]] == "none" for o in others) if {o["cls"] for o in others} == {"cup", "spoon"} else "not measured, cup or spoon not detected",
        "contacts_reported": [e["text"] for e in contacts_since(s, seq)],
    }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:5000")
    a = p.parse_args()
    try:
        requests.get(f"{a.url}/api/state", timeout=10)
    except requests.RequestException:
        sys.exit("TrackSense is not running. Start run.ps1 in another window first.")
    result = check(App(a.url), input, print)
    path = ROOT / "results/live_check.json"
    path.parent.mkdir(exist_ok=True)
    history = json.loads(path.read_text()) if path.exists() else []
    path.write_text(json.dumps([*history, result], indent=1))
    print(json.dumps(result, indent=1))
    print(f"\nSaved to {path}. Run scripts/make_results.py to add these numbers to RESULTS.md.")
    print("A good result here still does not show that food or an object is safe.")


if __name__ == "__main__":
    main()
