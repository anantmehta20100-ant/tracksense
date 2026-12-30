"""Random scenes with two identical forks that one or two hands cover, move and carry out of the picture. Counts how often the source ends up shown as clean without a warning.

    python scripts/stress_identity.py --scenes 3000 --first 100000
Scripted boxes stand in for the detector, so this tests only the identity logic. Writes results/stress.json.
"""
import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from helpers import det, hand  # noqa: E402
from test_scenarios import cut  # noqa: E402

from tracksense.detect import remove_duplicates  # noqa: E402
from tracksense.graph import Level  # noqa: E402
from tracksense.pipeline import Pipeline  # noqa: E402


def travel(h, forks, x, y, speed):
    while True:
        dx, dy = x - h["x"], y - h["y"]
        far = max(1e-6, (dx * dx + dy * dy) ** 0.5)
        part = min(1.0, speed / far)
        h["x"], h["y"] = h["x"] + dx * part, h["y"] + dy * part
        if h["held"]:
            forks[h["held"]][0] += dx * part
            forks[h["held"]][1] += dy * part
        yield
        if part == 1.0:
            return


def act(r, h, hands, forks):
    """Go to a fork, cover or grip it, maybe carry it somewhere, leave."""
    for _ in range(r.choice([1, 2])):
        name, grip, speed = r.choice("AB"), r.choice([0, 20, 60, 110, 130, 150]), r.choice([12, 20, 28, 40])
        middle = h["w"] / 2 - 15
        yield from travel(h, forks, forks[name][0] - middle, 740, 60)
        yield from travel(h, forks, forks[name][0] - middle, forks[name][1] + grip, speed)
        if r.random() < 0.75 and all(o["held"] != name for o in hands):
            h["held"] = name
        for _ in range(r.randrange(3, 45)):
            yield
        if h["held"]:
            if r.random() < 0.25:       # out of the picture and back
                yield from travel(h, forks, h["x"], 1040, speed)
                for _ in range(r.choice([5, 20, 60])):
                    yield
            x, y = r.randrange(150, 1050), r.randrange(80, 300)
            other = forks["B" if name == "A" else "A"][0]
            if h["y"] > 740:
                yield from travel(h, forks, (other + 60 if abs(x - other) < 45 else x) - middle, 1040, 60)
            yield from travel(h, forks, (other + 60 if abs(x - other) < 45 else x) - middle, y + grip, speed)
            for _ in range(r.randrange(2, 20)):
                yield
            h["held"] = None
        yield from travel(h, forks, h["x"], 740, speed)


def play(job):
    seed, count, miss = job
    r = random.Random(seed)
    a = [r.randrange(200, 1000), r.randrange(80, 300)]
    b = [r.choice([x for x in range(200, 1000) if abs(x - a[0]) > 45]), r.randrange(80, 300)]
    forks, pipe, frame = {"A": a, "B": b}, Pipeline((1280, 720)), 0
    hands = [{"x": r.randrange(100, 1100), "y": 740, "w": r.choice([70, 90, 120, 150]), "held": None} for _ in range(count)]

    def step():
        nonlocal frame
        boxes = [hand(h["x"], h["y"], h["w"], 720) for h in hands if h["y"] < 715]
        seen = []
        for x, y in forks.values():
            if y > 690:
                continue
            d = det("fork", x, y, 30, min(200, 720 - y))
            for h in boxes:
                d = d and cut(d, h)
            if d and r.random() >= miss:
                seen.append(d)
        pipe.step(frame / 30, remove_duplicates(seen + boxes, (1280, 720)))
        frame += 1

    def at(p):
        return next((t.id for t in pipe.identity.visible() if abs(t.det.box[0] - p[0]) < 12 and abs(t.det.box[1] - p[1]) < 12), None)

    for _ in range(20):
        step()
    if at(a) is None:
        return "skipped", seed
    pipe.mark_source(at(a))
    running = [(act(r, h, hands, forks), r.randrange(30)) for h in hands]
    while running and frame < 1500:
        running = [(g, wait - 1) for g, wait in running if wait > 0 or next(g, g) is not g]
        step()
    for _ in range(60):
        step()
    if abs(a[0] - b[0]) < 35 and abs(a[1] - b[1]) < 200:
        return "skipped", seed
    source, twin = at(a), at(b)
    if source is None or twin is None:
        return "lost", seed
    level, unsure = pipe.graph.level, pipe.graph.is_uncertain
    if level(source) == Level.NONE and not unsure(source):
        return "silent", seed
    if unsure(source):
        return "warned", seed
    return "right" if level(twin) == Level.NONE else "touched", seed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=int, default=3000)
    p.add_argument("--first", type=int, default=0, help="first random seed")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    out = {"first_seed": a.first, "groups": {}}
    with ProcessPoolExecutor(a.workers) as pool:
        for name, hands, miss in (("one hand", 1, 0.0), ("two hands", 2, 0.0), ("one hand, 5% of detections missing", 1, 0.05)):
            got = list(pool.map(play, [(a.first + i, hands, miss) for i in range(a.scenes // 3)], chunksize=8))
            out["groups"][name] = {"scenes": len(got), **Counter(k for k, _ in got)}
            print(name, out["groups"][name], "silent or lost seeds", [s for k, s in got if k in ("silent", "lost")][:20], flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/stress.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
