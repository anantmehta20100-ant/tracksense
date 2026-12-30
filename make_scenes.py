"""Render synthetic top down kitchen clips with per frame ground truth.

    python make_scenes.py                      all 55 test clips into data/scenes
    python make_scenes.py --only contact_chain --count 1
    python make_scenes.py --round 2            35 more clips, for the second test
    python make_scenes.py --round 3            35 more clips, for the final test
    python make_scenes.py --stills 1000        training images from train2017 cutouts

Test clips use only COCO val2017 cutouts. Training images use only train2017 cutouts.
Contacts in the ground truth are measured from the full object silhouettes, never typed in.
"""
import argparse
import json
import os
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests
from pycocotools import mask as rle

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw"
COCO = "https://s3.amazonaws.com/images.cocodataset.org"
W, H, FPS = 1280, 720, 30
PX_PER_MM = 1.1
SIZE_MM = {"plate": 215, "bowl": 150, "cup": 92, "fork": 190, "knife": 210, "spoon": 175, "hand": 330}
LAYER = {"plate": 0, "bowl": 1, "cup": 2, "knife": 3, "spoon": 3, "fork": 3, "hand": 4}
GROUPS = {"moving": 10, "identical_forks": 20, "contact_chain": 10, "near_miss": 10, "wrong_order": 5}
LATER = {"moving": 5, "identical_forks": 10, "contact_chain": 10, "near_miss": 5, "wrong_order": 5}
CLASSES = ["fork", "knife", "spoon", "bowl", "cup", "plate", "person"]


def rot(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


# cutouts ---------------------------------------------------------------------------------------

def load_photo(item):
    path = RAW / item["split"] / f"{item['image']:012d}.jpg"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(f"{COCO}/{item['split']}/{path.name}", timeout=60)
        r.raise_for_status()
        tmp = path.with_suffix(f".{os.getpid()}.part")
        tmp.write_bytes(r.content)
        tmp.replace(path)
    return cv2.imread(str(path))


def canonical(item, size, rng):
    """RGBA float sprite: long axis vertical, head up, plates stretched back to circles."""
    photo = load_photo(item)
    pts = np.array(item["polygon"], np.float32).reshape(-1, 2)
    if item["name"] == "plate":
        pts = cv2.convexHull(pts).reshape(-1, 2)
    alpha = np.zeros(photo.shape[:2], np.uint8)
    cv2.fillPoly(alpha, [pts.round().astype(np.int32)], 255)
    alpha = cv2.erode(alpha, np.ones((3, 3), np.uint8))
    name = item["name"]
    if name == "plate":
        (cx, cy), (a, b), deg = cv2.fitEllipse(cv2.convexHull(pts))
        fix = np.diag([size / a, size / b]) @ rot(-deg)
        center = np.array([cx, cy])
    else:
        center = pts.mean(0)
        if name in ("bowl", "cup"):
            fix = np.eye(2)
        else:
            _, _, axes = np.linalg.svd(pts - center, full_matrices=False)
            fix = rot(-90 - np.rad2deg(np.arctan2(axes[0, 1], axes[0, 0])))
        if name == "hand":
            h, w = photo.shape[:2]
            edge = np.minimum.reduce([pts[:, 0], pts[:, 1], w - pts[:, 0], h - pts[:, 1]]) < 4
            if (fix @ (pts[edge].mean(0) - center))[1] < 0:
                fix = rot(180) @ fix
        fix = rot(180 * item["turn"]) @ fix
    q = (pts - center) @ fix.T
    lo, hi = q.min(0), q.max(0)
    if name != "plate":
        fix = fix * (size / max(hi - lo))
        q = (pts - center) @ fix.T
        lo, hi = q.min(0), q.max(0)
    w, h = np.ceil(hi - lo).astype(int) + 4
    shift = np.array([w / 2, h / 2]) - fix @ center - (lo + hi) / 2
    m = np.hstack([fix, shift[:, None]])
    scale = np.sqrt(abs(np.linalg.det(fix)))
    src = photo.astype(np.float32)
    if scale < 0.8:
        k = 0.45 / scale
        src = cv2.GaussianBlur(src, (0, 0), k)
    rgb = cv2.warpAffine(src, m, (int(w), int(h)), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    a = cv2.warpAffine(alpha, m, (int(w), int(h)), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
    rgb = np.clip((rgb - 128) * rng.uniform(0.9, 1.1) + 128 + rng.uniform(-12, 12), 0, 255)
    return np.dstack([rgb, a]).astype(np.float32)


def with_sleeve(arm, rng):
    """Extend the arm off frame with a plain sleeve so the cut end is never visible."""
    h, w = arm.shape[:2]
    solid = arm[..., 3] > 0.5
    rows = solid.sum(1)
    width = int(np.clip(rows[int(h * 0.7):int(h * 0.95)].max() * 1.15, 105, 170))
    start = int(h * rng.uniform(0.72, 0.85))
    cols = np.flatnonzero(solid[min(start + 5, h - 1)])
    mid = cols.mean() if len(cols) else w / 2
    pad = width
    out = np.zeros((h + 1000, w + 2 * pad, 4), np.float32)
    out[:h, pad:pad + w] = arm
    x = np.linspace(-1, 1, width)
    shade = 0.55 + 0.45 * np.sqrt(np.clip(1 - x ** 2, 0, 1))
    length = out.shape[0] - start
    folds = cv2.GaussianBlur(rng.normal(0, 1, (length, width)).astype(np.float32), (0, 0), 22, sigmaY=7)
    folds = 1 + 0.05 * folds / (folds.std() + 1e-6)
    color = np.array(rng.uniform(25, 225) + rng.uniform(-35, 35, 3)).clip(10, 240)
    x0 = int(np.clip(mid + pad - width / 2, 0, out.shape[1] - width))
    out[start:, x0:x0 + width, :3] = np.clip(color * shade[None, :, None] * folds[..., None], 0, 255)
    out[start:, x0:x0 + width, 3] = 1
    return out


class Sprite:
    def __init__(self, item, cls, rng, scale=1.0):
        self.cls = cls
        size = SIZE_MM[item["name"]] * PX_PER_MM * scale
        img = canonical(item, size, rng)
        self.length = img.shape[0]
        self.origin = np.array([img.shape[1] / 2, img.shape[0] / 2])
        if item["name"] == "hand":
            tip = img.shape[0] * 0.12
            solid = np.flatnonzero(img[int(tip), :, 3] > 0.5)
            x = solid.mean() if len(solid) else img.shape[1] / 2
            body = with_sleeve(img, rng)
            self.origin = np.array([x + (body.shape[1] - img.shape[1]) / 2, tip])
            img = body
        self.img = img
        self.solid = img[..., 3] > 0.5
        ys, xs = np.nonzero(self.solid)
        pick = rng.choice(len(xs), min(500, len(xs)), replace=False)
        self.points = np.stack([xs[pick], ys[pick]], 1) - self.origin
        self.cache = None

    def matrix(self, pose):
        r = rot(pose[2])
        return np.hstack([r, (np.array(pose[:2]) - r @ self.origin)[:, None]])

    def place(self, pose):
        """Warp to the frame, returning (y0, x0, rgba patch) or None when off frame."""
        key = tuple(np.round(pose, 2))
        if self.cache and self.cache[0] == key:
            return self.cache[1]
        h, w = self.img.shape[:2]
        m = self.matrix(pose)
        corners = np.array([[0, 0], [w, 0], [0, h], [w, h]]) @ m[:, :2].T + m[:, 2]
        x0, y0 = np.floor(corners.min(0)).astype(int) - 1
        x1, y1 = np.ceil(corners.max(0)).astype(int) + 1
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        patch = None
        if x1 > x0 and y1 > y0:
            m = m.copy()
            m[:, 2] -= (x0, y0)
            patch = (y0, x0, cv2.warpAffine(self.img, m, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR))
            if not (patch[2][..., 3] > 0.5).any():
                patch = None
        self.cache = (key, patch)
        return patch


def pool(role):
    items = [p for p in json.loads((ROOT / "assets/cutouts.json").read_text()) if p["role"] == role]
    return {n: [p for p in items if p["name"] == n] for n in SIZE_MM}


# rendering -------------------------------------------------------------------------------------

def noise(rng, h, w, sx, sy):
    small = rng.normal(0, 1, (max(2, int(h / sy) + 2), max(2, int(w / sx) + 2))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def counter(rng):
    kind = rng.choice(["wood", "marble", "granite", "plain", "tiles", "cloth"])
    base = {"wood": (60, 105, 160), "marble": (225, 228, 230), "granite": (95, 95, 100),
            "plain": rng.uniform(60, 230) + rng.uniform(-25, 25, 3), "tiles": (205, 215, 220),
            "cloth": rng.uniform(70, 220, 3)}[kind]
    base = np.array(base, np.float32) * rng.uniform(0.75, 1.15)
    t = np.zeros((H, W), np.float32)
    if kind == "wood":
        for sx, sy, a in [(500, 9, 0.07), (260, 3, 0.05), (900, 60, 0.08)]:
            t += a * noise(rng, H, W, sx, sy)
        plank = int(rng.uniform(110, 230))
        for y in range(0, H, plank):
            t[y:y + plank] += rng.uniform(-0.08, 0.08)
            t[y:y + 2] -= 0.25
        if rng.random() < 0.4:
            t = cv2.resize(t.T, (W, H))
    elif kind == "marble":
        n = noise(rng, H, W, 240, 170) + 0.5 * noise(rng, H, W, 90, 70)
        t = 0.02 * noise(rng, H, W, 200, 200) - 0.22 * np.exp(-(n / 0.09) ** 2)
    elif kind == "granite":
        t = 0.18 * noise(rng, H, W, 3, 3) + 0.10 * noise(rng, H, W, 9, 9)
    elif kind == "plain":
        t = 0.02 * noise(rng, H, W, 5, 5)
    elif kind == "tiles":
        side = int(rng.uniform(130, 220))
        t = 0.025 * noise(rng, H, W, 60, 60)
        t[::side] = t[1::side] = t[2::side] = -0.25
        t[:, ::side] = t[:, 1::side] = t[:, 2::side] = -0.25
    else:
        yy, xx = np.mgrid[0:H, 0:W]
        t = (0.05 * np.sin(xx * 1.9) * np.sin(yy * 1.9) + 0.05 * noise(rng, H, W, 180, 180)).astype(np.float32)
        if rng.random() < 0.5:
            t += 0.10 * ((xx // int(rng.uniform(40, 90))) % 2)
    return np.clip(base * (1 + t[..., None]), 0, 255).astype(np.float32)


class Look:
    """Lighting, shadow and sensor noise for one clip."""

    def __init__(self, rng):
        self.rng = rng
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        far = np.hypot(xx - cx, yy - cy) / np.hypot(W, H)
        self.vignette = (1.08 - rng.uniform(0.1, 0.4) * far)[..., None].astype(np.float32)
        self.tint = np.array(rng.uniform(0.94, 1.06, 3), np.float32)
        self.gain = rng.uniform(0.82, 1.1)
        self.swing = rng.uniform(0.02, 0.10)
        self.period = rng.uniform(3, 9)
        self.shadow = (rng.uniform(-9, 9), rng.uniform(3, 11), rng.uniform(0.2, 0.42))
        sigma = rng.uniform(2, 6)
        self.grain = [rng.normal(0, sigma, (H + 64, W + 64, 1)).astype(np.float32) for _ in range(4)]

    def finish(self, img, t):
        g = self.gain * (1 + self.swing * np.sin(2 * np.pi * t / self.period))
        y, x = self.rng.integers(0, 64, 2)
        n = self.grain[self.rng.integers(4)][y:y + H, x:x + W]
        return np.clip(img * self.vignette * self.tint * g + n, 0, 255).astype(np.uint8)


def draw(background, sprites, poses, look, speeds=None):
    """Composite the scene. Returns image, a map of the topmost sprite index, and full silhouettes."""
    img = background.copy()
    owner = np.full((H, W), -1, np.int8)
    full = {}
    order = sorted(sprites, key=lambda n: LAYER["hand" if sprites[n].cls == "person" else sprites[n].cls])
    names = list(sprites)
    dx, dy, dark = look.shadow
    for n in order:
        patch = sprites[n].place(poses[n])
        if patch is None:
            continue
        y0, x0, rgba = patch
        h, w = rgba.shape[:2]
        solid = rgba[..., 3] > 0.5
        full[n] = (y0, x0, solid)
        owner[y0:y0 + h, x0:x0 + w][solid] = names.index(n)
        v = speeds[n] if speeds else (0, 0)
        if np.hypot(*v) > 4:
            k = int(min(np.hypot(*v) * 0.5, 15)) | 1
            line = np.zeros((k, k), np.float32)
            d = np.array(v) / np.hypot(*v) * (k // 2)
            c = k // 2
            cv2.line(line, (int(round(c - d[0])), int(round(c - d[1]))), (int(round(c + d[0])), int(round(c + d[1]))), 1)
            pre = rgba.copy()
            pre[..., :3] *= pre[..., 3:]
            pre = cv2.filter2D(pre, -1, line / line.sum(), borderType=cv2.BORDER_REPLICATE)
            rgba = pre
            premultiplied = True
        else:
            premultiplied = False
        a = rgba[..., 3:]
        lift = 1.6 if sprites[n].cls == "person" else 1.0
        pad = 24
        shadow = cv2.GaussianBlur(cv2.copyMakeBorder(rgba[..., 3], pad, pad, pad, pad, cv2.BORDER_CONSTANT), (0, 0), 6)
        sy, sx = y0 - pad + int(dy * lift), x0 - pad + int(dx * lift)
        ya, xa, yb, xb = max(sy, 0), max(sx, 0), min(sy + h + 2 * pad, H), min(sx + w + 2 * pad, W)
        if yb > ya and xb > xa:
            img[ya:yb, xa:xb] *= 1 - dark * shadow[ya - sy:yb - sy, xa - sx:xb - sx, None]
        roi = img[y0:y0 + h, x0:x0 + w]
        roi *= 1 - a
        roi += rgba[..., :3] if premultiplied else rgba[..., :3] * a
    return img, owner, full


def gap(a, b, reach=60):
    """Pixel distance between two silhouettes, 0 when they overlap, reach when further than that."""
    (ya, xa, ma), (yb, xb, mb) = a, b
    y0, x0 = max(ya, yb) - reach, max(xa, xb) - reach
    y1 = min(ya + ma.shape[0], yb + mb.shape[0]) + reach
    x1 = min(xa + ma.shape[1], xb + mb.shape[1]) + reach
    if y1 <= y0 or x1 <= x0:
        return reach
    canvas = []
    for y, x, m in (a, b):
        c = np.zeros((y1 - y0, x1 - x0), np.uint8)
        yy0, xx0, yy1, xx1 = max(y, y0), max(x, x0), min(y + m.shape[0], y1), min(x + m.shape[1], x1)
        if yy1 > yy0 and xx1 > xx0:
            c[yy0 - y0:yy1 - y0, xx0 - x0:xx1 - x0] = m[yy0 - y:yy1 - y, xx0 - x:xx1 - x]
        canvas.append(c)
    if not canvas[0].any() or not canvas[1].any():
        return reach
    d = cv2.distanceTransform(1 - canvas[0], cv2.DIST_L2, 5)
    return float(min(reach, max(0.0, d[canvas[1] > 0].min() - 1 if not (canvas[0] & canvas[1]).any() else 0.0)))


# choreography ----------------------------------------------------------------------------------

class Timeline:
    def __init__(self, poses):
        self.now = {k: np.array(v, float) for k, v in poses.items()}
        self.rows = [dict(self.now)]

    def go(self, seconds, **targets):
        start = dict(self.now)
        n = max(1, int(seconds * FPS))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            self.now = {k: (start[k] + (np.array(targets[k], float) - start[k]) * s) if k in targets else start[k] for k in start}
            self.rows.append(dict(self.now))

    def wait(self, seconds):
        self.go(seconds)


class Reject(Exception):
    """The random layout broke a rule of its group, so try the next one."""


def cutlery_scale(rng):
    return rng.uniform(0.92, 1.1)


def away(pose, distance):
    """Slide a hand back along its own arm."""
    d = rot(pose[2]) @ np.array([0, distance])
    return [pose[0] + d[0], pose[1] + d[1], pose[2]]


def grip(obj_pose, sprite, wobble):
    d = rot(obj_pose[2]) @ np.array([0, sprite.length * 0.30])
    return [obj_pose[0] + d[0], obj_pose[1] + d[1], obj_pose[2] + wobble]


def counter_row(sprites, order, rng, y_mid=205):
    """Lay objects out left to right with random spacing."""
    widths = [max(np.ptp(sprites[n].points[:, 0]), 1) for n in order]
    free = W - 60 - sum(widths)
    if free < 45 * (len(order) + 1):
        raise Reject("too wide")
    gaps = rng.dirichlet(np.ones(len(order) + 1) * 6) * free
    if gaps[1:-1].min() < 45:
        raise Reject("too tight")
    x, out = 30, {}
    for n, w, g in zip(order, widths, gaps):
        x += g
        half = np.ptp(sprites[n].points[:, 1]) / 2
        out[n] = [x + w / 2, max(half + 12, y_mid + rng.uniform(-35, 35)), rng.uniform(-6, 6) if half > 1.6 * w else rng.uniform(0, 360)]
        x += w
    return out


def poke_scene(rng, items, visits, reach):
    """A hand drags the fork below a row of objects and pushes it up at each visited one.

    reach > 0 overlaps the target by that many pixels, reach < 0 stops short of it."""
    s = {}
    plates = rng.permutation(len(items["plate"]))[:2]
    s["plate_a"] = Sprite(items["plate"][plates[0]], "plate", rng, rng.uniform(0.9, 1.05))
    s["plate_b"] = Sprite(items["plate"][plates[1]], "plate", rng, rng.uniform(0.9, 1.05))
    for n in ("bowl", "cup", "spoon"):
        s[n] = Sprite(items[n][rng.integers(len(items[n]))], n, rng, rng.uniform(0.92, 1.08))
    s["fork"] = Sprite(items["fork"][rng.integers(len(items["fork"]))], "fork", rng, cutlery_scale(rng))
    s["hand"] = Sprite(items["hand"][rng.integers(len(items["hand"]))], "person", rng, rng.uniform(0.9, 1.1))
    row = list(rng.permutation(["plate_a", "plate_b", "bowl", "cup", "spoon"]))
    pose = counter_row(s, row, rng)
    low = 560
    angle = rng.uniform(-8, 8)
    fork = [rng.uniform(150, W - 150), low, angle]
    wobble = rng.uniform(-12, 12)
    hand = grip(fork, s["fork"], wobble)
    tl = Timeline({**pose, "fork": fork, "hand": away(hand, 420)})
    tl.wait(rng.uniform(0.8, 1.2))
    tl.go(rng.uniform(0.6, 0.9), hand=hand)
    tl.wait(0.2)

    def move(seconds, f):
        tl.go(seconds, fork=f, hand=grip(f, s["fork"], wobble))

    for v in visits:
        x = pose[v][0] + rng.uniform(-0.18, 0.18) * np.ptp(s[v].points[:, 0])
        under = [x, low, angle + rng.uniform(-8, 8)]
        move(max(0.5, abs(x - tl.now["fork"][0]) / rng.uniform(450, 750)), under)
        tl.wait(rng.uniform(0.1, 0.3))
        target = s[v].place(pose[v])
        target = (target[0], target[1], target[2][..., 3] > 0.5)
        y = low
        while True:
            p = s["fork"].place([x, y, under[2]])
            g = gap((p[0], p[1], p[2][..., 3] > 0.5), target, 80)
            if g <= max(1.0, -reach):
                break
            y -= max(1.0, (g - max(0, -reach)) * 0.5)
            if y < 60:
                raise Reject("never reached")
        if reach > 0:
            y -= reach * rng.uniform(0.6, 1.4)
        move(rng.uniform(0.5, 0.8), [x, y, under[2]])
        tl.wait(rng.uniform(0.4, 1.0))
        move(rng.uniform(0.4, 0.7), under)
        tl.wait(rng.uniform(0.1, 0.4))
    tl.go(rng.uniform(0.6, 0.9), hand=away(tl.now["hand"], 420))
    tl.wait(1.0)
    return s, tl, []


def contact_chain(rng, items, index):
    return poke_scene(rng, items, ["plate_a", "bowl", "plate_b"], reach=28)


def wrong_order(rng, items, index):
    return poke_scene(rng, items, ["plate_b", "plate_a"], reach=28)


def near_miss(rng, items, index):
    visits = list(rng.permutation(["plate_a", "bowl", "plate_b", "cup"]))[:3]
    return poke_scene(rng, items, visits, reach=-rng.uniform(12, 35))


def moving(rng, items, index):
    kinds = list(rng.permutation(["fork", "knife", "spoon", "cup", "bowl", "plate"]))[:5]
    s = {k: Sprite(items[k][rng.integers(len(items[k]))], k, rng, rng.uniform(0.92, 1.05)) for k in kinds}
    s["hand"] = Sprite(items["hand"][rng.integers(len(items["hand"]))], "person", rng, rng.uniform(0.9, 1.1))
    pose = counter_row(s, kinds, rng, y_mid=230)
    tl = Timeline({**pose, "hand": [W / 2, H + 420, 0]})
    tl.wait(0.7)
    for k in rng.permutation(kinds)[:3]:
        here = tl.now[k]
        hand = [here[0], here[1] + np.ptp(s[k].points[:, 1]) * 0.42, rng.uniform(-10, 10)]
        tl.now["hand"] = np.array(away(hand, 560))
        tl.go(rng.uniform(0.5, 0.8), hand=hand)
        tl.wait(0.15)
        room = H - np.ptp(s[k].points[:, 1]) / 2 - 15
        for _ in range(2):
            d = np.array([rng.uniform(-60, 60), rng.uniform(40, 230)])
            to = [np.clip(here[0] + d[0], 60, W - 60), min(here[1] + d[1], room), here[2] + rng.uniform(-15, 15)]
            off = np.array(to[:2]) - here[:2]
            tl.go(rng.uniform(0.4, 0.8), **{k: to, "hand": [hand[0] + off[0], hand[1] + off[1], hand[2]]})
            tl.wait(rng.uniform(0, 0.3))
        tl.go(rng.uniform(0.5, 0.8), hand=away(tl.now["hand"], 560))
    tl.wait(0.4)
    return s, tl, []


def covers(hand, hand_pose, sprite, pose):
    """Fraction of the object's points hidden by the hand."""
    pts = sprite.points @ rot(pose[2]).T + np.array(pose[:2])
    q = (pts - np.array(hand_pose[:2])) @ rot(hand_pose[2]) + hand.origin
    q = q.round().astype(int)
    h, w = hand.core.shape
    ok = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    return float((ok & hand.core[q[:, 1].clip(0, h - 1), q[:, 0].clip(0, w - 1)]).mean())


def find_cover(rng, hand, forks, targets, poses, tilt):
    mid = np.mean([poses[t][:2] for t in targets], axis=0)
    base = poses[targets[0]][2] + tilt
    found = []
    for u in range(80, 620, 20):
        for v in range(-110, 111, 10):
            d = rot(base) @ np.array([v, -u])
            pose = [mid[0] + d[0], mid[1] + d[1], base]
            if min(covers(hand, pose, forks[t], poses[t]) for t in targets) < 0.998:
                continue
            if any(covers(hand, pose, forks[o], poses[o]) > 0.1 for o in forks if o not in targets):
                continue
            found.append((u, pose))
    if not found:
        raise Reject("no cover")
    found.sort(key=lambda f: f[0])
    return found[rng.integers(max(1, len(found) // 3))][1]


def identical_forks(rng, items, index):
    item = items["fork"][rng.integers(len(items["fork"]))]
    seed, scale = int(rng.integers(1 << 30)), cutlery_scale(rng)
    s = {n: Sprite(item, "fork", np.random.default_rng(seed), scale) for n in ("fork_1", "fork_2")}
    s["hand"] = Sprite(items["hand"][rng.integers(len(items["hand"]))], "person", rng, rng.uniform(1.0, 1.2))
    s["hand"].core = cv2.erode(s["hand"].solid.astype(np.uint8), np.ones((7, 7))) > 0
    moves = index % 2 == 1
    side = rng.uniform(68, 88)
    x, y, a = rng.uniform(420, W - 420), rng.uniform(300, 430), rng.uniform(-18, 18)
    forks = {n: s[n] for n in ("fork_1", "fork_2")}
    off = rot(a) @ np.array([side / 2, 0])
    pose = {"fork_1": [x - off[0], y - off[1], a], "fork_2": [x + off[0], y + off[1], a + rng.uniform(-3, 3)]}
    tl = Timeline({**pose, "hand": [W / 2, H + 700, 0]})
    tl.wait(rng.uniform(0.8, 1.2))
    if moves:
        plan = ["both_swap", *rng.choice(["both_swap", "both_move", "one_move", "both_swap_move"], 4)]
        rng.shuffle(plan)
    else:
        plan = list(rng.choice(["one_static", "both_static"], 5))
        if len(set(plan)) == 1:
            plan[0] = "both_static" if plan[0] == "one_static" else "one_static"
    events, home = [], None
    for kind in plan:
        poses = {n: tl.now[n].copy() for n in forks}
        if home is not None:
            mover, delta = home
            kind, targets, shift = "one_move", [mover], -delta
        else:
            targets = [str(rng.choice(["fork_1", "fork_2"]))] if kind.startswith("one") else ["fork_1", "fork_2"]
            shift = np.zeros(2)
            if kind.endswith("move"):
                shift = np.array([rng.uniform(90, 260) * rng.choice([-1, 1]), rng.uniform(-90, 90)])
        if len(targets) == 1 and home is None:
            other = "fork_2" if targets[0] == "fork_1" else "fork_1"
            if shift[0] and np.sign(shift[0]) != np.sign(poses[targets[0]][0] - poses[other][0]):
                shift[0] *= -1
        hand = find_cover(rng, s["hand"], forks, targets, poses, rng.uniform(-7, 7))
        tl.now["hand"] = np.array(away(hand, 1000))
        reach = rng.uniform(0.7, 1.0)
        tl.go(reach, hand=hand)
        tl.wait(rng.uniform(0.3, 0.6))
        end = {n: poses[n].copy() for n in targets}
        if "swap" in kind:
            end["fork_1"], end["fork_2"] = poses["fork_2"].copy(), poses["fork_1"].copy()
            tl.go(rng.uniform(0.5, 0.8), **end)
        if shift.any():
            end = {n: end[n] + np.array([*shift, 0]) for n in targets}
            for e in end.values():
                if not (130 < e[0] < W - 130 and 150 < e[1] < H - 150):
                    raise Reject("off counter")
            tl.go(rng.uniform(0.6, 1.0), hand=[hand[0] + shift[0], hand[1] + shift[1], hand[2]], **end)
        if kind.startswith("one_move"):
            home = None if home is not None else (targets[0], shift)
        tl.wait(rng.uniform(0.2, 0.5))
        tl.go(rng.uniform(0.7, 1.0), hand=away(tl.now["hand"], 1000))
        tl.wait(rng.uniform(0.6, 1.0))
        events.append({"kind": kind, "covered": targets, "ambiguous": len(targets) == 2})
    return s, tl, events


# checks and output -----------------------------------------------------------------------------

EXPECT = {
    "contact_chain": [("fork", "plate_a"), ("bowl", "fork"), ("fork", "plate_b")],
    "wrong_order": [("fork", "plate_b"), ("fork", "plate_a")],
}
OUTCOME = {
    "contact_chain": {"source": "plate_a", "contaminated": ["plate_a", "fork", "bowl", "plate_b"], "clear": ["spoon", "cup"]},
    "wrong_order": {"source": "plate_a", "contaminated": ["plate_a", "fork"], "clear": ["plate_b", "bowl", "spoon", "cup"]},
}


def scan(sprites, rows, group):
    """Measure contacts and hidden intervals from geometry alone."""
    names = [n for n in sprites if n != "hand"]
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    gaps = {p: np.empty(len(rows)) for p in pairs}
    hidden = {n: np.zeros(len(rows)) for n in names}
    for f, row in enumerate(rows):
        shapes = {}
        for n in sprites:
            p = sprites[n].place(row[n])
            if p is not None:
                shapes[n] = (p[0], p[1], p[2][..., 3] > 0.5)
        for a, b in pairs:
            still = f and all(np.array_equal(row[k], rows[f - 1][k]) for k in (a, b))
            gaps[a, b][f] = gaps[a, b][f - 1] if still else gap(shapes[a], shapes[b])
        if group == "identical_forks":
            for n in names:
                hidden[n][f] = covers(sprites["hand"], row["hand"], sprites[n], row[n])
    contacts = []
    for (a, b), g in gaps.items():
        on = np.flatnonzero(np.diff(np.concatenate([[0], g <= 1.0, [0]]).astype(int)))
        for s, e in zip(on[::2], on[1::2]):
            contacts.append({"a": a, "b": b, "start": s / FPS, "end": (e - 1) / FPS})
    contacts.sort(key=lambda c: c["start"])
    closest = {f"{a}|{b}": round(float(g.min()), 1) for (a, b), g in gaps.items() if g.min() < 60}
    return contacts, closest, hidden


def check(group, contacts, closest, hidden, events):
    if group in EXPECT:
        if [tuple(sorted((c["a"], c["b"]))) for c in contacts] != EXPECT[group]:
            raise Reject("contacts")
        used = {tuple(sorted(k.split("|"))) for k in closest}
        if any(v < 15 and tuple(sorted(k.split("|"))) not in EXPECT[group] for k, v in closest.items()) or not used:
            raise Reject("near extra")
    elif contacts:
        raise Reject("unwanted contact")
    if group == "moving" and closest and min(closest.values()) < 40:
        raise Reject("too close")
    if group == "near_miss" and min(closest.values(), default=0) < 10:
        raise Reject("too close")
    if group == "identical_forks":
        if min(closest.values(), default=60) < 8 and not any("swap" in e["kind"] for e in events):
            raise Reject("forks touch")


def intervals(events, hidden):
    """Attach the real covered interval to each scripted occlusion. One event = one visit of the hand."""
    touched = np.max(list(hidden.values()), axis=0) > 0.05
    edges = np.flatnonzero(np.diff(np.r_[0, touched.astype(int), 0]))
    visits = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if max(h[a:b].max() for h in hidden.values()) > 0.99]
    if len(visits) != len(events):
        raise Reject("visits do not match the script")
    for e, (a, b) in zip(events, visits):
        covered = np.min([hidden[t][a:b] for t in e["covered"]], axis=0) > 0.99
        if not covered.any() or any(h[a:b].max() > 0.99 for t, h in hidden.items() if t not in e["covered"]):
            raise Reject("not hidden as scripted")
        at = a + np.flatnonzero(covered)
        e.update(start=int(at[0]) / FPS, end=int(at[-1] + 1) / FPS)
    return events


def build(group, index, items):
    for attempt in range(400):
        rng = np.random.default_rng([zlib.crc32(group.encode()), index, attempt])
        try:
            sprites, tl, events = globals()[group](rng, items, index)
            contacts, closest, hidden = scan(sprites, tl.rows, group)
            if group == "identical_forks":
                events = intervals(events, hidden)
                quiet = np.zeros(len(tl.rows), bool)
                for e in events:
                    if len(e["covered"]) == 2:
                        quiet[int(e["start"] * FPS):int(e["end"] * FPS) + 1] = True
                contacts = [c for c in contacts if not quiet[int(c["start"] * FPS):int(c["end"] * FPS) + 1].all()]
            check(group, contacts, closest, hidden, events)
            return rng, sprites, tl.rows, events, contacts, closest
        except Reject:
            continue
    raise RuntimeError(f"no valid layout for {group} {index}")


def encode(mask):
    r = rle.encode(np.asfortranarray(mask.astype(np.uint8)))
    return r["counts"].decode()


def render(job):
    group, index, out = job
    cv2.setNumThreads(1)
    out = Path(out) / group
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{group}_{index:02d}"
    rng, sprites, rows, events, contacts, closest = build(group, index, pool("test"))
    background, look = counter(rng), Look(rng)
    video = cv2.VideoWriter(str(out / f"{stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    names, frames = list(sprites), []
    for f, row in enumerate(rows):
        prev = rows[max(f - 1, 0)]
        speeds = {n: (row[n] - prev[n])[:2] for n in names}
        speeds = {n: v if np.hypot(*v) < 200 else (0, 0) for n, v in speeds.items()}
        img, owner, full = draw(background, sprites, row, look, speeds)
        video.write(look.finish(img, f / FPS))
        objs = []
        for i, n in enumerate(names):
            if n not in full:
                continue
            vis = owner == i
            ys, xs = np.nonzero(vis)
            fy, fx, solid = full[n]
            oy, ox = np.nonzero(solid)
            objs.append({
                "id": n,
                "visible": round(len(xs) / max(1, len(ox)), 3),
                "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None,
                "full_box": [int(fx + ox.min()), int(fy + oy.min()), int(fx + ox.max()) + 1, int(fy + oy.max()) + 1],
                "mask": encode(vis) if len(xs) else None,
            })
        frames.append(objs)
    video.release()
    truth = {
        "clip": stem, "group": group, "split": {1: "second", 2: "final"}[index // 100] if index >= 100 else "test" if (index // 2 if group == "identical_forks" else index) % 2 else "tune", "fps": FPS, "size": [W, H],
        "objects": {n: s.cls for n, s in sprites.items()}, "contacts": contacts, "closest": closest,
        "occlusions": events, "outcome": OUTCOME.get(group), "frames": frames,
    }
    (out / f"{stem}.json").write_text(json.dumps(truth))
    return f"{stem}: {len(rows)} frames, {len(contacts)} contacts, {len(events)} occlusions"


def still(job):
    index, out = job
    cv2.setNumThreads(1)
    rng = np.random.default_rng([7, index])
    items = pool("train")
    zoom = rng.uniform(0.75, 1.5)
    sprites, poses = {}, {}
    kinds = rng.choice(["fork", "knife", "spoon", "bowl", "cup", "plate"], rng.integers(3, 9), p=[.24, .15, .16, .14, .13, .18])
    for i, k in enumerate(kinds):
        n = f"{k}{i}"
        sprites[n] = Sprite(items[k][rng.integers(len(items[k]))], k, rng, zoom * rng.uniform(0.85, 1.15))
        poses[n] = [rng.uniform(60, W - 60), rng.uniform(60, H - 60), rng.uniform(0, 360)]
    for i in range(rng.choice([0, 1, 2], p=[0.35, 0.5, 0.15])):
        sprites[f"hand{i}"] = Sprite(items["hand"][rng.integers(len(items["hand"]))], "person", rng, zoom * rng.uniform(0.85, 1.2))
        x, y = rng.uniform(150, W - 150), rng.uniform(100, H - 100)
        if rng.random() < 0.6:
            x, y = np.array(poses[str(rng.choice(list(poses)))][:2]) + rng.uniform(-70, 70, 2)
        side = rng.integers(4)
        poses[f"hand{i}"] = [x, y, [0, 90, 180, 270][side] + rng.uniform(-35, 35)]
    look = Look(rng)
    speeds = {n: rng.uniform(-22, 22, 2) if rng.random() < 0.15 else (0, 0) for n in sprites}
    img, owner, full = draw(counter(rng), sprites, poses, look, speeds)
    lines = []
    for i, n in enumerate(sprites):
        if n not in full:
            continue
        vis = (owner == i).astype(np.uint8)
        if vis.sum() < max(250, 0.2 * full[n][2].sum()):
            continue
        parts, _ = cv2.findContours(vis, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        big = cv2.approxPolyDP(max(parts, key=cv2.contourArea), 1.0, True).reshape(-1, 2)
        if len(big) >= 3:
            lines.append(f"{CLASSES.index(sprites[n].cls)} " + " ".join(f"{x / W:.5f} {y / H:.5f}" for x, y in big))
    out = Path(out)
    small = cv2.resize(look.finish(img, 0), (960, 540), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / "images/train" / f"s{index:05d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 95))])
    (out / "labels/train" / f"s{index:05d}.txt").write_text("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "data/scenes"))
    p.add_argument("--only", choices=GROUPS)
    p.add_argument("--count", type=int)
    p.add_argument("--stills", type=int)
    p.add_argument("--round", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    a = p.parse_args()
    for role in ("train",) if a.stills else ("test",):
        for group in pool(role).values():
            for item in group:
                load_photo(item)
    with ProcessPoolExecutor(a.workers) as ex:
        if a.stills:
            out = ROOT / "data/detect/stills"
            for d in ("images/train", "labels/train"):
                (out / d).mkdir(parents=True, exist_ok=True)
            list(ex.map(still, [(i, str(out)) for i in range(a.stills)], chunksize=8))
            print(a.stills, "training images")
            return
        groups = [a.only] if a.only else list(GROUPS)
        counts, first = (GROUPS if a.round == 1 else LATER), 100 * (a.round - 1)
        jobs = [(g, first + i, a.out) for g in groups for i in range(min(a.count or counts[g], counts[g]))]
        for line in ex.map(render, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
