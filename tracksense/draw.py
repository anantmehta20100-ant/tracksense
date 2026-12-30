import io
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = Path(__file__).resolve().parents[1] / "assets/JetBrainsMono-Medium.ttf"

FADE = 30       # seconds after which a hidden item is only in the list and no longer in the picture

ACCENT, INK, PAPER = (42, 80, 200), (13, 13, 13), (235, 242, 245)


def dashed(img, points, color, width):
    points = np.vstack([points, points[:1]]).astype(float)
    for a, b in zip(points, points[1:]):
        n = max(1, int(np.hypot(*(b - a)) // 9))
        for i in range(0, n, 2):
            p, q = a + (b - a) * i / n, a + (b - a) * min(1, (i + 1) / n)
            cv2.line(img, p.astype(int).tolist(), q.astype(int).tolist(), color, width, cv2.LINE_AA)


@lru_cache(512)
def letters(text, size):
    """How strongly each pixel of a line of text is inked, from 0 to 1."""
    font = ImageFont.truetype(io.BytesIO(FONT.read_bytes()), size)
    img = Image.new("L", (int(font.getlength(text)) + 1, int(size * 1.4)))
    ImageDraw.Draw(img).text((0, 0), text, 255, font)
    return np.asarray(img, np.float32)[..., None] / 255


def write(img, text, x, y, size, color):
    ink = letters(text, size)
    part = img[max(y, 0):y + ink.shape[0], max(x, 0):x + ink.shape[1]]
    ink = ink[:part.shape[0], :part.shape[1]]
    part[:] = part * (1 - ink) + np.array(color) * ink


def annotate(frame, objects):
    """Draw outlines and text states on a copy of the frame. Never changes tracking data."""
    img = frame.copy()
    h, w = img.shape[:2]
    unit = w / 1280
    for o in objects:
        pts = np.array(o["polygon"]) * (w, h)
        box = np.array([[*pts.min(0)], [pts[:, 0].max(), pts[:, 1].min()], [*pts.max(0)], [pts[:, 0].min(), pts[:, 1].max()]])
        hot = o["state"] in ("source", "contaminated")
        color = ACCENT if hot or o["state"] == "possible" else INK
        if o["away"] > FADE:
            continue
        if not o["visible"]:
            dashed(img, box, color, max(1, int(2 * unit)))
        else:
            outline = [np.round(pts).astype(np.int32)]
            cv2.polylines(img, outline, True, PAPER, max(2, int(6 * unit)), cv2.LINE_AA)
            if o["state"] == "possible" or o["uncertain"]:
                dashed(img, pts, color, max(2, int(3 * unit)))
            else:
                cv2.polylines(img, outline, True, color, max(2, int((4 if hot else 2) * unit)), cv2.LINE_AA)
        lines = [o["label"], o["state_label"] if o["visible"] else "Hidden. " + o["state_label"]]
        if o["uncertain"]:
            lines.append("Identity uncertain")
        size, step = max(8, round(13 * unit)), int(18 * unit)
        width = max(letters(t, size).shape[1] for t in lines) + int(10 * unit)
        x = int(np.clip(box[0][0], 0, w - width))
        y = int(box[0][1] - step * len(lines) - 6 * unit)
        if y < 0:
            y = int(min(box[2][1] + 6 * unit, h - step * len(lines) - 6 * unit))
        cv2.rectangle(img, (x, y), (x + width, y + step * len(lines) + int(4 * unit)), ACCENT if hot else PAPER, -1)
        cv2.rectangle(img, (x, y), (x + width, y + step * len(lines) + int(4 * unit)), color, 1)
        for i, t in enumerate(lines):
            write(img, t, x + int(5 * unit), y + step * i + int(2 * unit), size, PAPER if hot else INK)
    return img
