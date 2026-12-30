import cv2
import numpy as np

ACCENT, INK, PAPER = (42, 80, 200), (13, 13, 13), (235, 242, 245)


def dashed(img, points, color, width):
    points = np.vstack([points, points[:1]]).astype(float)
    for a, b in zip(points, points[1:]):
        n = max(1, int(np.hypot(*(b - a)) // 9))
        for i in range(0, n, 2):
            p, q = a + (b - a) * i / n, a + (b - a) * min(1, (i + 1) / n)
            cv2.line(img, p.astype(int).tolist(), q.astype(int).tolist(), color, width, cv2.LINE_AA)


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
        size, step = 0.48 * unit, int(18 * unit)
        width = max(cv2.getTextSize(t, 0, size, 1)[0][0] for t in lines) + int(10 * unit)
        x = int(np.clip(box[0][0], 0, w - width))
        y = int(box[0][1] - step * len(lines) - 6 * unit)
        if y < 0:
            y = int(min(box[2][1] + 6 * unit, h - step * len(lines) - 6 * unit))
        cv2.rectangle(img, (x, y), (x + width, y + step * len(lines) + int(4 * unit)), ACCENT if hot else PAPER, -1)
        cv2.rectangle(img, (x, y), (x + width, y + step * len(lines) + int(4 * unit)), color, 1)
        for i, t in enumerate(lines):
            cv2.putText(img, t, (x + int(5 * unit), y + step * (i + 1) - int(3 * unit)), 0, size, PAPER if hot else INK, 1, cv2.LINE_AA)
    return img
