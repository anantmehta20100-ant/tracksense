import numpy as np

from tracksense.detect import Detection


def rect(x, y, w, h):
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float32)


def det(cls, x, y, w, h, confidence=0.9, look=None):
    return Detection(cls, confidence, np.array([x, y, x + w, y + h], np.float32), rect(x, y, w, h), look)


def fork(x, y=300, **k):
    return det("fork", x, y, 30, 200, **k)


def plate(x, y=100, **k):
    return det("plate", x, y, 220, 220, **k)


def hand(x, y=280, w=140, h=440):
    return det("person", x, y, w, h)
