"""Webcam and video file inputs with one shared interface: read() -> (time in seconds, frame) or None."""
import sys
import threading
import time

import cv2

SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


class InputMissing(Exception):
    pass


class VideoFile:
    live = False

    def __init__(self, path):
        self.capture = cv2.VideoCapture(str(path))
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 30.0
        frames = self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
        self.duration = frames / self.fps if frames > 0 else None
        self.index = 0
        if not self.capture.isOpened():
            raise InputMissing(f"Cannot open {path}")

    def read(self):
        ok, frame = self.capture.read()
        if not ok:
            return None
        self.index += 1
        return (self.index - 1) / self.fps, frame

    def close(self):
        self.capture.release()


class Camera:
    """Keeps only the newest frame, so slow inference never builds up a delay."""
    live = True
    duration = None

    def __init__(self, index):
        self.capture = cv2.VideoCapture(int(index), BACKEND)
        self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        ok, frame = self.capture.read() if self.capture.isOpened() else (False, None)
        if not ok:
            self.capture.release()
            raise InputMissing(f"Camera {index} is not available")
        self.start = time.monotonic()
        self.latest, self.failed, self.stop = (0.0, frame), False, False
        self.ready = threading.Condition()
        self.thread = threading.Thread(target=self._grab, daemon=True)
        self.thread.start()

    def _grab(self):
        misses = 0
        while not self.stop:
            ok, frame = self.capture.read()
            misses = 0 if ok else misses + 1
            with self.ready:
                if ok:
                    self.latest = (time.monotonic() - self.start, frame)
                self.failed = misses > 30
                self.ready.notify_all()
            if self.failed:
                break
            if not ok:
                time.sleep(0.05)
        self.capture.release()

    def read(self):
        with self.ready:
            self.ready.wait_for(lambda: self.latest or self.failed or self.stop, timeout=5)
            frame, self.latest = self.latest, None
        if frame is None:
            raise InputMissing("The camera stopped sending frames")
        return frame

    def close(self):
        self.stop = True
        self.thread.join(timeout=3)


def find_cameras(limit=5, in_use=None):
    level = cv2.setLogLevel(0) if hasattr(cv2, "setLogLevel") else None
    found = []
    for i in range(limit):
        if str(i) == str(in_use):
            found.append(i)
            continue
        cap = cv2.VideoCapture(i, BACKEND)
        if cap.isOpened() and cap.read()[0]:
            found.append(i)
        cap.release()
    if level is not None:
        cv2.setLogLevel(3)
    return [{"id": str(i), "name": f"Camera {i}"} for i in found]
