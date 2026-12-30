"""Owns the detector, the input and the pipeline on one worker thread."""
import threading
import time
import traceback
from collections import deque

import cv2

from .draw import annotate
from .pipeline import Pipeline
from .video import Camera, InputMissing, VideoFile

WARM_UP = 14
RETRY = 2.0
NOTICE = 20.0    # seconds for which the message about a reconnect stays
GAP = 1.0        # seconds without live frames after which objects may have been moved unseen


def fit(frame, size):
    """A camera can come back with another resolution. Scale it into the old frame, with bars if the shape differs."""
    h, w = frame.shape[:2]
    if (w, h) == size:
        return frame
    scale = min(size[0] / w, size[1] / h)
    small = cv2.resize(frame, (round(w * scale), round(h * scale)))
    x, y = (size[0] - small.shape[1]) // 2, (size[1] - small.shape[0]) // 2
    return cv2.copyMakeBorder(small, y, size[1] - small.shape[0] - y, x, size[0] - small.shape[1] - x, cv2.BORDER_CONSTANT)


class Engine:
    def __init__(self, load_detector, realtime=True):
        self.load_detector, self.realtime = load_detector, realtime
        self.lock = threading.RLock()
        self.changed = threading.Condition(self.lock)
        self.request = None
        self.source = None
        self.input = None
        self.pipeline = None
        self.hands = False
        self.playing = False
        self.status, self.message, self.device = "loading", "Loading the detector", ""
        self.notice = -NOTICE
        self.frame, self.jpeg, self.version = None, None, 0
        self.stamps = deque(maxlen=30)
        self.stamp = 0.0
        self.closed, self.broken, self.offset = False, False, 0.0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    # commands, called from request threads --------------------------------------------------

    def open(self, kind, id, name, target):
        with self.changed:
            if self.broken:
                raise ValueError(self.message)
            self.request = {"type": kind, "id": id, "name": name, "target": target}
            self.status, self.message = "loading", f"Opening {name}"
            self.changed.notify_all()

    def restart(self):
        with self.lock:
            if not self.source:
                raise ValueError("No input is open")
            self.open(self.source["type"], self.source["id"], self.source["name"], self.source["target"])

    def play(self, playing):
        with self.changed:
            if self.status in ("paused", "running") and self.source["type"] == "file":
                self.playing = playing
                self.status = "running" if playing else "paused"
                self.changed.notify_all()
            else:
                raise ValueError("Nothing to play")

    def mark_source(self, obj):
        with self.lock:
            if not self.pipeline:
                raise ValueError("No input is open")
            self.pipeline.mark_source(obj)
            self.notice = -NOTICE
            self._draw()

    def reset(self):
        with self.lock:
            if self.pipeline:
                self.pipeline.reset()
                self.notice = -NOTICE
                self._draw()

    def set_hands(self, enabled):
        with self.lock:
            self.hands = enabled
            if self.pipeline:
                self.pipeline.graph.set_hands(enabled)
                self._draw()

    def close(self):
        with self.changed:
            self.closed = True
            self.changed.notify_all()
        self.thread.join(timeout=10)

    # reads ----------------------------------------------------------------------------------

    def state(self):
        with self.lock:
            p = self.pipeline
            span = self.stamps[-1] - self.stamps[0] if len(self.stamps) > 1 else 0
            return {
                "status": self.status, "message": self.message or self._note(), "device": self.device,
                "source": {k: self.source[k] for k in ("type", "id", "name")} if self.source else None,
                "fps": round((len(self.stamps) - 1) / span, 1) if span and self.status == "running" else 0,
                "time": round(p.time, 2) if p else 0, "duration": self.input.duration if self.input else None,
                "size": list(p.size) if p else [1280, 720], "hands": self.hands,
                "objects": p.objects() if p else [], "events": p.log() if p else [],
            }

    def _note(self):
        if self.status == "running" and self.pipeline.blind:
            return "Nothing can be recognised any more. Check the light and that nothing covers the lens."
        if self.status == "running" and time.monotonic() - self.notice < NOTICE:
            return "The camera reconnected. Check that the picture still shows the counter."

    def wait_jpeg(self, version, timeout=5):
        with self.changed:
            self.changed.wait_for(lambda: self.version != version or self.closed, timeout)
            return self.version, self.jpeg

    # worker ---------------------------------------------------------------------------------

    def _draw(self):
        if self.frame is None:
            return
        img = annotate(self.frame, self.pipeline.objects())
        self.jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
        self.version += 1
        self.changed.notify_all()

    def _run(self):
        try:
            self.detect = self.load_detector()
        except Exception as e:
            traceback.print_exc()
            with self.lock:
                self.broken = True
                self.status, self.message = "error", f"Could not load the detector: {e}"
            return
        with self.lock:
            self.device = getattr(self.detect, "label", "CPU")
            if not self.request:
                self.status, self.message = "idle", None
        while not self.closed:
            try:
                self._turn()
            except InputMissing as e:
                self._missing(str(e))
            except Exception as e:
                traceback.print_exc()
                self._drop_input()
                with self.changed:
                    self.status, self.message, self.playing = "error", str(e), False
        self._drop_input()

    def _turn(self):
        with self.changed:
            self.changed.wait_for(lambda: self.closed or self.request or (self.input and self.playing))
            if self.closed:
                return
            request, self.request = self.request, None
        if request:
            self._open(request)
            return
        began, before = time.monotonic(), self.pipeline.time
        item = self.input.read()
        if item is None:
            with self.lock:
                self.playing, self.status = False, "ended"
            return
        self._process(*item)
        if not self.input.live and self.realtime:
            time.sleep(max(0, min(1, self.pipeline.time - before) - (time.monotonic() - began)))

    def _open(self, request):
        self._drop_input()
        resume = request.get("resume") and self.pipeline is not None
        with self.lock:
            self.source, self.offset = request, 0.0
            self.stamps.clear()
            if not resume:
                self.pipeline, self.frame, self.jpeg = None, None, None
        source = Camera(request["target"]) if request["type"] == "camera" else VideoFile(request["target"])
        first = source.read()
        if first is None:
            source.close()
            raise ValueError(f"{request['name']} has no readable frames")
        h, w = first[1].shape[:2]
        with self.lock:
            self.input = source
            if resume:
                self.offset = self.pipeline.time + max(RETRY, time.monotonic() - self.stamp)
                self.pipeline.view_interrupted(self.offset)
                self.pipeline.time = self.offset
            else:
                self.pipeline = Pipeline((w, h), self.hands)
        # Show the first frame several times so objects are announced before the user presses play.
        self._process(*first, repeat=1 if source.live else WARM_UP)
        with self.lock:
            self.message, self.notice = None, time.monotonic() if resume else -NOTICE
            self.playing = source.live
            self.status = "running" if source.live else "paused"

    def _process(self, t, frame, repeat=1):
        frame = fit(frame, self.pipeline.size)
        dets = self.detect(frame)
        with self.lock:
            t += self.offset
            if self.input.live and t - self.pipeline.time > GAP and self.version:
                self.pipeline.view_interrupted(t)
            for i in range(repeat):
                self.pipeline.step(t - (repeat - 1 - i) * 0.04, dets)
            self.frame = frame
            self.stamp = time.monotonic()
            self.stamps.append(self.stamp)
            self._draw()

    def _drop_input(self):
        with self.lock:
            source, self.input = self.input, None
        if source:
            source.close()

    def _missing(self, message):
        """Keep the last known states on screen and retry the camera until it returns or the input changes."""
        self._drop_input()
        with self.changed:
            if self.closed:
                return
            camera = self.source and self.source["type"] == "camera"
            self.status, self.message, self.playing = "camera_missing" if camera else "error", message, False
            self.changed.wait_for(lambda: self.closed or self.request, RETRY if camera else 0)
            if camera and not self.request and not self.closed:
                self.request = {**self.source, "resume": True}
