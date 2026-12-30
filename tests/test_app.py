import io
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from helpers import det, fork, plate

from tracksense.draw import annotate
from tracksense.engine import Engine
from tracksense.server import create_app
from tracksense.video import Camera, InputMissing, VideoFile

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = [400] * 20 + list(range(400, 270, -10)) + [270] * 25 + list(range(270, 700, 10)) + [700] * 40


DISHES = [{"id": n, "box": d.box.tolist()} for n, d in (("plate_a", plate(60)), ("plate_b", plate(690)), ("cup", det("cup", 1100, 500, 90, 90)))]


def fake_detector():
    """Reads the frame number from the image and returns scripted boxes: a fork visits plate 1, then plate 2."""
    def detect(frame):
        x = SCRIPT[min(int(frame[0, 0, 0]), len(SCRIPT) - 1)]
        return [plate(60), plate(690), fork(x, 200), det("cup", 1100, 500, 90, 90)]
    detect.label = "Fake GPU"
    return detect


@pytest.fixture(scope="session")
def demo(tmp_path_factory):
    path = tmp_path_factory.mktemp("demo") / "demo.avi"
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 30, (1280, 720))
    for i in range(len(SCRIPT)):
        video.write(np.full((720, 1280, 3), i, np.uint8))
    video.release()
    return path


@pytest.fixture
def clip_dir(demo, tmp_path):
    folder = tmp_path / "videos"
    folder.mkdir()
    (folder / demo.name).write_bytes(demo.read_bytes())
    return folder


@pytest.fixture
def client(clip_dir, tmp_path):
    engine = Engine(fake_detector, realtime=False)
    app = create_app(engine, [clip_dir, tmp_path / "uploads"], cameras=lambda in_use=None: [{"id": "0", "name": "Camera 0"}])
    c = app.test_client()
    c.engine = engine
    yield c
    engine.close()


def until(client, *status, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        s = client.get("/api/state").get_json()
        if s["status"] in status:
            return s
        time.sleep(0.02)
    raise AssertionError(f"wanted {status}, got {s['status']}: {s['message']}")


def open_demo(client):
    assert client.post("/api/input", json={"type": "file", "id": "demo.avi"}).status_code == 200
    return until(client, "paused")


def by_state(s):
    return {o["id"]: o["state"] for o in s["objects"]}


def test_starts_idle_and_lists_inputs(client):
    s = until(client, "idle")
    assert s["device"] == "Fake GPU" and s["objects"] == []
    assert client.get("/api/inputs").get_json() == {"cameras": [{"id": "0", "name": "Camera 0"}], "files": [{"id": "demo.avi", "name": "demo.avi"}]}


def test_chain_through_the_api(client):
    s = open_demo(client)
    assert set(by_state(s)) == {"plate-1", "plate-2", "fork-1", "cup-1"}
    first = min((o for o in s["objects"] if o["cls"] == "plate"), key=lambda o: o["polygon"][0][0])["id"]
    other = "plate-2" if first == "plate-1" else "plate-1"
    assert client.post("/api/source", json={"id": first}).status_code == 200
    assert client.post("/api/play", json={"playing": True}).status_code == 200
    s = until(client, "ended")
    assert by_state(s) == {first: "source", "fork-1": "contaminated", other: "contaminated", "cup-1": "none"}
    assert [c["id"] for c in next(o for o in s["objects"] if o["id"] == other)["chain"]] == [first, "fork-1", other]
    assert next(o for o in s["objects"] if o["id"] == "cup-1")["state_label"] == "No contact seen"
    client.post("/api/reset")
    assert set(by_state(client.get("/api/state").get_json()).values()) == {"none"}


def test_check_chain_script_drives_the_app(client, monkeypatch, tmp_path, capsys):
    """The script the owner runs on the laptop, against the real API with a scripted detector."""
    import requests
    from scripts import check_chain

    class Reply:
        def __init__(self, r):
            self.r, self.json = r, r.get_json

        def raise_for_status(self):
            assert self.r.status_code == 200, self.r.get_json()

    path = lambda url: url.replace("http://127.0.0.1:5000", "")
    monkeypatch.setattr(requests, "get", lambda url, timeout: Reply(client.get(path(url))))
    monkeypatch.setattr(requests, "post", lambda url, json, timeout: Reply(client.post(path(url), json=json | {"id": "demo.avi"} if "type" in json else json)))
    first, last = SCRIPT[0], SCRIPT[-1]
    rows = [[*DISHES, {"id": "fork", "box": fork(x, 200).box.tolist()}] for x in (first, last)]
    folder = tmp_path / "data/scenes/contact_chain"
    folder.mkdir(parents=True)
    (folder / "demo.json").write_text(json.dumps({
        "size": [1280, 720], "frames": rows, "objects": {"plate_a": "plate", "plate_b": "plate", "fork": "fork", "cup": "cup"},
        "outcome": {"source": "plate_a", "contaminated": ["plate_a", "fork", "plate_b"], "clear": ["cup"]}}))
    monkeypatch.setattr(check_chain, "ROOT", tmp_path)
    monkeypatch.setattr(check_chain, "CLIP", "demo")
    monkeypatch.setattr("sys.argv", ["check_chain.py"])
    with pytest.raises(SystemExit) as end:
        check_chain.main()
    assert end.value.code == 0, capsys.readouterr().out
    assert json.loads((tmp_path / "results/chain_check.json").read_text())["correct"]


def test_source_marked_after_the_contact_does_not_spread_back(client):
    open_demo(client)
    client.post("/api/play", json={"playing": True})
    until(client, "ended")
    left = min((o for o in client.get("/api/state").get_json()["objects"] if o["cls"] == "plate"), key=lambda o: o["polygon"][0][0])["id"]
    client.post("/api/source", json={"id": left})
    assert by_state(client.get("/api/state").get_json())["fork-1"] == "none"


def test_restart_clears_everything(client):
    open_demo(client)
    client.post("/api/source", json={"id": "fork-1"})
    client.post("/api/restart")
    assert set(by_state(until(client, "paused")).values()) == {"none"}


def test_stream_and_frame_are_jpeg(client):
    open_demo(client)
    assert client.get("/api/frame").data[:2] == b"\xff\xd8"
    part = next(iter(client.get("/api/stream").response))
    assert part.startswith(b"--frame") and b"\xff\xd8" in part


@pytest.mark.parametrize("url,payload,code", [
    ("/api/source", {"id": "nothing-9"}, 404), ("/api/source", {}, 400), ("/api/input", {"type": "file", "id": "../secret.mp4"}, 404),
    ("/api/input", {"type": "camera", "id": "rtsp://x"}, 400), ("/api/hands", {"enabled": "yes"}, 400), ("/api/nothing", {}, 405)])
def test_bad_requests(client, url, payload, code):
    open_demo(client)
    assert client.post(url, json=payload).status_code == code


def test_hands_toggle_is_kept_across_inputs(client):
    until(client, "idle")
    client.post("/api/hands", json={"enabled": True})
    assert open_demo(client)["hands"] is True


def test_upload(client):
    r = client.post("/api/upload", data={"file": (io.BytesIO(b"x"), "my clip.mp4")})
    assert r.status_code == 200 and r.get_json()["id"] in [f["id"] for f in client.get("/api/inputs").get_json()["files"]]
    assert client.post("/api/upload", data={"file": (io.BytesIO(b"x"), "run.exe")}).status_code == 400


def test_unreadable_video_reports_an_error(client, clip_dir):
    (clip_dir / "broken.mp4").write_bytes(b"not a video")
    client.post("/api/input", json={"type": "file", "id": "broken.mp4"})
    assert until(client, "error")["message"]
    open_demo(client)


def test_detector_that_cannot_load_is_reported():
    def load():
        raise FileNotFoundError("weights are missing")
    engine = Engine(load)
    engine.thread.join(5)
    assert engine.state()["status"] == "error" and "weights are missing" in engine.state()["message"]
    with pytest.raises(ValueError, match="weights are missing"):
        engine.open("file", "a", "a", "a")
    assert engine.state()["status"] == "error"


def test_other_websites_are_refused(client):
    assert client.post("/api/reset", headers={"Origin": "https://example.com"}).status_code == 403
    assert client.get("/api/state", headers={"Host": "evil.example"}).status_code == 403


class FlakyCamera:
    """Works, fails, then comes back."""
    live, duration, opened = True, None, 0

    def __init__(self, index):
        FlakyCamera.opened += 1
        if FlakyCamera.opened == 2:
            raise InputMissing("Camera 0 is not available")
        self.n = 0

    def read(self):
        self.n += 1
        time.sleep(0.002)
        if FlakyCamera.opened == 1 and self.n > 40:
            raise InputMissing("The camera stopped sending frames")
        return self.n / 30, np.zeros((720, 1280, 3), np.uint8)

    def close(self):
        pass


def test_camera_loss_is_reported_and_state_survives(client, monkeypatch):
    monkeypatch.setattr("tracksense.engine.Camera", FlakyCamera)
    monkeypatch.setattr("tracksense.engine.RETRY", 0.3)
    FlakyCamera.opened = 0
    client.post("/api/input", json={"type": "camera", "id": "0"})
    until(client, "running")
    time.sleep(0.05)
    client.post("/api/source", json={"id": "fork-1"})
    lost = until(client, "camera_missing")
    assert by_state(lost)["fork-1"] == "source"
    back = until(client, "running")
    assert by_state(back)["fork-1"] == "source"
    assert back["time"] >= lost["time"]
    plates = [o for o in back["objects"] if o["cls"] == "plate"]
    assert all(p["uncertain"] for p in plates)


class ScriptedCamera:
    """Each opening plays one list of (time, frame size). None means the camera is lost."""
    live, duration, scripts, opened = True, None, [], 0

    def __init__(self, index):
        self.steps = iter(self.scripts[min(ScriptedCamera.opened, len(self.scripts) - 1)])
        ScriptedCamera.opened += 1

    def read(self):
        time.sleep(0.002)
        step = next(self.steps, None)
        if step is None:
            raise InputMissing("The camera stopped sending frames")
        t, (w, h) = step
        return t, np.zeros((h, w, 3), np.uint8)

    def close(self):
        pass


def play_camera(client, monkeypatch, *scripts):
    monkeypatch.setattr("tracksense.engine.Camera", ScriptedCamera)
    monkeypatch.setattr("tracksense.engine.RETRY", 0.2)
    ScriptedCamera.scripts, ScriptedCamera.opened = scripts, 0
    client.post("/api/input", json={"type": "camera", "id": "0"})
    until(client, "running")


def test_states_survive_a_camera_that_returns_with_another_resolution(client, monkeypatch):
    play_camera(client, monkeypatch, [(i / 30, (1280, 720)) for i in range(60)], [(i / 30, (640, 480)) for i in range(4000)])
    time.sleep(0.06)
    client.post("/api/source", json={"id": "fork-1"})
    until(client, "camera_missing")
    back = until(client, "running")
    assert by_state(back)["fork-1"] == "source" and back["size"] == [1280, 720]
    assert "reconnected" in back["message"]


def test_a_long_gap_between_live_frames_makes_look_alikes_uncertain(client, monkeypatch):
    play_camera(client, monkeypatch, [(i / 30 + (3 if i > 60 else 0), (1280, 720)) for i in range(4000)])
    end = time.time() + 10
    while time.time() < end and client.get("/api/state").get_json()["time"] < 4:
        time.sleep(0.02)
    s = client.get("/api/state").get_json()
    assert all(o["uncertain"] for o in s["objects"] if o["cls"] == "plate")
    assert not any(o["uncertain"] for o in s["objects"] if o["cls"] == "fork")


def test_the_message_about_a_reconnect_goes_away(client, monkeypatch):
    play_camera(client, monkeypatch, [(i / 30, (1280, 720)) for i in range(60)], [(i / 30, (1280, 720)) for i in range(4000)])
    until(client, "camera_missing")
    assert "reconnected" in until(client, "running")["message"]
    client.post("/api/source", json={"id": "fork-1"})
    assert client.get("/api/state").get_json()["message"] is None


class RepeatingCapture:
    """A driver that delivers noise for a while and then the same picture again and again."""
    def __init__(self, *_):
        self.n, self.random = 0, np.random.default_rng(0)

    def isOpened(self):
        return True

    def set(self, *_):
        pass

    def read(self):
        time.sleep(0.005)
        self.n += 1
        if self.n < 60:
            self.last = self.random.integers(0, 255, (72, 128, 3), np.uint8)
        return True, self.last.copy()

    def release(self):
        pass


def test_a_camera_that_repeats_its_last_picture_counts_as_missing(monkeypatch):
    monkeypatch.setattr("tracksense.video.cv2.VideoCapture", RepeatingCapture)
    monkeypatch.setattr("tracksense.video.FROZEN", 0.2)
    camera, end = Camera(0), time.time() + 5
    with pytest.raises(InputMissing):
        while time.time() < end:
            camera.read()
    camera.close()


def test_items_hidden_for_long_are_not_drawn():
    frame = np.full((720, 1280, 3), 90, np.uint8)
    item = {"polygon": [[0.1, 0.4], [0.2, 0.4], [0.2, 0.6]], "state": "none", "visible": False, "uncertain": False, "label": "Fork 1", "state_label": "No contact seen"}
    assert (annotate(frame, [{**item, "away": 5}]) != frame).any() and (annotate(frame, [{**item, "away": 40}]) == frame).all()


class FakeCapture:
    def __init__(self, frames, fps, count, stamps):
        self.frames, self.fps, self.count, self.stamps, self.n = frames, fps, count, stamps, 0

    def isOpened(self):
        return True

    def get(self, prop):
        return {cv2.CAP_PROP_FPS: self.fps, cv2.CAP_PROP_FRAME_COUNT: self.count, cv2.CAP_PROP_POS_MSEC: self.stamps(self.n - 1)}[prop]

    def read(self):
        self.n += 1
        return (True, np.zeros((72, 128, 3), np.uint8)) if self.n <= self.frames else (False, None)

    def release(self):
        pass


def times(monkeypatch, **k):
    monkeypatch.setattr("tracksense.video.cv2.VideoCapture", lambda path: FakeCapture(**k))
    video, out = VideoFile("x.webm"), []
    while item := video.read():
        out.append(item[0])
    return out


def test_time_comes_from_the_file_when_the_frame_rate_is_wrong(monkeypatch):
    out = times(monkeypatch, frames=60, fps=1000, count=-1, stamps=lambda i: i * 1000 / 30)
    assert abs(out[-1] - 59 / 30) < 0.01


def test_time_falls_back_to_the_frame_rate_without_stamps(monkeypatch):
    out = times(monkeypatch, frames=60, fps=25, count=60, stamps=lambda i: 0)
    assert abs(out[-1] - 59 / 25) < 0.01


def test_a_video_that_breaks_off_is_an_error_not_an_ending(monkeypatch):
    with pytest.raises(ValueError, match="could not be read past"):
        times(monkeypatch, frames=60, fps=30, count=300, stamps=lambda i: i * 1000 / 30)


def test_items_already_touching_count_while_the_first_frame_is_paused(client, monkeypatch):
    monkeypatch.setitem(globals(), "SCRIPT", [270] * len(SCRIPT))
    s = open_demo(client)
    left = min((o for o in s["objects"] if o["cls"] == "plate"), key=lambda o: o["polygon"][0][0])["id"]
    client.post("/api/source", json={"id": left})
    assert by_state(client.get("/api/state").get_json())["fork-1"] == "contaminated"


def test_nothing_is_ever_called_safe():
    banned = re.compile(r"[\"'>][^\"'<>{}]*\b(is safe|safe to eat|clean|not contaminated)\b", re.I)
    files = [*ROOT.glob("tracksense/*.py"), *ROOT.glob("frontend/src/**/*.jsx")]
    hits = [(f.name, m.group(0)) for f in files for m in banned.finditer(f.read_text(encoding="utf-8")) if "cannot confirm" not in m.group(0)]
    assert hits == []


def test_nothing_uses_the_archive():
    for f in [*ROOT.glob("*.py"), *ROOT.glob("*.ps1"), *ROOT.glob("tracksense/**/*.py"), *ROOT.glob("scripts/**/*.py"), *ROOT.glob("frontend/src/**/*")]:
        if f.is_file():
            assert "archive" not in f.read_text(encoding="utf-8"), f
