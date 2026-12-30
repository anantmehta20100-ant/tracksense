import io
import re
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from helpers import det, fork, plate

from tracksense.engine import Engine
from tracksense.server import create_app
from tracksense.video import InputMissing

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = [400] * 20 + list(range(400, 270, -10)) + [270] * 25 + list(range(270, 700, 10)) + [700] * 40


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


def test_nothing_is_ever_called_safe():
    banned = re.compile(r"[\"'>][^\"'<>{}]*\b(is safe|safe to eat|clean|not contaminated)\b", re.I)
    files = [*ROOT.glob("tracksense/*.py"), *ROOT.glob("frontend/src/**/*.jsx")]
    hits = [(f.name, m.group(0)) for f in files for m in banned.finditer(f.read_text(encoding="utf-8")) if "cannot confirm" not in m.group(0)]
    assert hits == []


def test_nothing_uses_the_archive():
    for f in [*ROOT.glob("*.py"), *ROOT.glob("*.ps1"), *ROOT.glob("tracksense/**/*.py"), *ROOT.glob("scripts/**/*.py"), *ROOT.glob("frontend/src/**/*")]:
        if f.is_file():
            assert "archive" not in f.read_text(encoding="utf-8"), f
