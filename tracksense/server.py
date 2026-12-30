"""Flask API, annotated video stream and the built frontend. Listens on this computer only."""
import argparse
import logging
import mimetypes
import re
import socket
import sys
import threading
import uuid
from pathlib import Path
from urllib.parse import urlparse

from flask import Flask, Response, jsonify, request, send_from_directory
from werkzeug.serving import make_server

from .engine import Engine
from .video import SUFFIXES, find_cameras

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIRS = [ROOT / "videos", ROOT / "data/uploads", ROOT / "data/scenes"]
mimetypes.add_type("text/javascript", ".js")     # the Windows registry sometimes says text/plain, and browsers then refuse it
mimetypes.add_type("text/css", ".css")
LOCAL = {"localhost", "127.0.0.1", "::1"}


def video_files(folders):
    found = {}
    for folder in folders:
        for path in sorted(folder.rglob("*")) if folder.exists() else []:
            if path.suffix.lower() in SUFFIXES:
                found.setdefault(path.name, path)
    return found


def create_app(engine, video_dirs=VIDEO_DIRS, cameras=find_cameras, known_cameras=None, dist=ROOT / "frontend/dist"):
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 ** 3
    known, scanning = {"cameras": known_cameras}, threading.Lock()

    def camera_list(refresh=False):
        with scanning:
            if refresh or known["cameras"] is None:
                source = engine.request or engine.source
                known["cameras"] = cameras(in_use=source["id"] if source and source["type"] == "camera" else None)
            return known["cameras"]

    def inputs(refresh=False):
        return {"cameras": camera_list(refresh), "files": [{"id": n, "name": n} for n in video_files(video_dirs)]}

    @app.before_request
    def local_only():
        origin = request.headers.get("Origin")
        host = urlparse(f"//{request.host}").hostname
        if host not in LOCAL or (origin and urlparse(origin).hostname not in LOCAL):
            return jsonify(error="TrackSense only answers this computer"), 403

    @app.errorhandler(ValueError)
    def bad_value(e):
        return jsonify(error=str(e)), 400

    @app.errorhandler(KeyError)
    def unknown(e):
        return jsonify(error=f"Unknown item: {e.args[0]}"), 404

    @app.errorhandler(413)
    def too_big(e):
        return jsonify(error="The video is larger than 2 GB"), 413

    def body(key, kind):
        value = (request.get_json(silent=True) or {}).get(key)
        if not isinstance(value, kind):
            raise ValueError(f"Missing or invalid field: {key}")
        return value

    @app.get("/api/state")
    def state():
        return jsonify(engine.state())

    @app.get("/api/stream")
    def stream():
        def frames():
            version = -1
            while not engine.closed:
                new, jpeg = engine.wait_jpeg(version)
                if jpeg is not None and new != version:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg) + jpeg + b"\r\n"
                version = new
        return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame", headers={"Cache-Control": "no-store"})

    @app.get("/api/frame")
    def frame():
        jpeg = engine.wait_jpeg(-1, 0)[1]
        return Response(jpeg, mimetype="image/jpeg") if jpeg else (jsonify(error="No frame yet"), 404)

    @app.get("/api/inputs")
    def list_inputs():
        return jsonify(inputs())

    @app.post("/api/inputs/refresh")
    def refresh_inputs():
        return jsonify(inputs(refresh=True))

    @app.post("/api/input")
    def choose():
        kind, id = body("type", str), body("id", str)
        if kind == "file":
            engine.open(kind, id, id, video_files(video_dirs)[id])
        elif kind == "camera" and re.fullmatch(r"\d{1,2}", id):
            engine.open(kind, id, f"Camera {id}", int(id))
        else:
            raise ValueError("Input must be a camera number or a listed file")
        return jsonify(ok=True)

    @app.post("/api/upload")
    def upload():
        item = request.files.get("file")
        if not item or Path(item.filename).suffix.lower() not in SUFFIXES:
            raise ValueError("Choose a video file: " + ", ".join(sorted(SUFFIXES)))
        folder = video_dirs[1] if len(video_dirs) > 1 else video_dirs[0]
        folder.mkdir(parents=True, exist_ok=True)
        stem = re.sub(r"[^\w-]+", "_", Path(item.filename).stem)[:60] or "video"
        name = f"{stem}_{uuid.uuid4().hex[:6]}{Path(item.filename).suffix.lower()}"
        item.save(folder / name)
        return jsonify(id=name, name=name)

    @app.post("/api/source")
    def source():
        engine.mark_source(body("id", str))
        return jsonify(ok=True)

    @app.post("/api/reset")
    def reset():
        engine.reset()
        return jsonify(ok=True)

    @app.post("/api/hands")
    def hands():
        engine.set_hands(body("enabled", bool))
        return jsonify(ok=True)

    @app.post("/api/play")
    def play():
        engine.play(body("playing", bool))
        return jsonify(ok=True)

    @app.post("/api/restart")
    def restart():
        engine.restart()
        return jsonify(ok=True)

    @app.get("/")
    @app.get("/<path:name>")
    def page(name="index.html"):
        if name.startswith("api/"):
            return jsonify(error="No such endpoint"), 404
        if not (dist / "index.html").exists():
            return "The frontend is not built. Run run.ps1, or npm run build in frontend.", 503
        return send_from_directory(dist, name if (dist / name).is_file() else "index.html")

    return app


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(ROOT / "weights/tracksense-seg.pt"))
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--file", help="open this listed video at start instead of the first webcam")
    p.add_argument("--idle", action="store_true", help="start without opening any input")
    a = p.parse_args()

    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex(("127.0.0.1", a.port)) == 0:
            sys.exit(f"Port {a.port} is in use. TrackSense may already be running at http://127.0.0.1:{a.port}. Close it, or use another port.")
    files = video_files(VIDEO_DIRS)
    if a.file:
        a.file = re.split(r"[\\/]", a.file)[-1]
        if a.file not in files:
            sys.exit(f"{a.file} was not found in the videos folder. Available: {', '.join(files) or 'nothing'}")

    def load():
        from .detect import Detector
        return Detector(a.weights)

    # With no webcam this opens camera 0 anyway: the UI reports it missing and keeps retrying.
    cameras = None if a.file or a.idle else find_cameras()
    engine = Engine(load)
    app = create_app(engine, known_cameras=cameras)
    if a.file:
        engine.open("file", a.file, a.file, files[a.file])
    elif not a.idle:
        camera = (cameras or [{"id": "0", "name": "Camera 0"}])[0]
        engine.open("camera", camera["id"], camera["name"], int(camera["id"]))
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    server = make_server("127.0.0.1", a.port, app, threaded=True)
    print(f"TrackSense is running at http://127.0.0.1:{a.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()


if __name__ == "__main__":
    main()
