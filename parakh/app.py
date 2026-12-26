"""Parakh in the browser, for people who do not want to type commands.

    python -m parakh.app

The server listens only on this computer, so videos never leave it.
"""
import json
import mimetypes
import os
import re
import shutil
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cv2

from . import analyse, report, trial

ROOT = Path(__file__).resolve().parent.parent
UPLOADS = Path("videos/app")
SLOTS = {f"{arm}_{period}": (arm, period) for arm in ("treated", "comparison") for period in ("before", "after")}
TYPES = (".mp4", ".mov", ".avi", ".webm", ".mkv", ".m4v")


class Stopped(Exception):
    pass


class Problem(Exception):
    """Something the person can fix. The message is shown to them."""


class Job:
    """One analysis at a time: it already uses every processor core."""

    def __init__(self):
        self.lock, self.state = threading.Lock(), dict(state="idle")
        self.stop = threading.Event()

    def start(self, work):
        with self.lock:
            if self.state["state"] == "running":
                raise Problem("An analysis is already running.")
            self.stop.clear()
            self.state = dict(state="running", message="Starting", percent=0)
        threading.Thread(target=self._run, args=(work,), daemon=True).start()

    def _run(self, work):
        try:
            self.state = dict(state="done", **work(self.tell))
        except Stopped:
            self.state = dict(state="idle")
        except (SystemExit, ValueError) as e:
            self.state = dict(state="failed", message=str(e))
        except Exception as e:
            self.state = dict(state="failed", message=f"Something went wrong: {e}")
            raise

    def tell(self, message, fraction):
        if self.stop.is_set():
            raise Stopped
        self.state = dict(state="running", message=message, percent=round(100 * min(max(fraction, 0), 1)))


JOB = Job()


def uploaded(slot):
    return next((p for p in UPLOADS.glob(f"{slot}.*") if p.suffix in TYPES), None)


def first_frame(path):
    ok, img = cv2.VideoCapture(str(path)).read()
    if not ok:
        raise Problem("This video could not be opened. Try saving it as MP4.")
    return img


def plan(body):
    """Check a request and turn it into the work to do."""
    speed = body.get("measure") != "near-misses"
    files = {s: uploaded(s) for s in SLOTS}
    if not files["treated_before"] or not files["treated_after"]:
        raise Problem("Add a before and an after video for the trial spot.")
    if bool(files["comparison_before"]) != bool(files["comparison_after"]):
        raise Problem("The unchanged spot needs both a before and an after video.")
    files = {s: p for s, p in files.items() if p}
    options = {}
    for arm in {SLOTS[s][0] for s in files}:
        if len({first_frame(files[f"{arm}_{p}"]).shape for p in ("before", "after")}) > 1:
            raise Problem("The before and after videos have different picture sizes. Film both with the same camera settings.")
        if speed:
            try:
                gate, metres = [float(x) for x in body["gates"][arm]], float(body["metres"][arm])
            except (KeyError, TypeError, ValueError):
                raise Problem("Mark both lines and type the distance between them.")
            if len(gate) != 8 or not 1 <= metres <= 500:
                raise Problem("The distance between the lines must be between 1 and 500 metres.")
            options[arm] = ["--step", "3", "--tiles", "1", "--gate=" + ",".join(f"{x:.1f}" for x in gate), "--gate-metres", str(metres)]
        else:
            options[arm] = []

    def work(tell):
        for i, (slot, path) in enumerate(files.items()):
            arm, period = SLOTS[slot]
            label = f"Video {i + 1} of {len(files)} ({'trial' if arm == 'treated' else 'unchanged'} spot, {period})"
            part = lambda stage, f: tell(f"{label}: {stage.lower()}", (i + (0.9 * f if stage.startswith("Following") else 0.9 + 0.1 * f)) / len(files))
            part("Following road users", 0)
            analyse.main([str(path), "--name", f"app_{slot}", *options[arm]], part)
        trial.judge({SLOTS[s]: [f"app_{s}"] for s in files}, speed, text="Vehicle speed" if speed else "Pedestrian near-misses")
        return dict(report="/results/my_trial.html", clips=[dict(slot=s, url=f"/results/app_{s}/annotated.mp4") for s in files])
    return work


def example():
    report.main("data/example_trial.csv", title="Example: the fix worked", text="Cones tighten the corner. These numbers are made up to show how a result looks.",
                tag='<span class="sim">SIMULATED DATA</span>', unit="day")
    return dict(state="done", example=True, report="/results/my_trial.html", clips=[])


def clear():
    if JOB.state["state"] == "running":
        raise Problem("Stop the analysis first.")
    for slot in SLOTS:
        for p in [*UPLOADS.glob(f"{slot}.*"), Path(f"results/cache/app_{slot}.pkl")]:
            p.unlink(missing_ok=True)
        shutil.rmtree(f"results/app_{slot}", ignore_errors=True)
    JOB.state = dict(state="idle")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def allowed(self, change=False):
        """Other websites open in the same browser must not be able to use this server."""
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        if host in ("127.0.0.1", "localhost") and (not change or self.headers.get("X-Parakh") == "1"):
            return True
        self.reply(dict(error="Not allowed"), 403)
        return False

    def reply(self, data, code=200, kind="application/json"):
        data = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.allowed():
            return
        url = urlparse(self.path)
        slot = parse_qs(url.query).get("slot", [""])[0]
        if url.path == "/":
            self.reply(Path(__file__).with_name("app.html").read_bytes(), kind="text/html; charset=utf-8")
        elif url.path == "/api/status":
            self.reply({**JOB.state, "videos": [s for s in SLOTS if uploaded(s)]})
        elif url.path == "/api/frame" and slot in SLOTS and uploaded(slot):
            try:
                self.reply(cv2.imencode(".jpg", first_frame(uploaded(slot)))[1].tobytes(), kind="image/jpeg")
            except Problem as e:
                self.reply(dict(error=str(e)), 400)
        elif url.path.startswith("/results/"):
            self.file(unquote(url.path[1:]))
        else:
            self.reply(dict(error="Not found"), 404)

    def file(self, name):
        path, base = Path(name).resolve(), Path("results").resolve()
        if not path.is_relative_to(base) or not path.is_file():
            return self.reply(dict(error="Not found"), 404)
        size, kind = path.stat().st_size, mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if kind == "text/html":
            return self.reply(path.read_bytes(), kind="text/html; charset=utf-8")
        ask = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))       # lets the browser skip within a video
        lo, hi = (int(ask[1]), min(int(ask[2] or size - 1), size - 1)) if ask else (0, size - 1)
        if lo > hi:
            return self.reply(b"", 416)
        self.send_response(206 if ask else 200)
        self.send_header("Content-Type", kind)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(hi - lo + 1))
        if ask:
            self.send_header("Content-Range", f"bytes {lo}-{hi}/{size}")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(lo)
            left = hi - lo + 1
            while left and (chunk := f.read(min(left, 1 << 18))):
                try:
                    self.wfile.write(chunk)
                except ConnectionError:                      # the viewer skipped ahead
                    return
                left -= len(chunk)

    def do_PUT(self):
        if not self.allowed(change=True):
            return
        q = parse_qs(urlparse(self.path).query)
        slot, kind = q.get("slot", [""])[0], q.get("type", [""])[0].lower()
        left = int(self.headers.get("Content-Length", 0))
        self.close_connection = True
        if slot not in SLOTS or kind not in TYPES or not left:
            return self.reply(dict(error="Choose a video file: MP4, MOV, AVI, WEBM or MKV."), 400)
        if JOB.state["state"] == "running":
            return self.reply(dict(error="Wait for the analysis to finish, or stop it."), 409)
        UPLOADS.mkdir(parents=True, exist_ok=True)
        part = UPLOADS / f"{slot}.part{kind}"
        with open(part, "wb") as f:
            while left and (chunk := self.rfile.read(min(left, 1 << 20))):
                f.write(chunk)
                left -= len(chunk)
        try:
            if left:
                raise Problem("The video did not copy completely. Try again.")
            first_frame(part)
        except Problem as e:
            part.unlink()
            return self.reply(dict(error=str(e)), 400)
        for old in [p for p in UPLOADS.glob(f"{slot}.*") if p != part]:
            old.unlink()
        os.replace(part, UPLOADS / f"{slot}{kind}")
        self.reply(dict(ok=True))

    def do_POST(self):
        if not self.allowed(change=True):
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path == "/api/run":
                JOB.start(plan(body))
                self.reply(dict(ok=True))
            elif self.path == "/api/stop":
                JOB.stop.set()
                self.reply(dict(ok=True))
            elif self.path == "/api/example":
                if JOB.state["state"] == "running":
                    raise Problem("Stop the analysis first.")
                self.reply(example())
            elif self.path == "/api/clear":
                clear()
                self.reply(dict(ok=True))
            else:
                self.reply(dict(error="Not found"), 404)
        except (Problem, json.JSONDecodeError) as e:
            self.reply(dict(error=str(e)), 400)


class Server(ThreadingHTTPServer):
    allow_reuse_address = False          # on Windows, reuse would let two copies share one port
    daemon_threads = True


def serve(port=8765):
    os.chdir(ROOT)
    Path("results").mkdir(exist_ok=True)
    try:
        return Server(("127.0.0.1", port), Handler)
    except OSError:
        return Server(("127.0.0.1", 0), Handler)


def main():
    server = serve()
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Parakh is open at {url}\nKeep this window open. Close it to stop Parakh.")
    if not os.environ.get("NO_OPEN"):
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
