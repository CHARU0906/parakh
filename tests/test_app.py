import http.client
import json
import threading

import cv2
import numpy as np
import pytest

from parakh import app


@pytest.fixture
def ask(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app, "JOB", app.Job())
    server = app.serve(0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def send(method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        c.request(method, path, body, {"X-Parakh": "1"} if headers is None else headers)
        r = c.getresponse()
        return r.status, r.read()
    yield send
    server.shutdown()
    server.server_close()


def film(path, size=(320, 240)):
    v = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, size)
    for _ in range(5):
        v.write(np.zeros((size[1], size[0], 3), np.uint8))
    v.release()
    return path.read_bytes()


def test_other_websites_are_refused(ask):
    assert ask("POST", "/api/clear", headers={})[0] == 403
    assert ask("GET", "/", headers={"Host": "evil.example"})[0] == 403


def test_only_results_can_be_read(ask, tmp_path):
    (tmp_path / "secret.txt").write_text("no")
    (tmp_path / "results" / "ok.txt").write_text("yes")
    assert ask("GET", "/results/ok.txt") == (200, b"yes")
    assert ask("GET", "/results/ok.txt", headers={"Range": "bytes=1-"}) == (206, b"es")
    for path in ("/results/../secret.txt", "/results/%2e%2e/secret.txt", "/results/..%5csecret.txt"):
        assert ask("GET", path)[0] == 404


def test_uploads_are_checked(ask, tmp_path):
    assert ask("PUT", "/api/video?slot=treated_before&type=.exe", b"x")[0] == 400
    assert ask("PUT", "/api/video?slot=../x&type=.mp4", b"x")[0] == 400
    assert ask("PUT", "/api/video?slot=treated_before&type=.mp4", b"not a video")[0] == 400
    assert list((tmp_path / "videos/app").iterdir()) == []


def test_problems_are_explained_before_the_long_wait(ask, tmp_path):
    run = lambda **b: json.loads(ask("POST", "/api/run", json.dumps(b))[1])["error"]
    small, large = film(tmp_path / "a.avi"), film(tmp_path / "b.avi", (640, 480))
    put = lambda slot, data: ask("PUT", f"/api/video?slot={slot}&type=.avi", data)[0]
    assert "before and an after" in run()
    assert put("treated_before", small) == put("treated_after", large) == 200
    assert "different picture sizes" in run()
    assert put("treated_after", small) == 200
    assert "Mark both lines" in run()
    assert put("comparison_before", small) == 200
    assert "unchanged spot" in run()
    assert ask("POST", "/api/clear")[0] == 200
    assert json.loads(ask("GET", "/api/status")[1])["videos"] == []
