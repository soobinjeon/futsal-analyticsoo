"""The analysis server's HTTP flow (service/app): videos (upload or link) -> calibrate (propose, approve) -> analyze
-> results. futsal.calib.auto_match.run and futsal.pipeline.analyze.analyze are replaced by fakes that write the files
the real ones write (both are tested on their own)."""
import json

import pytest

pytest.importorskip("fastapi")              # the service extra (pip install -e ".[service]")
from fastapi.testclient import TestClient

from futsal.calib import auto_match
from futsal.pipeline import analyze as pipeline
from service.app import worker
from service.app.main import create_app


@pytest.fixture()
def env(tmp_path, monkeypatch):
    for var, sub in (("FUTSAL_VIDEOS", "videos"), ("FUTSAL_MATCHES", "matches"), ("FUTSAL_RUNS", "runs")):
        monkeypatch.setenv(var, str(tmp_path / sub))
    calls = {"calibrate": [], "analyze": []}

    def fake_calibrate(videos, match, *, approve=None, force=False, court=None, offset=None, log=print, **kw):
        calls["calibrate"].append({"videos": videos, "match": match, "approve": approve, "court": court, "offset": offset})
        d = tmp_path / "matches" / match
        d.mkdir(parents=True, exist_ok=True)
        (d / "sync.json").write_text(json.dumps({"offset_a_minus_b_s": 12.5}))
        for n in (1, 2):
            (d / f"auto_overlay_cam{n}.jpg").write_bytes(b"\xff\xd8jpeg")
            if approve is None or approve(n, str(d / f"auto_overlay_cam{n}.jpg")):
                (d / f"calib_cam{n}.json").write_text("{}")
                (d / f"H_cam{n}.json").write_text("{}")
        log("calibrated")
        return 0 if approve is None else 1

    def fake_analyze(videos, start, duration, out=None, opts=None, log=print):
        calls["analyze"].append({"videos": videos, "start": start, "duration": duration, "opts": opts})
        if start < 0:
            raise pipeline.InputError("bad window")
        run = tmp_path / "runs" / "m1" / f"{start:g}-{duration:g}"
        run.mkdir(parents=True)
        (run / "tracks.json").write_text(json.dumps({"players": [], "fps": 10, "n_frames": 0}))
        (run / "summary.json").write_text(json.dumps({"window_cam1_s": [start, start + duration], "tracker": "v2",
                                                      "ids": 10, "ids_over_half": 9, "events": 2}))
        (run / "events.csv").write_text("x\n")
        (run / "det_cam1.json").write_text("{}")
        log("analysed")
        return {"out": str(run), "files": [str(run / "tracks.json")], "tracker": "v2", "ids": 10, "ids_over_half": 9,
                "events": 2}

    monkeypatch.setattr(auto_match, "run", fake_calibrate)
    monkeypatch.setattr(pipeline, "analyze", fake_analyze)
    app = create_app(str(tmp_path / "service"), start_worker=False)
    with TestClient(app) as c:
        c.store, c.tmp, c.calls = app.state.store, tmp_path, calls
        yield c


def upload(c, mid, cam, data: bytes, name="cam.mp4", chunk=7):
    url = f"/api/matches/{mid}/videos/{cam}"
    off = 0
    while off < len(data):
        assert int(c.head(url).headers["Upload-Offset"]) == off
        r = c.patch(url, params={"name": name} if off == 0 else None, content=data[off:off + chunk],
                    headers={"Upload-Offset": str(off)})
        assert r.status_code == 204, r.text
        off = int(r.headers["Upload-Offset"])
    return c.post(url + "/complete")


def status(c, mid="m1"):
    return c.get(f"/api/matches/{mid}").json()["status"]


def test_upload_link_calibrate_analyze(env):
    c = env
    assert c.post("/api/matches", json={"id": "m1", "title": "test"}).status_code == 201
    assert status(c) == "created"
    r = upload(c, "m1", 1, b"0123456789" * 5, name="Playbook_1_A.mp4")
    assert r.status_code == 200 and r.json()["bytes"] == 50 and r.json()["complete"]
    assert (c.tmp / "videos" / "m1" / "Playbook_1_A.mp4").read_bytes() == b"0123456789" * 5
    assert status(c) == "uploading"
    linked = c.tmp / "elsewhere" / "cam2.mp4"
    linked.parent.mkdir()
    linked.write_bytes(b"x" * 9)
    r = c.post("/api/matches/m1/videos/2/link", json={"path": str(linked)})
    assert r.status_code == 200 and not r.json()["uploaded"]
    assert status(c) == "ready"

    assert c.post("/api/matches/m1/analyze", json={"start": 0, "duration": 30}).status_code == 409   # not calibrated
    job = c.post("/api/matches/m1/calibrate", json={}).json()
    assert status(c) == "calibrating"
    assert c.post("/api/matches/m1/calibrate", json={}).status_code == 409                          # one job at a time
    worker.drain(c.store)
    assert c.get(f"/api/jobs/{job['id']}").json()["status"] == "done"
    m = c.get("/api/matches/m1").json()
    assert m["status"] == "needs_review" and m["calibration"]["cameras"] == {"cam1": "proposed", "cam2": "proposed"}
    assert m["calibration"]["sync"]["offset_s"] == 12.5
    assert c.get("/api/matches/m1/cameras/1/overlay").content == b"\xff\xd8jpeg"
    call = c.calls["calibrate"][0]
    assert call["videos"] == [str(c.tmp / "videos" / "m1" / "Playbook_1_A.mp4"), str(linked.resolve())]
    assert call["match"] == "m1" and call["court"] == "40x20" and call["approve"](1, "x") is False

    c.post("/api/matches/m1/calibrate", json={"approve": True, "offset": 12.4})
    worker.drain(c.store)
    assert status(c) == "calibrated" and c.calls["calibrate"][1]["approve"] is None
    assert c.calls["calibrate"][1]["offset"] == 12.4
    assert c.post("/api/matches/m1/calibrate", json={"approve": True}).status_code == 409             # done: force
    assert len(c.calls["calibrate"]) == 2 and status(c) == "calibrated"
    assert c.post("/api/matches/m1/calibrate", json={"approve": True, "force": True}).status_code == 202
    worker.drain(c.store)
    assert len(c.calls["calibrate"]) == 3 and status(c) == "calibrated"

    job = c.post("/api/matches/m1/analyze", json={"start": 600, "duration": 30, "ball": True}).json()
    assert status(c) == "analyzing"
    worker.drain(c.store)
    j = c.get(f"/api/jobs/{job['id']}").json()
    assert j["status"] == "done" and j["result"]["ids"] == 10 and "analysed" in j["log"]
    opts = c.calls["analyze"][0]["opts"]
    assert opts.ball_model == "ball" and opts.video and opts.ids == "v2" and opts.court == "40x20"
    m = c.get("/api/matches/m1").json()
    assert m["status"] == "done" and m["runs"][0]["id"] == "600-30"
    assert m["runs"][0]["files"] == ["events.csv", "summary.json", "tracks.json"]          # no detection caches
    assert m["runs"][0]["summary"]["ids_over_half"] == 9
    assert c.get("/api/matches/m1/tracks").json()["fps"] == 10
    assert c.get("/api/matches/m1/runs/600-30/summary.json").json()["tracker"] == "v2"
    assert c.get("/api/matches/m1/runs/600-30/det_cam1.json").status_code == 404
    assert c.get("/api/matches/m1/runs/../tracks.json").status_code == 404
    assert c.get("/api/matches/m1/runs/.hidden/tracks.json").status_code == 404
    assert [x["id"] for x in c.get("/api/matches").json()] == ["m1"]


def test_bad_inputs(env):
    c = env
    assert c.post("/api/matches", json={"id": "../x"}).status_code == 400
    assert c.post("/api/matches", json={"id": "m1", "court": "big"}).status_code == 422
    assert c.post("/api/matches", json={"id": "m1"}).status_code == 201
    assert c.post("/api/matches", json={"id": "m1"}).status_code == 409
    assert c.get("/api/matches/nope").status_code == 404
    url = "/api/matches/m1/videos/1"
    assert c.patch(url, content=b"abc").status_code == 409                              # first upload must name it
    assert c.patch(url, params={"name": "../evil.mp4"}, content=b"abc").status_code == 400
    assert c.patch(url, params={"name": "a.txt"}, content=b"abc").status_code == 400
    assert c.patch(url, params={"name": "a.mp4"}, content=b"abc", headers={"Upload-Offset": "0"}).status_code == 204
    assert c.patch(url, content=b"def", headers={"Upload-Offset": "1"}).status_code == 409   # offset mismatch
    assert c.post("/api/matches/m1/videos/2/complete").status_code == 409                    # nothing uploaded
    assert c.patch("/api/matches/m1/videos/3", params={"name": "a.mp4"}, content=b"a").status_code == 400
    assert c.post("/api/matches/m1/videos/2/link", json={"path": "relative.mp4"}).status_code == 400
    assert c.post("/api/matches/m1/videos/2/link", json={"path": str(c.tmp / "none.mp4")}).status_code == 400
    assert c.post("/api/matches/m1/videos/1/link", json={"path": str(c.tmp)}).status_code == 400
    assert c.post("/api/matches/m1/calibrate", json={}).status_code == 409                   # videos first
    assert c.get("/api/matches/m1/cameras/1/overlay").status_code == 404
    assert c.post("/api/matches/m1/analyze", json={"start": 0, "duration": 0}).status_code == 422
    assert c.get("/api/matches/m1/tracks").status_code == 404
    assert c.get("/api/jobs/99").status_code == 404


def test_failed_job_shows_on_the_match_and_in_its_log(env):
    c = env
    c.post("/api/matches", json={"id": "m1"})
    for cam in (1, 2):
        p = c.tmp / f"v{cam}.mp4"
        p.write_bytes(b"v")
        c.post(f"/api/matches/m1/videos/{cam}/link", json={"path": str(p)})
    c.post("/api/matches/m1/calibrate", json={"approve": True})
    worker.drain(c.store)
    c.store.enqueue("m1", "analyze", {"start": -1, "duration": 30})           # the fake refuses this window
    worker.drain(c.store)
    j = c.store.jobs("m1")[0]
    assert j["status"] == "failed" and j["error"] == "InputError: bad window"
    assert status(c) == "failed"
    assert "InputError" in c.get(f"/api/jobs/{j['id']}/log").text
    c.post("/api/matches/m1/analyze", json={"start": 0, "duration": 30})         # a new job clears it
    worker.drain(c.store)
    assert status(c) == "done"


def test_restart_requeues_a_running_job(env):
    c = env
    c.post("/api/matches", json={"id": "m1"})
    job = c.store.enqueue("m1", "calibrate", {})
    assert c.store.next_job()["id"] == job["id"]                                 # taken, then the server stopped
    assert c.store.next_job() is None
    c.store.requeue_running()
    assert c.store.next_job()["id"] == job["id"]


def test_demo_and_court(env):
    c = env
    m = c.post("/api/demo", params={"seconds": 20}).json()
    assert m["id"] == "demo1" and m["status"] == "done"
    assert len(c.get("/api/matches/demo1/tracks").json()["players"]) == 10
    assert c.get("/api/court", params={"size": "38x18"}).json()["length"] == 38
