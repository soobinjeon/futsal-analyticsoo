"""service.hub: the state of jobs from their logs, the results it lists, how far the checks are, what it serves."""
import json
import subprocess
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from futsal.analytics.tracks import PlayerTrack, TrackSet
from service import hub


def test_jobs_are_waiting_running_done_or_failed(tmp_path):
    (tmp_path / "run.log").write_text("step 1\nstep 2 of 9\r\nstep 3 of 9\n")
    (tmp_path / "done.log").write_text("x\nall done\n")
    (tmp_path / "bad.log").write_text("Traceback (most recent call last):\n  File x\nKeyError: 'a'\n")
    (tmp_path / "own.log").write_text("made it -> out.mp4\n")
    jobs = [{"name": n, "log": str(tmp_path / f"{n}.log")} for n in ("none", "run", "done", "bad")]
    jobs.append({"name": "own", "log": str(tmp_path / "own.log"), "done": "->", "what": "its own end mark"})
    text = subprocess.run(["sh", "-c", hub.job_script(jobs)], capture_output=True, text=True).stdout
    rows = {r["name"]: r for r in hub.parse_jobs(jobs, text)}
    assert [rows[n]["state"] for n in ("none", "run", "done", "bad", "own")] == ["waiting", "running", "done", "failed", "done"]
    assert rows["run"]["tail"] == ["step 1", "step 2 of 9", "step 3 of 9"] and rows["run"]["idle_s"] < 60
    assert rows["none"]["idle_s"] is None and rows["own"]["what"] == "its own end mark"


def test_a_job_that_cannot_be_reached_says_so(tmp_path):
    cfg = hub.EXAMPLE | {"remotes": {"far": {"exec": [str(tmp_path / "no-such-command")]}},
                         "jobs": [{"name": "a", "log": "/x.log", "on": "far"}, {"name": "b", "log": str(tmp_path / "b.log")}]}
    assert [r["state"] for r in hub.jobs_state(cfg)] == ["unreachable", "waiting"]


def test_add_job_replaces_one_of_the_same_name(tmp_path):
    f = tmp_path / "hub" / "hub.json"
    hub.add_job(f, "a", "/1.log")
    hub.add_job(f, "b", "/2.log", on="pod", done="finished")
    hub.add_job(f, "a", "/3.log", what="again")
    jobs = hub.load_config(f)["jobs"]
    assert [(j["name"], j["log"]) for j in jobs] == [("b", "/2.log"), ("a", "/3.log")] and jobs[0]["done"] == "finished"


def tracks_file(folder, minutes=1.0):
    folder.mkdir(parents=True)
    n = int(minutes * 600)
    xy = np.stack([np.linspace(5, 35, n), np.full(n, 10.0)], 1)
    ts = TrackSet(length=40.0, width=20.0, fps=10.0, start=0.0, players=[PlayerTrack(id=1, team="?", xy=xy), PlayerTrack(id=2, team="?", xy=xy[::-1])])
    ts.compute_stats()
    ts.dump(str(folder / "tracks.json"))


def test_results_are_found_with_their_videos(tmp_path):
    tracks_file(tmp_path / "runs" / "1008" / "600-60")
    tracks_file(tmp_path / "extra" / "game_a", minutes=2.0)
    (tmp_path / "extra" / "game_a" / "check_0-120.mp4").write_bytes(b"0123456789")
    tracks_file(tmp_path / "runs" / "train" / "x")                       # training results are not analysis results
    rows = hub.results([tmp_path / "runs", tmp_path / "extra", tmp_path / "missing"])
    assert sorted(r["name"] for r in rows) == ["1008/600-60", "game_a"] and [r["id"] for r in rows] == [0, 1]
    a = next(r for r in rows if r["name"] == "game_a")
    assert a["players"] == 2 and a["minutes"] == 2.0 and a["videos"] == ["check_0-120.mp4"] and a["km"] == 0.1    # 2 x 30 m, to 0.1 km


def test_progress_of_the_checks(tmp_path):
    chains = tmp_path / "chains_g.json"
    chains.write_text(json.dumps({"match": "m", "chains": [
        {"id": 0, "tracklets": [{"clip": "0-120", "camera": "cam1", "track": 3}, {"clip": "120-120", "camera": "cam1", "track": 9}]},
        {"id": 1, "tracklets": [{"clip": "0-120", "camera": "cam2", "track": 3}]}]}))
    task = {"kind": "names", "file": str(chains), "labels": str(tmp_path)}
    assert hub.task_progress(task) == {"done": 0, "total": 2, "unit": "묶음"}
    (tmp_path / "chains_g_names.json").write_text(json.dumps({"players": ["a"], "tracklets": {"120-120/cam1/9": "a"}}))
    assert hub.task_progress(task)["done"] == 1
    check = {"kind": "joints", "file": str(tmp_path / "check.json"), "labels": str(tmp_path), "match": "m", "clips": ["0-120"]}
    assert hub.task_progress(check)["total"] is None                     # the tool has not drawn its sample yet
    (tmp_path / "check.json").write_text(json.dumps({"items": [{"verdict": "ok"}, {"verdict": None}, {"verdict": "fixed"}]}))
    assert hub.task_progress(check) == {"done": 2, "total": 3, "unit": "명"}
    cmd = hub.task_command(check, 8123)
    assert cmd[2:5] == ["-m", "service.label.joints", str(tmp_path / "check.json")] and cmd[-2:] == ["--clips", "0-120"] and "8123" in cmd


def test_gpu_rows_mark_what_is_over_its_limit():
    samples = {"power_w": [({"Hostname": "a", "gpu": "0"}, "95.5"), ({"Hostname": "a", "gpu": "1"}, "575")],
               "temp_c": [({"Hostname": "a", "gpu": "0"}, "42"), ({"Hostname": "a", "gpu": "1"}, "68")]}
    rows = hub.gpu_rows(samples, {"a": {"power_w": 420, "temp_c": 80}})
    assert [(r["gpu"], r["over"]) for r in rows] == [("0", []), ("1", ["power_w"])] and rows[1]["temp_c"] == 68.0


@pytest.mark.parametrize("header, want", [(None, None), ("bytes=0-3", (0, 3)), ("bytes=4-", (4, 9)), ("bytes=-3", (7, 9)),
                                          ("bytes=8-99", (8, 9)), ("bytes=12-", None), ("items=0-3", None), ("bytes=-", None)])
def test_byte_range(header, want):
    assert hub.byte_range(header, 10) == want


def test_the_page_the_state_and_a_part_of_a_video_are_served(tmp_path, monkeypatch):
    monkeypatch.setenv("FUTSAL_DATA", str(tmp_path))
    tracks_file(tmp_path / "runs" / "m" / "0-60")
    (tmp_path / "runs" / "m" / "0-60" / "trackview.mp4").write_bytes(bytes(range(100)))
    (tmp_path / "runs" / "m" / "0-60" / "summary.json").write_text("{}")
    h = hub.Hub(tmp_path / "hub" / "hub.json")
    for key in ("results", "tasks", "gpus"):
        h.refresh(key)
    server = ThreadingHTTPServer(("127.0.0.1", 0), hub.handler(h))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def get(path, **headers):
        try:
            with urllib.request.urlopen(urllib.request.Request(base + path, headers=headers), timeout=5) as r:
                return r.status, r.read(), r.headers
        except urllib.error.HTTPError as e:
            return e.code, b"", e.headers
    try:
        assert b"<title>" in get("/")[1] and get("/viewer/viewer.js")[0] == 200
        state = json.loads(get("/api/state")[1])
        assert state["results"][0]["name"] == "m/0-60" and state["config_there"] is False and state["tasks"] == []
        assert json.loads(get("/r/0/tracks.json")[1])["players"][0]["id"] == 1
        code, part, head = get("/r/0/trackview.mp4", Range="bytes=10-19")
        assert code == 206 and part == bytes(range(10, 20)) and head["Content-Range"] == "bytes 10-19/100"
        assert get("/r/0/summary.json")[0] == 404 and get("/r/7/tracks.json")[0] == 404        # only what is listed
        assert get("/viewer/../hub.py")[0] == 404
    finally:
        server.shutdown()
