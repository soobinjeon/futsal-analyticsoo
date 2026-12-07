"""The team web service (service/web): password, venues, recordings, uploads, and the worker that walks a recording
through its stages. The stages' programs are replaced by fakes that write files (the programs are tested on their
own); the real dependency graph, gates and states are used."""
import dataclasses
import json
import time

import numpy as np
import pytest

pytest.importorskip("fastapi")              # the service extra (pip install -e ".[service]")
from fastapi.testclient import TestClient

from service.web import stages as S
from service.web.db import DB
from service.web.main import create_app

PW = "team-pw"


def fake_stages(calls: list, fail=(), slow=()):
    def make(key):
        def run(ctx):
            calls.append((ctx.rid, ctx.game, key))
            if key in fail:
                raise RuntimeError(f"{key} broke")
            if key in slow:
                while not ctx.cancel():
                    time.sleep(0.01)
                raise S.Cancelled("멈춤")
            if key == "calib":                       # the clock difference and the automatic candidates
                d = ctx.calib_dir()
                d.mkdir(parents=True, exist_ok=True)
                (d / "sync.json").write_text(json.dumps({"offset_a_minus_b_s": 147.06}))
                for c in (1, 2):
                    (d / f"auto_overlay_cam{c}.jpg").write_bytes(b"\xff\xd8jpeg")
            if key == "track":
                for c in (1, 2):
                    (ctx.calib_dir() / f"calib_cam{c}.json").write_text("{}")
            if key == "games":
                ctx.db.set_games(ctx.rid, [{"start_s": 10, "end_s": 600}, {"start_s": 700, "end_s": 1500}],
                                 confirmed=False, source="ball")
            f = ctx.folder / "out" / f"{ctx.game}_{key}.txt"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("x")
            ctx.say(f"{key} 1/2")
            ctx.progress(0.5, "half")
            return {"file": str(f)}
        return run
    return {k: dataclasses.replace(s, run=make(k), done=None) for k, s in S.STAGES.items()}


@pytest.fixture()
def env(tmp_path, monkeypatch):
    for var, sub in (("FUTSAL_VIDEOS", "videos"), ("FUTSAL_MATCHES", "matches"), ("FUTSAL_RUNS", "runs"),
                     ("FUTSAL_DATA", "data")):
        monkeypatch.setenv(var, str(tmp_path / sub))
    apps = []

    def make(stages=None, login=True):
        app = create_app(tmp_path / "web", start_worker=stages is not None, password=PW, stages=stages, poll=0.02)
        apps.append(app)
        c = TestClient(app)
        if login:
            assert c.post("/api/login", json={"password": PW}).status_code == 200
        return c

    yield tmp_path, make
    for app in apps:
        app.state.worker.stop()


def video_file(tmp_path, name: str) -> str:
    p = tmp_path / "src" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\x00" * 64)
    return str(p)


def new_recording(c, tmp_path, rid="r1", mode="stop") -> None:
    assert c.post("/api/recordings", json={"id": rid, "date": "2026-12-03", "mode": mode}).status_code == 201
    for cam in (1, 2):
        r = c.post(f"/api/recordings/{rid}/videos/{cam}/1/link", json={"path": video_file(tmp_path, f"{rid}_c{cam}.mp4")})
        assert r.status_code == 200, r.text


def wait_for(c, rid, pred, timeout=10.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = c.get(f"/api/recordings/{rid}").json()
        if pred(r):
            return r
        time.sleep(0.02)
    raise AssertionError(f"timed out: {r['state']} {[(s['game'], s['stage'], s['status'], s['message']) for s in r['steps']]}")


def steps(r) -> dict:
    return {(s["game"], s["stage"]): s for s in r["steps"]}


def test_team_password(env):
    tmp_path, make = env
    c = make(login=False)
    assert c.get("/api/health").json()["ok"]
    assert c.get("/api/recordings").status_code == 401
    assert c.post("/api/login", json={"password": "nope"}).status_code == 403
    assert c.get("/api/recordings", headers={"Authorization": f"Bearer {PW}"}).status_code == 200
    assert c.post("/api/login", json={"password": PW}).status_code == 200
    assert c.get("/api/recordings").json() == []
    assert c.get("/").status_code in (200, 307)            # pages come without the password


def test_password_made_when_none_given(tmp_path, monkeypatch):
    monkeypatch.delenv("FUTSAL_WEB_PASSWORD", raising=False)
    create_app(tmp_path / "web", start_worker=False)
    p = tmp_path / "web" / "password"
    assert len(p.read_text().strip()) >= 12 and (p.stat().st_mode & 0o777) == 0o600


def test_venues_recordings_uploads(env):
    tmp_path, make = env
    c = make()
    v = c.post("/api/venues", json={"name": "학교 운동장", "length": 40, "width": 20}).json()
    assert v["id"] == "v1" and v["size_measured"] is False
    assert c.post("/api/venues", json={"name": "둘째"}).json()["id"] == "v2"
    assert c.patch("/api/venues/v1", json={"size_measured": True}).json()["size_measured"] is True
    assert c.post("/api/recordings", json={"id": "bad name"}).status_code == 400
    r = c.post("/api/recordings", json={"id": "1210", "date": "2026-12-10", "venue_id": "v1"}).json()
    assert r["state"] == "upload" and r["venue"]["name"] == "학교 운동장"
    assert c.post("/api/recordings", json={"id": "1210"}).status_code == 409

    # cam1 uploaded in two pieces (resumable), cam2 linked
    u = "/api/recordings/1210/videos/1/1"
    assert c.patch(u + "?name=IMG_0001.MOV", content=b"abc", headers={"Upload-Offset": "0"}).status_code == 204
    assert c.head(u).headers["Upload-Offset"] == "3"
    assert c.patch(u, content=b"zz", headers={"Upload-Offset": "1"}).status_code == 409
    assert c.patch(u, content=b"def", headers={"Upload-Offset": "3"}).status_code == 204
    assert c.post("/api/recordings/1210/run").status_code == 409          # cam1 not complete, no cam2
    vids = c.post(u + "/complete").json()
    stored = tmp_path / "videos" / "1210" / "1210_cam1_1.mov"           # a name no other recording has
    assert stored.read_bytes() == b"abcdef" and vids["cam1"][0]["name"] == "IMG_0001.MOV"
    assert c.post("/api/recordings/1210/videos/2/1/link", json={"path": "relative.mp4"}).status_code == 400
    assert c.post("/api/recordings/1210/videos/2/1/link", json={"path": video_file(tmp_path, "b.mp4")}).status_code == 200
    r = c.get("/api/recordings/1210").json()
    assert r["state"] == "new" and r["videos"]["cam2"][0]["uploaded"] is False
    assert [x["id"] for x in c.get("/api/recordings").json()] == ["1210"]
    assert c.get("/api/venues/v1").json()["recordings"] == ["1210"]
    out = c.delete("/api/recordings/1210").json()
    assert out["deleted"] == "1210" and stored.exists()                  # uploads stay
    assert c.get("/api/recordings/1210").status_code == 404


def test_stop_mode_waits_for_people(env):
    tmp_path, make = env
    calls = []
    c = make(fake_stages(calls))
    new_recording(c, tmp_path)
    c.post("/api/recordings/r1/run")
    r = wait_for(c, "r1", lambda r: r["state"] == "mapping_wait")
    st = steps(r)
    assert all(st[(0, k)]["status"] == "done" for k in ("join", "view", "calib", "ball_detect"))
    assert st[(0, "track")]["status"] == "queued" and "매핑 확인" in st[(0, "track")]["message"]
    m = c.get("/api/recordings/r1/mapping").json()
    assert m["waiting"] and m["cameras"]["cam1"]["state"] == "candidate" and m["offset"] == pytest.approx(147.06)
    assert c.get("/api/recordings/r1/overlay/1").content == b"\xff\xd8jpeg"
    assert c.post("/api/recordings/r1/mapping/approve", headers={"X-Author": "%EC%88%98%EB%B9%88"}).status_code == 200
    r = wait_for(c, "r1", lambda r: r["state"] == "games_wait")
    assert steps(r)[(0, "mapping_ok")]["message"] == "사람이 승인 (수빈)"
    g = c.get("/api/recordings/r1/games").json()
    assert [(x["n"], x["start_s"], x["confirmed"]) for x in g] == [(1, 10, False), (2, 700, False)]
    bad = {"games": [{"start_s": 0, "end_s": 650}, {"start_s": 600, "end_s": 900}]}
    assert c.put("/api/recordings/r1/games", json=bad).status_code == 400
    body = {"games": [{"start_s": 10, "end_s": 600}, {"start_s": 690, "end_s": 1500, "name": "둘째 경기"},
                      {"start_s": 1500, "end_s": 1600, "kind": "skip"}]}
    g = c.put("/api/recordings/r1/games", json=body).json()
    assert [(x["n"], x["name"], x["kind"]) for x in g] == [(1, "경기 1", "game"), (2, "둘째 경기", "game"), (3, "경기 3", "skip")]
    r = wait_for(c, "r1", lambda r: r["state"] == "results")
    st = steps(r)
    for n in (1, 2):
        assert [st[(n, k)]["status"] for k in ("people", "link", "bundle")] == ["done"] * 3
        order = [k for rid, game, k in calls if game == n]
        assert order == ["people", "link", "bundle"]
    assert (3, "people") not in st                                         # a skipped stretch gets no steps
    assert r["todo"] == "경기 확인" and all(gr["status"] == "done" for gr in r["groups"])
    j = c.get("/api/jobs/r1:1:bundle").json()
    assert j["status"] == "done" and any("bundle 1/2" in x for x in j["log"])
    assert c.get("/api/jobs").json() == []                                # nothing waiting


def test_auto_mode_runs_through(env):
    tmp_path, make = env
    calls = []
    c = make(fake_stages(calls))
    new_recording(c, tmp_path, mode="auto")
    c.post("/api/recordings/r1/run")
    r = wait_for(c, "r1", lambda r: r["state"] == "results")
    assert steps(r)[(0, "mapping_ok")]["message"] == "자동 통과"
    assert sum(k == "bundle" for _, _, k in calls) == 2


def test_rerun_marks_later_stages_stale(env):
    tmp_path, make = env
    calls = []
    c = make(fake_stages(calls))
    new_recording(c, tmp_path, mode="auto")
    c.post("/api/recordings/r1/run")
    wait_for(c, "r1", lambda r: r["state"] == "results")
    assert c.post("/api/jobs/r1:0:mapping_ok/rerun").status_code == 400
    c.post("/api/jobs/r1:0:ball_detect/rerun")
    r = wait_for(c, "r1", lambda r: steps(r)[(0, "ball_detect")]["status"] == "done" and steps(r)[(0, "ball_detect")]["attempt"] == 2)
    st = steps(r)
    assert st[(0, "ball_path")]["status"] == "stale" and st[(1, "bundle")]["status"] == "stale"
    assert st[(0, "track")]["status"] == "done"                           # not after ball_detect
    log = c.get("/api/jobs/r1:0:ball_detect/log").text
    assert "# removed" in log                                              # its own old file went first
    c.post("/api/jobs/r1:0:ball_path/rerun", json={"follow": True})
    r = wait_for(c, "r1", lambda r: r["state"] == "results" and all(s["status"] == "done" for s in r["steps"]))
    assert steps(r)[(2, "bundle")]["attempt"] == 2


def test_failure_and_cancel(env):
    tmp_path, make = env
    calls = []
    c = make(fake_stages(calls, fail={"calib"}, slow={"ball_detect"}))   # one step at a time per lane: the slow one on the GPU
    new_recording(c, tmp_path)
    c.post("/api/recordings/r1/run")
    r = wait_for(c, "r1", lambda r: r["state"] == "failed")
    st = steps(r)
    assert st[(0, "calib")]["error"] == "calib broke" and "RuntimeError" in c.get("/api/jobs/r1:0:calib/log").text
    assert st[(0, "ball_detect")]["status"] == "running"
    jobs = c.get("/api/jobs").json()
    assert [j["status"] for j in jobs][:1] == ["running"] and any(j["job"] == "r1:0:calib" for j in jobs)
    assert c.post("/api/jobs/r1:0:ball_detect/cancel").json()["status"] == "stopping"
    r = wait_for(c, "r1", lambda r: steps(r)[(0, "ball_detect")]["status"] == "todo")
    assert steps(r)[(0, "ball_detect")]["message"] == "멈춤"
    assert c.get("/api/jobs/nope").status_code == 404


def test_imported_results_are_not_run_again(env):
    """A stage whose results are there when it is reached is marked done (imported recordings)."""
    tmp_path, make = env
    calls = []
    st = fake_stages(calls)
    st["join"] = dataclasses.replace(st["join"], done=lambda ctx: {"cam1": "x"})
    c = make(st)
    new_recording(c, tmp_path)
    c.post("/api/recordings/r1/run")
    r = wait_for(c, "r1", lambda r: r["state"] == "mapping_wait")
    assert steps(r)[(0, "join")]["message"] == "이미 있음" and (("r1", 0, "join") not in calls)


def test_offset_and_helpers(env):
    tmp_path, _ = env
    db = DB(tmp_path / "web")
    db.add_recording("a", None, "2026-12-03")
    for cam in (1, 2):
        db.link_video("a", cam, 1, __import__("pathlib").Path(video_file(tmp_path, f"x_cam{cam}_sync.mp4")))
    d = tmp_path / "matches" / "a"
    d.mkdir(parents=True)
    (d / "sync.json").write_text(json.dumps({"offset_a_minus_b_s": 147.06, "output_a_minus_b_s": -0.0108}))
    assert S.offset(db, "a") == pytest.approx(-0.0108)                  # start-aligned copies: what the cut left
    db.add_recording("b", None, None, calib_dir=str(d))
    for cam in (1, 2):
        db.link_video("b", cam, 1, __import__("pathlib").Path(video_file(tmp_path, f"orig{cam}.mp4")))
    assert S.offset(db, "b") == pytest.approx(147.06)                   # the originals: the whole difference
    db.update_recording("b", offset_s=140.266)
    assert S.offset(db, "b") == pytest.approx(140.266)
    assert S.clips(250, 600) == ["240-120", "360-120", "480-120"]
    assert S.dependents("ball_path") == ["games", "games_ok", "people", "link", "bundle"]
    g = db.set_games("a", [{"start_s": 0, "end_s": 100}, {"start_s": 200, "end_s": 300}], confirmed=False, source="ball")
    g = db.set_games("a", [{"start_s": 150, "end_s": 190}, {"start_s": 210, "end_s": 290}], confirmed=True, source="person")
    assert [(x["n"], x["start_s"]) for x in g] == [(3, 150), (2, 210)]   # the second keeps its number


def test_browser_copy_keeps_frame_times(env, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    tmp_path, _ = env
    db = DB(tmp_path / "web")
    db.add_recording("v", None, None)
    for cam in (1, 2):
        p = tmp_path / "src" / f"v{cam}.mp4"
        p.parent.mkdir(parents=True, exist_ok=True)
        w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
        for i in range(20):
            w.write(np.full((240, 320, 3), i * 10, np.uint8))
        w.release()
        db.link_video("v", cam, 1, p)
    ctx = S.Ctx(db, "v", 0, "view", tmp_path / "view.log")
    try:
        out = S.run_view(ctx)
    except RuntimeError as e:                                              # no ffmpeg with libx264 here
        pytest.skip(str(e))
    from futsal.ball.run import frame_times
    a, b = frame_times(str(tmp_path / "src" / "v1.mp4")), frame_times(out["cam1"])
    assert len(a) == len(b) == 20 and np.abs(a - b).max() < 1e-3
    assert S.done_view(ctx) == out


def test_run_cancels_a_silent_program(tmp_path):
    import sys
    import threading
    flag = {"stop": False}
    ctx = S.Ctx(None, "x", 0, "t", tmp_path / "t.log", cancel=lambda: flag["stop"])
    threading.Timer(0.3, lambda: flag.update(stop=True)).start()
    t0 = time.time()
    with pytest.raises(S.Cancelled):
        S.run(ctx, [sys.executable, "-c", "import time; time.sleep(30)"])     # prints nothing
    assert time.time() - t0 < 5
    seen = []
    ctx = S.Ctx(None, "x", 0, "t", tmp_path / "t.log", progress=lambda p, m: seen.append(p))
    code = S.run(ctx, [sys.executable, "-c", "import sys; print('3 of 4'); print('k=1'); sys.exit(1)"], ok=(0, 1),
                 parse=lambda line: -1.0 if line.startswith("k=") else None)
    assert code == 1 and seen == [0.75] and "k=1" not in [x for x in (tmp_path / "t.log").read_text().splitlines() if not x.startswith("$")]
    with pytest.raises(RuntimeError, match="종료 코드 1"):
        S.run(ctx, [sys.executable, "-c", "import sys; sys.exit(1)"])


def game_results(db, tmp_path, rid="g1"):
    """A recording with one game (10-90 s on cam1's clock, cam2 = cam1 - 5 s) and a linker's and ball path's
    output: person 2 is seen 10-50 s and person 3 from 50 s at the same spot (one person, two numbers); person 4
    stands elsewhere while 1 runs (two people); the ball has no place from 45 to 75 s on cam1's clock."""
    db.add_recording(rid, None, "2026-12-03")
    db.update_recording(rid, offset_s=5.0)
    for cam in (1, 2):
        db.link_video(rid, cam, 1, __import__("pathlib").Path(video_file(tmp_path, f"{rid}_{cam}.mp4")))
    db.set_games(rid, [{"start_s": 10, "end_s": 90}], confirmed=True, source="person")
    folder = db.rec_dir(rid)
    (folder / "ball").mkdir(parents=True)
    t2 = np.arange(0, 100, 1 / 30)
    xyz = np.c_[np.linspace(0, 40, len(t2)), np.full(len(t2), 10.0), np.zeros(len(t2))]
    xyz[(t2 + 5 > 45) & (t2 + 5 < 75)] = np.nan
    box = np.tile([100.0, 100, 110, 110, 0.9], (len(t2), 1))
    np.savez(folder / "ball" / "path.npz", frame=np.arange(len(t2)), t=t2, xyz=xyz, how=np.zeros(len(t2), int),
             box1=box, box2=box, shift=np.float64(5.0))
    n = 800                                                # 10 a second from 10 s
    t = 10 + np.arange(n) / 10
    none = [None] * n
    x1 = (5 + 10 * np.sin(t / 10)).round(2).tolist()
    x2 = [20.0 if v < 50 else None for v in t]
    x3 = [20.1 if v >= 50 else None for v in t]
    players = [{"id": 1, "x": x1, "y": [5.0] * n}, {"id": 2, "x": x2, "y": [10.0 if v < 50 else None for v in t]},
               {"id": 3, "x": x3, "y": [10.0 if v >= 50 else None for v in t]}, {"id": 4, "x": [30.0] * n, "y": [15.0] * n}]
    for p in players:
        p.update(team="?", name=f"사람 {p['id']}", stats={})
    d = folder / "games" / "1" / "people"
    d.mkdir(parents=True)
    (d / "tracks.json").write_text(json.dumps({"version": 1, "court": {"length": 40.0, "width": 20.0}, "fps": 10.0,
                                               "start": 10.0, "n_frames": n, "players": players}))
    ks = np.arange(n)
    who = np.where(t < 50, 2, 3)
    kp = np.zeros((n, 23, 3), np.float32)
    kp[:, :, 0], kp[:, :, 1], kp[:, :, 2] = 500, 300, 0.9
    np.savez(d / "joints.npz", people=np.array([1, 2, 3, 4]), start=np.float64(10.0), rate=np.float64(10.0),
             cam1_person=who, cam1_k=ks, cam1_t=t, cam1_kp=kp, cam1_vis=np.ones((n, 23), np.int8),
             cam2_person=who, cam2_k=ks, cam2_t=t - 5.0, cam2_kp=kp, cam2_vis=np.ones((n, 23), np.int8))
    del none


def test_game_bundle_review_and_edits(env):
    from service.web import bundle
    tmp_path, make = env
    c = make()
    db = c.app.state.db
    game_results(db, tmp_path)
    out = bundle.build(S.Ctx(db, "g1", 1, "bundle", tmp_path / "b.log"))
    assert set(out) == {"manifest", "people", "ball", "stats", "issues"}
    stats = json.loads((db.rec_dir("g1") / "games" / "1" / "stats.json").read_text())
    assert stats["ball"]["placed"] == pytest.approx(50 / 80, abs=0.03)
    B = "/api/recordings/g1/games/1"
    r = c.get(B + "/review").json()
    assert [p["id"] for p in r["people"]] == [1, 2, 3, 4] and r["offset"] == 5.0
    tl = c.get(B + "/timeline").json()
    assert [i["kind"] for i in tl["issues"]] == ["ball_gap"] and tl["issues"][0]["t0"] == pytest.approx(45, abs=1.5)
    assert tl["people"]["2"] == [[10.0, 50.0]] and tl["ball"][0][0] == 10.0
    w = c.get(B + "/data", params={"from": 20, "to": 30}).json()
    assert len(w["people"]["x"][0]) == 100 and len(w["ball"]["t"]) == 300
    assert w["joints"]["cam1"]["t"][0] == pytest.approx(20.0) and w["joints"]["cam2"]["t"][0] == pytest.approx(20.0)
    assert set(w["joints"]["cam1"]["person"]) == {2} and len(w["joints"]["cam1"]["kp"][0]) == 46
    assert c.get(B + "/data", params={"from": 30, "to": 20}).status_code == 400

    bad = c.post(B + "/edits", json={"kind": "merge", "payload": {"a": 1, "b": 4}})
    assert bad.status_code == 409 and "같은 시각에" in bad.json()["detail"]
    r = c.post(B + "/edits", json={"kind": "merge", "payload": {"a": 2, "b": 3}}, headers={"X-Author": "a"}).json()
    assert [p["id"] for p in r["people"]] == [1, 2, 4] and r["edits"][0]["author"] == "a"
    assert c.get(B + "/timeline").json()["people"]["2"] == [[10.0, 90.0]]
    w = c.get(B + "/data", params={"from": 55, "to": 60}).json()
    assert set(w["joints"]["cam1"]["person"]) == {2}                       # the joints follow the merge
    r = c.post(B + "/edits", json={"kind": "split", "payload": {"person": 1, "t": 50}}).json()
    new = [p["id"] for p in r["people"] if p["new"]]
    assert len(new) == 1 and new[0] > 10000
    r = c.post(B + "/edits", json={"kind": "swap", "payload": {"a": 2, "b": 4, "t": 60}}).json()
    w = c.get(B + "/data", params={"from": 70, "to": 71}).json()
    ids = w["people"]["ids"]
    assert w["people"]["x"][ids.index(2)][0] == 30.0 and w["people"]["x"][ids.index(4)][0] == pytest.approx(20.1)
    r = c.delete(B + "/edits/last").json()
    assert len(r["edits"]) == 2
    w = c.get(B + "/data", params={"from": 70, "to": 71}).json()
    assert w["people"]["x"][w["people"]["ids"].index(4)][0] == 30.0      # the swap undone
    r = c.post(B + "/edits", json={"kind": "ball", "payload": {"t0": 20, "t1": 30}}).json()
    assert c.get(B + "/data", params={"from": 20, "to": 30}).json()["ball"]["t"] == []
    pid = c.post("/api/players", json={"name": "김선수"}).json()["id"]
    r = c.put(B + "/people/2", json={"player_id": pid, "team": "A"}).json()
    p2 = next(p for p in r["people"] if p["id"] == 2)
    assert p2["player_id"] == pid and p2["team"] == "A"
    assert c.put(B + "/people/99", json={"team": "A"}).status_code == 404
    assert c.post(B + "/reviewed", json={"reviewed": True}).json()["game"]["reviewed"] is True
    assert c.get("/api/recordings/g1/games/2/review").status_code == 404
