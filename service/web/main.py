"""The team's web service (docs/service-spec.md): venues, recordings, their processing, and (next) the review.

    uvicorn service.web.main:app --host 127.0.0.1 --port 8200        # then http://127.0.0.1:8200/

(8100 is the monitoring hub's, service.hub.)

On the cluster it runs in the GPU pod beside the data and is reached by port forwarding (docs/service-web.md).
FUTSAL_WEB_LANES (default "cpu,gpu") says which lanes this server runs: "cpu" alone never starts a GPU stage.
Root folder: FUTSAL_WEB, default FUTSAL_DATA/web (web.db, logs/, rec/<recording>/ for the service's own files).
Uploaded videos go to FUTSAL_VIDEOS/<recording>/, the calibration to FUTSAL_MATCHES/<recording>/ as by hand.

The team password: FUTSAL_WEB_PASSWORD, else <root>/password (made at the first start when neither is there;
read it on the server). There are no personal accounts: the page asks for a name to put on corrections
(X-Author header). Pages and scripts are served without the password (they hold no data); every /api/ call
except login and health needs the cookie the login sets, or "Authorization: Bearer <password>" for scripts.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from futsal import paths
from service.web import review
from service.web import stages as S
from service.web.db import DB, ID, KINDS, MODES, USES, root_dir
from service.web.worker import Worker, job_id, parse_job, recording_state

STATIC = Path(__file__).resolve().parent / "static"
VIDEO_NAME = re.compile(r"^[^/\\]{1,160}\.(mp4|mov|MP4|MOV)$")
COOKIE = "futsal_web"
DAYS = 30


# ---- request bodies ----
class Login(BaseModel):
    password: str


class NewVenue(BaseModel):
    id: str | None = Field(None, description="폴더 이름으로 쓸 영문 이름. 없으면 v1, v2, ...")
    name: str
    length: float = Field(40.0, gt=10, lt=60)
    width: float = Field(20.0, gt=5, lt=40)
    lines: str = "standard"
    size_measured: bool = False
    note: str | None = None


class VenuePatch(BaseModel):
    name: str | None = None
    length: float | None = Field(None, gt=10, lt=60)
    width: float | None = Field(None, gt=5, lt=40)
    lines: str | None = None
    size_measured: bool | None = None
    note: str | None = None


class NewRecording(BaseModel):
    id: str = Field(..., description="촬영 이름 (폴더 이름), 예: 1210")
    date: str | None = Field(None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    venue_id: str | None = None
    title: str | None = None
    use: str = "normal"
    mode: str = "stop"


class RecordingPatch(BaseModel):
    title: str | None = None
    date: str | None = Field(None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    venue_id: str | None = None
    use: str | None = None
    mode: str | None = None


class Link(BaseModel):
    path: str = Field(..., description="서버에 이미 있는 영상 파일의 절대 경로")


class MappingPatch(BaseModel):
    offset_s: float | None = Field(None, description="cam1 시각 - cam2 시각 (초). null: sync.json 값으로 되돌림")


class Run(BaseModel):
    mode: str | None = Field(None, description="auto: 끝까지 자동, stop: 확인마다 멈춤")


class Rerun(BaseModel):
    follow: bool = Field(False, description="뒤 단계도 다시 돌림 (아니면 '다시 필요'로 표시만)")


class GameIn(BaseModel):
    n: int | None = None
    name: str | None = None
    kind: str = "game"
    start_s: float = Field(..., ge=0)
    end_s: float = Field(..., gt=0)


class Games(BaseModel):
    games: list[GameIn]
    confirm: bool = Field(True, description="확정: 경기마다 사람 단계가 시작됨")


class NewPlayer(BaseModel):
    name: str = Field(..., min_length=1, max_length=40)
    note: str | None = None


class PlayerPatch(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=40)
    note: str | None = None


class EditIn(BaseModel):
    kind: str = Field(..., description="merge / split / swap / remove / ball (service/web/review.py)")
    payload: dict


class PersonIn(BaseModel):
    player_id: int | None = None
    team: str | None = Field(None, pattern=r"^(A|B|\?)$")
    not_player: bool | None = None


class Reviewed(BaseModel):
    reviewed: bool = True


# ---- the team password ----
def password_of(root: Path, given: str | None) -> str:
    if given:
        return given
    if os.environ.get("FUTSAL_WEB_PASSWORD"):
        return os.environ["FUTSAL_WEB_PASSWORD"]
    p = root / "password"
    if not p.exists():
        p.write_text(secrets.token_urlsafe(9) + "\n", encoding="utf-8")
        p.chmod(0o600)
        print(f"팀 암호를 만들었습니다: {p} (서버에서 읽으십시오)", flush=True)
    return p.read_text(encoding="utf-8").strip()


def secret_of(root: Path) -> bytes:
    p = root / "secret"
    if not p.exists():
        p.write_bytes(secrets.token_bytes(32))
        p.chmod(0o600)
    return p.read_bytes()


def create_app(root: str | Path | None = None, start_worker: bool = True, password: str | None = None,
               stages: dict | None = None, gates: dict | None = None, poll: float = 2.0,
               lanes: tuple | None = None) -> FastAPI:
    root = Path(root) if root else root_dir()
    db = DB(root)
    team_password = password_of(root, password)
    secret = secret_of(root)
    lanes = lanes or tuple(x for x in os.environ.get("FUTSAL_WEB_LANES", "cpu,gpu").split(",") if x)
    worker = Worker(db, stages=stages, gates=gates, poll=poll, lanes=lanes)
    stage_map = worker.stages
    app = FastAPI(title="풋살 분석 웹", version="0.1.0")
    app.add_middleware(GZipMiddleware, minimum_size=2000)
    app.state.db, app.state.worker = db, worker
    if start_worker:
        worker.start()
        app.router.on_shutdown.append(worker.stop)

    def token(issued: int) -> str:
        return f"{issued}.{hmac.new(secret, str(issued).encode(), hashlib.sha256).hexdigest()}"

    def token_ok(t: str | None) -> bool:
        if not t or "." not in t:
            return False
        issued = t.split(".", 1)[0]
        return issued.isdigit() and hmac.compare_digest(t, token(int(issued))) and time.time() - int(issued) < DAYS * 86400

    @app.middleware("http")
    async def auth(request: Request, call_next):
        path = request.url.path
        if path.startswith("/api/") and path not in ("/api/login", "/api/health"):
            bearer = request.headers.get("authorization", "")
            ok = token_ok(request.cookies.get(COOKIE)) or (
                bearer.startswith("Bearer ") and hmac.compare_digest(bearer[7:].encode(), team_password.encode()))
            if not ok:
                return JSONResponse({"detail": "팀 암호로 들어오십시오"}, status_code=401)
        return await call_next(request)

    def author(request: Request) -> str | None:
        a = request.headers.get("x-author")
        return unquote(a)[:40] if a else None

    # ---- lookups ----
    def get_rec(rid: str) -> dict:
        r = db.recording(rid)
        if r is None:
            raise HTTPException(404, "그런 촬영이 없습니다")
        return r

    def get_venue(vid: str) -> dict:
        v = db.venue(vid)
        if v is None:
            raise HTTPException(404, "그런 구장이 없습니다")
        return v

    def check_cam(cam: int) -> None:
        if cam not in (1, 2):
            raise HTTPException(404, "카메라는 1 또는 2")

    def ctx(rid: str, game: int = 0, stage: str = "join") -> S.Ctx:
        return worker.ctx(rid, game, stage)

    def length_s(rid: str) -> float | None:
        p = S.Ctx(db, rid, 0, "join", db.log_path(rid, 0, "join", 0)).pts(1)
        if not p.exists():
            return None
        key = (str(p), p.stat().st_mtime)
        if key not in _lengths:
            import numpy as np
            t = np.load(p)
            _lengths[key] = float(t[-1]) if len(t) else 0.0
        return _lengths[key]
    _lengths: dict = {}

    def step_view(s: dict) -> dict:
        st = stage_map.get(s["stage"])
        out = {k: s[k] for k in ("game", "stage", "status", "progress", "message", "error", "attempt", "queued",
                                 "started", "finished", "worker")}
        out.update(job=job_id(s), label=st.label if st else s["stage"], group=st.group if st else None,
                   device=st.device if st else None)
        if s["status"] == "running" and s["started"]:
            out["elapsed"] = time.time() - s["started"]
        elif s["started"] and s["finished"]:
            out["elapsed"] = s["finished"] - s["started"]
        return out

    def rec_view(r: dict, full: bool = False) -> dict:
        v = db.venue(r["venue_id"]) if r.get("venue_id") else None
        out = {k: r[k] for k in ("id", "title", "date", "venue_id", "use", "mode", "offset_s", "created")}
        out["venue"] = {"id": v["id"], "name": v["name"], "length": v["length"], "width": v["width"]} if v else None
        out["videos"] = {k: [{x: f[x] for x in ("part", "name", "bytes", "complete", "uploaded")} for f in parts]
                         for k, parts in r["videos"].items()}
        out["length_s"] = length_s(r["id"])
        out["games"] = r["games"]
        out.update(recording_state(db, r["id"], stage_map))
        if full:
            out["offset"] = S.offset(db, r["id"])
            out["steps"] = [step_view(s) for s in db.steps(r["id"])]
            out["calib_dir"] = str(ctx(r["id"]).calib_dir())
        return out

    # ---- login ----
    @app.get("/api/health")
    def health():
        return {"ok": True, "worker": bool(worker._threads)}

    @app.post("/api/login")
    def login(body: Login, response: Response):
        if not hmac.compare_digest(body.password.encode(), team_password.encode()):
            time.sleep(1.0)
            raise HTTPException(403, "암호가 맞지 않습니다")
        response.set_cookie(COOKIE, token(int(time.time())), max_age=DAYS * 86400, httponly=True, samesite="strict")
        return {"ok": True}

    @app.post("/api/logout")
    def logout(response: Response):
        response.delete_cookie(COOKIE)
        return {"ok": True}

    @app.get("/api/stages")
    def stage_list():
        return {"groups": S.GROUPS, "stages": [{"key": s.key, "label": s.label, "scope": s.scope, "device": s.device,
                                                "needs": s.needs, "group": s.group} for s in stage_map.values()]}

    @app.get("/api/court")
    def court(size: str = "40x20"):
        from futsal import Court
        try:
            return Court.parse(size).to_json()
        except ValueError as e:
            raise HTTPException(400, str(e))

    # ---- venues ----
    @app.get("/api/venues")
    def venues():
        return db.venues()

    @app.post("/api/venues", status_code=201)
    def new_venue(body: NewVenue):
        vid = body.id or f"v{len(db.venues()) + 1}"
        while body.id is None and db.venue(vid) is not None:
            vid = f"v{int(vid[1:]) + 1}"
        if not ID.match(vid):
            raise HTTPException(400, "id: 영문, 숫자, - _ 로 40자까지")
        if db.venue(vid) is not None:
            raise HTTPException(409, "같은 id의 구장이 있습니다")
        return db.add_venue(vid, body.name, body.length, body.width, body.lines, body.size_measured, body.note)

    @app.get("/api/venues/{vid}")
    def venue(vid: str):
        return get_venue(vid)

    @app.patch("/api/venues/{vid}")
    def patch_venue(vid: str, body: VenuePatch):
        get_venue(vid)
        return db.update_venue(vid, **body.model_dump(exclude_none=True))

    # ---- recordings ----
    @app.get("/api/recordings")
    def recordings():
        return [rec_view(r) for r in db.recordings()]

    @app.post("/api/recordings", status_code=201)
    def new_recording(body: NewRecording):
        if not ID.match(body.id):
            raise HTTPException(400, "id: 영문, 숫자, - _ 로 40자까지 (폴더 이름이 됩니다)")
        if db.recording(body.id) is not None:
            raise HTTPException(409, "같은 이름의 촬영이 있습니다")
        if body.venue_id is not None:
            get_venue(body.venue_id)
        if body.use not in USES or body.mode not in MODES:
            raise HTTPException(400, f"use: {USES}, mode: {MODES}")
        db.add_recording(body.id, body.venue_id, body.date, body.title, body.use, body.mode)
        return rec_view(db.recording(body.id), full=True)

    @app.get("/api/recordings/{rid}")
    def recording(rid: str):
        return rec_view(get_rec(rid), full=True)

    @app.patch("/api/recordings/{rid}")
    def patch_recording(rid: str, body: RecordingPatch):
        get_rec(rid)
        kw = body.model_dump(exclude_none=True)
        if "venue_id" in kw:
            get_venue(kw["venue_id"])
        if kw.get("use", "normal") not in USES or kw.get("mode", "stop") not in MODES:
            raise HTTPException(400, f"use: {USES}, mode: {MODES}")
        db.update_recording(rid, **kw)
        return rec_view(get_rec(rid), full=True)

    @app.delete("/api/recordings/{rid}")
    def delete_recording(rid: str):
        """The recording's rows and the service's own files go; uploaded videos and the calibration stay."""
        get_rec(rid)
        if any(s["status"] == "running" for s in db.steps(rid)):
            raise HTTPException(409, "돌고 있는 단계가 있습니다. 먼저 멈추십시오")
        worker.cancel_recording(rid)
        db.delete_recording(rid)
        shutil.rmtree(db.rec_dir(rid), ignore_errors=True)
        return {"deleted": rid, "kept": [str(paths.videos() / rid), str(paths.matches() / rid)]}

    # ---- videos ----
    def check_part(rid: str, cam: int, part: int) -> dict:
        r = get_rec(rid)
        check_cam(cam)
        if not 1 <= part <= 20:
            raise HTTPException(404, "파일 번호는 1부터 20까지")
        if db.steps(rid) and any(s["status"] in ("done", "running") for s in db.steps(rid, 0) if s["stage"] == "join"):
            raise HTTPException(409, "처리가 시작된 촬영의 영상은 바꿀 수 없습니다")
        return r

    @app.head("/api/recordings/{rid}/videos/{cam}/{part}")
    def video_offset(rid: str, cam: int, part: int):
        get_rec(rid)
        v = db.video_row(rid, cam, part)
        return Response(headers={"Upload-Offset": str(v["bytes"] if v else 0),
                                 "Upload-Complete": "1" if v and v["complete"] else "0"})

    @app.patch("/api/recordings/{rid}/videos/{cam}/{part}")
    async def video_append(rid: str, cam: int, part: int, request: Request, name: str | None = None):
        check_part(rid, cam, part)
        if name is not None and not VIDEO_NAME.match(name):
            raise HTTPException(400, "name: .mp4 또는 .mov 파일 이름")
        offset = int(request.headers.get("Upload-Offset", "0"))
        try:
            received = db.append_video(rid, cam, part, paths.videos() / rid, name, offset, await request.body())
        except ValueError as e:
            raise HTTPException(409, str(e))
        return Response(status_code=204, headers={"Upload-Offset": str(received)})

    @app.post("/api/recordings/{rid}/videos/{cam}/{part}/complete")
    def video_complete(rid: str, cam: int, part: int):
        check_part(rid, cam, part)
        v = db.video_row(rid, cam, part)
        if not v or v["bytes"] == 0:
            raise HTTPException(409, "올라온 것이 없습니다")
        db.complete_video(rid, cam, part)
        return db.videos(rid)

    @app.post("/api/recordings/{rid}/videos/{cam}/{part}/link")
    def video_link(rid: str, cam: int, part: int, body: Link):
        check_part(rid, cam, part)
        p = Path(body.path).expanduser()
        if not p.is_absolute() or not p.is_file() or not VIDEO_NAME.match(p.name):
            raise HTTPException(400, "path: 서버에 있는 .mp4 / .mov 파일의 절대 경로")
        v = db.video_row(rid, cam, part)
        if v and v["uploaded"]:
            raise HTTPException(409, "이 자리에는 올린 파일이 있습니다")
        db.link_video(rid, cam, part, p.resolve())
        return db.videos(rid)

    @app.delete("/api/recordings/{rid}/videos/{cam}/{part}")
    def video_remove(rid: str, cam: int, part: int):
        check_part(rid, cam, part)
        v = db.remove_video(rid, cam, part)
        if v is None:
            raise HTTPException(404, "그 파일이 없습니다")
        if v["uploaded"]:
            Path(v["path"]).unlink(missing_ok=True)
        return db.videos(rid)

    @app.get("/api/recordings/{rid}/view/{cam}")
    def view_video(rid: str, cam: int):
        """The browser copy (H.264 720p, the original's timestamps); Range requests for seeking."""
        get_rec(rid)
        check_cam(cam)
        p = db.rec_dir(rid) / "view" / f"cam{cam}.mp4"
        if not p.exists():
            raise HTTPException(404, "보기용 영상이 아직 없습니다")
        return FileResponse(p, media_type="video/mp4")

    @app.get("/api/recordings/{rid}/frame/{cam}")
    def frame(rid: str, cam: int, t: float = 1.0, w: int = 640):
        """A JPEG still at t seconds of the camera's own clock (from the browser copy when there is one)."""
        import cv2
        get_rec(rid)
        check_cam(cam)
        p = db.rec_dir(rid) / "view" / f"cam{cam}.mp4"
        if not p.exists():
            files = db.video_files(rid) or {}
            if cam not in files:
                raise HTTPException(404, "영상이 없습니다")
            p = Path(ctx(rid).video(cam))
        cap = cv2.VideoCapture(str(p))
        cap.set(cv2.CAP_PROP_POS_MSEC, max(t, 0.0) * 1000)
        ok, img = cap.read()
        cap.release()
        if not ok:
            raise HTTPException(404, "그 시각의 장면이 없습니다")
        if img.shape[1] > w > 0:
            img = cv2.resize(img, (w, round(img.shape[0] * w / img.shape[1])), interpolation=cv2.INTER_AREA)
        return Response(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes(), media_type="image/jpeg",
                        headers={"Cache-Control": "max-age=3600"})

    # ---- mapping ----
    @app.get("/api/recordings/{rid}/mapping")
    def mapping(rid: str):
        import json
        get_rec(rid)
        d = ctx(rid).calib_dir()
        sync = json.loads((d / "sync.json").read_text(encoding="utf-8")) if (d / "sync.json").exists() else None
        cams = {}
        for c in (1, 2):
            state = "tracked" if (d / f"calib_cam{c}.json").exists() else (
                "candidate" if (d / f"auto_overlay_cam{c}.jpg").exists() else "none")
            cams[f"cam{c}"] = {"state": state, "overlay": (d / f"auto_overlay_cam{c}.jpg").exists()}
        gate = db.step(rid, 0, "mapping_ok")
        return {"offset": S.offset(db, rid), "offset_set": db.recording(rid)["offset_s"] is not None, "sync": sync,
                "cameras": cams, "approved": bool(gate and gate["status"] == "done"),
                "waiting": bool(gate and gate["status"] == "waiting")}

    @app.patch("/api/recordings/{rid}/mapping")
    def patch_mapping(rid: str, body: MappingPatch):
        get_rec(rid)
        db.update_recording(rid, offset_s=body.offset_s)
        worker.stale(rid, 0, "ball_path", "시간 차가 바뀜")      # the first stage that uses the clock difference
        return mapping(rid)

    @app.post("/api/recordings/{rid}/mapping/approve")
    def approve_mapping(rid: str, request: Request):
        get_rec(rid)
        s = db.step(rid, 0, "mapping_ok")
        if s is None or s["status"] not in ("waiting", "queued"):
            raise HTTPException(409, "매핑 확인을 기다리는 촬영이 아닙니다")
        ok, why = worker.ready(s)
        if not ok:
            raise HTTPException(409, why)
        worker.pass_gate(rid, 0, "mapping_ok", "사람이 승인", author(request))
        return mapping(rid)

    @app.get("/api/recordings/{rid}/overlay/{cam}")
    def overlay(rid: str, cam: int):
        get_rec(rid)
        check_cam(cam)
        p = ctx(rid).calib_dir() / f"auto_overlay_cam{cam}.jpg"
        if not p.exists():
            raise HTTPException(404, "겹친 그림이 없습니다")
        return FileResponse(p, media_type="image/jpeg")

    # ---- games ----
    @app.get("/api/recordings/{rid}/games")
    def games(rid: str):
        get_rec(rid)
        out = []
        for g in db.games(rid):
            steps = [step_view(s) for s in db.steps(rid, g["n"])]
            out.append({**g, "steps": steps})
        return out

    @app.put("/api/recordings/{rid}/games")
    def put_games(rid: str, body: Games, request: Request):
        get_rec(rid)
        rows = sorted(body.games, key=lambda g: g.start_s)
        for g in rows:
            if g.kind not in KINDS or g.end_s <= g.start_s:
                raise HTTPException(400, f"kind: {KINDS}, end_s > start_s")
        for a, b in zip(rows, rows[1:]):
            if b.start_s < a.end_s:
                raise HTTPException(400, f"구간이 겹칩니다: {a.start_s:.0f}-{a.end_s:.0f} 와 {b.start_s:.0f}-{b.end_s:.0f}")
        before = {g["n"]: (g["start_s"], g["end_s"], g["kind"]) for g in db.games(rid)}
        new = db.set_games(rid, [g.model_dump() for g in rows], confirmed=body.confirm, source="person")
        for g in new:                                       # a game whose stretch moved: its results are stale
            if g["n"] in before and before[g["n"]] != (g["start_s"], g["end_s"], g["kind"]):
                for s in db.steps(rid, g["n"]):
                    if s["status"] == "done":
                        db.set_step(rid, g["n"], s["stage"], status="stale", message="경기 구간이 바뀜")
        if body.confirm:
            gate = db.step(rid, 0, "games_ok")
            if gate is not None and gate["status"] in ("waiting", "queued") and worker.ready(gate)[0]:
                worker.pass_gate(rid, 0, "games_ok", "사람이 확정", author(request))
            else:
                worker.plan_games(rid)
        return games(rid)

    # ---- one game's review (S6) ----
    _games: dict = {}

    def game_of(rid: str, n: int) -> review.Game:
        get_rec(rid)
        if db.game(rid, n) is None:
            raise HTTPException(404, "그런 경기가 없습니다")
        folder = db.rec_dir(rid) / "games" / str(n)
        m = folder / "manifest.json"
        if not m.exists():
            raise HTTPException(404, "이 경기의 결과 묶음이 아직 없습니다")
        edits = db.edits(rid, n)
        key = (rid, n, m.stat().st_mtime, tuple(e["id"] for e in edits), S.offset(db, rid))
        if _games.get((rid, n), (None,))[0] != key:
            _games[(rid, n)] = (key, review.Game(folder, edits, key[-1]))
        return _games[(rid, n)][1]

    def review_view(rid: str, n: int) -> dict:
        g = game_of(rid, n)
        names = db.people(rid, n)
        return {"recording": rec_view(get_rec(rid)), "game": db.game(rid, n), "manifest": g.manifest, "offset": g.offset,
                "people": g.people(names), "players": db.players(), "edits": db.edits(rid, n),
                "start": float(g.t[0]) if len(g.t) else None, "end": float(g.t[-1]) if len(g.t) else None}

    @app.get("/api/recordings/{rid}/games/{n}/review")
    def game_review(rid: str, n: int):
        return review_view(rid, n)

    @app.get("/api/recordings/{rid}/games/{n}/timeline")
    def game_timeline(rid: str, n: int):
        return game_of(rid, n).timeline()

    @app.get("/api/recordings/{rid}/games/{n}/data")
    def game_data(rid: str, n: int, start: float = Query(..., alias="from"), to: float = 0.0, joints: bool = True):
        if to <= start or to - start > 120:
            raise HTTPException(400, "from < to, 120초까지")
        return game_of(rid, n).window(start, to, joints)

    @app.post("/api/recordings/{rid}/games/{n}/edits")
    def game_edit(rid: str, n: int, body: EditIn, request: Request):
        g = game_of(rid, n)
        why = review.check_edit(g, body.kind, body.payload)
        if why:
            raise HTTPException(409, why)
        db.add_edit(rid, n, body.kind, body.payload, author(request))
        return review_view(rid, n)

    @app.delete("/api/recordings/{rid}/games/{n}/edits/last")
    def game_undo(rid: str, n: int):
        game_of(rid, n)
        if db.undo_edit(rid, n) is None:
            raise HTTPException(409, "되돌릴 것이 없습니다")
        return review_view(rid, n)

    @app.put("/api/recordings/{rid}/games/{n}/people/{person}")
    def game_person(rid: str, n: int, person: int, body: PersonIn):
        g = game_of(rid, n)
        if person not in set(g.ids.tolist()):
            raise HTTPException(404, "그런 사람이 없습니다")
        kw = body.model_dump(exclude_unset=True)
        if kw.get("player_id") is not None and db.one("SELECT 1 FROM players WHERE id=?", (kw["player_id"],)) is None:
            raise HTTPException(404, "그런 선수가 없습니다")
        db.set_person(rid, n, person, **kw)
        return review_view(rid, n)

    @app.post("/api/recordings/{rid}/games/{n}/reviewed")
    def game_reviewed(rid: str, n: int, body: Reviewed):
        game_of(rid, n)
        db.mark_game(rid, n, reviewed=body.reviewed)
        return review_view(rid, n)

    # ---- running ----
    @app.post("/api/recordings/{rid}/run")
    def run(rid: str, body: Run | None = None):
        get_rec(rid)
        mode = body.mode if body else None
        if mode is not None and mode not in MODES:
            raise HTTPException(400, f"mode: {MODES}")
        if db.video_files(rid) is None:
            raise HTTPException(409, "두 카메라의 영상이 다 올라와야 시작할 수 있습니다")
        worker.plan(rid, mode)
        return rec_view(get_rec(rid), full=True)

    @app.post("/api/recordings/{rid}/stop")
    def stop(rid: str):
        get_rec(rid)
        worker.cancel_recording(rid)
        return rec_view(get_rec(rid), full=True)

    @app.get("/api/jobs")
    def jobs(all: bool = False):
        """The queue: running, waiting, queued (in order) and failed steps; all=true adds the finished ones."""
        sql = "SELECT * FROM steps" + ("" if all else " WHERE status IN ('running','queued','waiting','failed')")
        rows = [db._step(r) for r in db.q(sql)]
        rank = {"running": 0, "waiting": 1, "queued": 2, "failed": 3}
        rows.sort(key=lambda s: (rank.get(s["status"], 4), s["queued"] or 0))
        return [{**step_view(s), "recording_id": s["recording_id"]} for s in rows]

    def get_job(job: str) -> tuple[str, int, str, dict]:
        try:
            rid, game, stage = parse_job(job)
        except ValueError:
            raise HTTPException(404, "작업 이름: <촬영>:<경기>:<단계>")
        s = db.step(rid, game, stage)
        if s is None:
            raise HTTPException(404, "그런 작업이 없습니다")
        return rid, game, stage, s

    @app.get("/api/jobs/{job}")
    def job(job: str, tail: int = 60):
        rid, game, stage, s = get_job(job)
        p = db.log_path(rid, game, stage, s["attempt"])
        out = {**step_view(s), "recording_id": rid, "outputs": s["outputs"]}
        out["log"] = p.read_text(encoding="utf-8", errors="replace").splitlines()[-tail:] if p.exists() else []
        return out

    @app.get("/api/jobs/{job}/log", response_class=PlainTextResponse)
    def job_log(job: str, attempt: int | None = None):
        rid, game, stage, s = get_job(job)
        p = db.log_path(rid, game, stage, s["attempt"] if attempt is None else attempt)
        if not p.exists():
            raise HTTPException(404, "기록이 없습니다")
        return p.read_text(encoding="utf-8", errors="replace")

    @app.post("/api/jobs/{job}/cancel")
    def job_cancel(job: str):
        rid, game, stage, _ = get_job(job)
        return {"status": worker.cancel(rid, game, stage)}

    @app.post("/api/jobs/{job}/rerun")
    def job_rerun(job: str, body: Rerun | None = None):
        rid, game, stage, _ = get_job(job)
        if stage_map[stage].device == "gate":
            raise HTTPException(400, "확인 단계는 다시 돌리지 않습니다: 그 화면에서 승인하십시오")
        try:
            worker.rerun(rid, game, stage, follow=bool(body and body.follow))
        except ValueError as e:
            raise HTTPException(409, str(e))
        return step_view(db.step(rid, game, stage))

    # ---- players ----
    @app.get("/api/players")
    def players():
        return db.players()

    @app.post("/api/players", status_code=201)
    def new_player(body: NewPlayer):
        return db.add_player(body.name.strip(), body.note)

    @app.patch("/api/players/{pid}")
    def patch_player(pid: int, body: PlayerPatch):
        p = db.update_player(pid, body.name, body.note)
        if p is None:
            raise HTTPException(404, "그런 선수가 없습니다")
        return p

    # ---- system ----
    @app.get("/api/system")
    def system():
        out = {"root": str(root), "lanes": list(worker.lanes), "running": [step_view(s) for s in db.running()]}
        du = shutil.disk_usage(root)
        out["disk"] = {"total": du.total, "free": du.free}
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw,"
                                "temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
            out["gpus"] = [dict(zip(("name", "util", "mem_used", "mem_total", "power", "temp"), [x.strip() for x in line.split(",")]))
                           for line in q.stdout.strip().splitlines()] if q.returncode == 0 else []
        except (OSError, subprocess.TimeoutExpired):
            out["gpus"] = []
        try:
            out["ball_model"] = S.ball_model()
        except Exception as e:  # noqa: BLE001 - shown, not fatal
            out["ball_model"] = f"? ({e})"
        return out

    if STATIC.exists():
        @app.get("/")
        def home():
            return RedirectResponse("/recordings.html")

        app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app


app = create_app() if os.environ.get("FUTSAL_NO_AUTOAPP") != "1" else None
