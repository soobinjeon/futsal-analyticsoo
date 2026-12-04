"""Analysis server (HTTP): the same flow as the command line, for the GPU PC.

    uvicorn service.app.main:app --host 127.0.0.1 --port 8000      # viewer at http://127.0.0.1:8000/viewer/

Flow:
  1. POST /api/matches {"id": "1120", "title": ..., "court": "40x20"}
  2. each camera's video, either
       uploaded:  PATCH /api/matches/{id}/videos/{cam}?name=<file>.mp4  (resumable: HEAD gives Upload-Offset)
                  then POST /api/matches/{id}/videos/{cam}/complete
       or linked: POST /api/matches/{id}/videos/{cam}/link {"path": "/data/videos/1120/Playbook_..._A.mp4"}
                  (a file already on this PC; used where it is)
  3. POST /api/matches/{id}/calibrate {"approve": false}    clock offset + automatic court candidates
     GET  /api/matches/{id}/cameras/{cam}/overlay           check the candidate (red lines on the court lines?)
     POST /api/matches/{id}/calibrate {"approve": true}     track the court over the whole match
  4. POST /api/matches/{id}/analyze {"start": 600, "duration": 180, "ball": true}
  5. GET  /api/matches/{id}                                 status, calibration, runs, jobs
     GET  /api/jobs/{job}                                   a job and the end of its log
     GET  /api/matches/{id}/runs/{run}/{file}               tracks.json, summary.json, events.csv, trackview.mp4
     GET  /api/matches/{id}/tracks                          the newest run's tracks.json (the viewer reads this)

cam is 1 or 2 (cam1 = the phone at the bottom-left corner, see docs/capture-guide.md). There is no login: bind it to
127.0.0.1 or a trusted network only.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import cv2
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from futsal import Court

from service.app import worker as worker_mod
from service.app.store import CAMERAS, MATCH_ID, Store

VIEWER = Path(__file__).resolve().parents[1] / "viewer"     # service/viewer
VIDEO_NAME = re.compile(r"^[^/\\]{1,120}\.(mp4|mov|MP4|MOV)$")
RUN_FILES = {"tracks.json": "application/json", "summary.json": "application/json", "events.csv": "text/csv",
             "trackview.mp4": "video/mp4"}


class NewMatch(BaseModel):
    id: str = Field(..., description="경기 이름 (폴더 이름), 예: 1120")
    title: str | None = None
    court: str = Field("40x20", pattern=r"^\d+(\.\d+)?x\d+(\.\d+)?$", description="length x width in metres")


class Link(BaseModel):
    path: str = Field(..., description="이 PC에 있는 영상 파일의 절대 경로")


class Calibrate(BaseModel):
    approve: bool = Field(False, description="false: 후보만 만듦 (오버레이 확인), true: 경기 전체 추적")
    force: bool = Field(False, description="이미 있는 보정을 다시 만듦")
    offset: float | None = Field(None, description="두 카메라 시간 차를 직접 (cam1 시각 = cam2 시각 + offset). 없으면 소리로 잼")


class Analyze(BaseModel):
    start: float = Field(..., ge=0, description="cam1 영상 기준 시작 초")
    duration: float = Field(..., gt=0, le=4 * 3600)
    ball: bool = Field(False, description="공도 찾기 (영상 전체를 검출해서 오래 걸림)")
    video: bool = Field(True, description="확인 영상 trackview.mp4 만들기")
    ids: str = Field("v2", pattern=r"^(v2|v2gta|appearance|motion)$")


def create_app(data_dir: str | None = None, start_worker: bool = True) -> FastAPI:
    store = Store(data_dir)
    app = FastAPI(title="Futsal analysis server", version="0.2.0")
    app.state.store = store
    app.state.worker = None
    if start_worker:
        app.state.worker = worker_mod.Worker(store)
        app.state.worker.start()

    def kick():
        if app.state.worker:
            app.state.worker.wake.set()

    def get_match(mid: str) -> dict:
        m = store.match(mid)
        if m is None:
            raise HTTPException(404, "match not found")
        return m

    def check_cam(cam: int) -> None:
        if cam not in CAMERAS:
            raise HTTPException(400, "camera must be 1 or 2")

    def enqueue(mid: str, kind: str, payload: dict) -> dict:
        busy = store.active_job(mid)
        if busy:
            raise HTTPException(409, f"job {busy['id']} ({busy['kind']}) is still {busy['status']}")
        job = store.enqueue(mid, kind, payload)
        kick()
        return job

    @app.get("/api/health")
    def health():
        return {"ok": True}

    @app.get("/api/court")
    def court(size: str = "40x20"):
        return Court.parse(size).to_json()

    @app.post("/api/matches", status_code=201)
    def new_match(body: NewMatch):
        if not MATCH_ID.match(body.id):
            raise HTTPException(400, "id: letters, digits, - and _ only (a folder name), up to 40")
        if store.match(body.id):
            raise HTTPException(409, "match exists")
        return store.create_match(body.id, body.court, body.title)

    @app.get("/api/matches")
    def list_matches():
        return store.matches()

    @app.get("/api/matches/{mid}")
    def match(mid: str):
        m = get_match(mid)
        m["jobs"] = store.jobs(mid)
        return m

    # ---- videos ----
    @app.head("/api/matches/{mid}/videos/{cam}")
    def video_offset(mid: str, cam: int):
        get_match(mid); check_cam(cam)
        v = store.match(mid)["videos"].get(f"cam{cam}")
        return Response(headers={"Upload-Offset": str(v["bytes"] if v else 0),
                                 "Upload-Complete": "1" if v and v["complete"] else "0"})

    @app.patch("/api/matches/{mid}/videos/{cam}")
    async def video_append(mid: str, cam: int, request: Request, name: str | None = None):
        get_match(mid); check_cam(cam)
        if name is not None and not VIDEO_NAME.match(name):
            raise HTTPException(400, "name: a .mp4 or .mov file name")
        offset = int(request.headers.get("Upload-Offset", "0"))
        try:
            received = store.append(mid, cam, name, offset, await request.body())
        except ValueError as e:
            raise HTTPException(409, str(e))
        return Response(status_code=204, headers={"Upload-Offset": str(received)})

    @app.post("/api/matches/{mid}/videos/{cam}/complete")
    def video_complete(mid: str, cam: int):
        m = get_match(mid); check_cam(cam)
        v = m["videos"].get(f"cam{cam}")
        if not v or v["bytes"] == 0:
            raise HTTPException(409, "nothing uploaded for this camera")
        store.complete_video(mid, cam)
        return store.match(mid)["videos"][f"cam{cam}"]

    @app.post("/api/matches/{mid}/videos/{cam}/link")
    def video_link(mid: str, cam: int, body: Link):
        m = get_match(mid); check_cam(cam)
        path = Path(body.path).expanduser()
        if not path.is_absolute() or not path.is_file() or not VIDEO_NAME.match(path.name):
            raise HTTPException(400, "path: an existing .mp4 or .mov file, absolute path")
        if m["videos"].get(f"cam{cam}", {}).get("uploaded"):
            raise HTTPException(409, "this camera already has an uploaded file")
        store.link_video(mid, cam, path.resolve())
        return store.match(mid)["videos"][f"cam{cam}"]

    @app.get("/api/matches/{mid}/videos/{cam}/frame")
    def frame(mid: str, cam: int, t: float = 1.0):
        """A JPEG still of the camera's video at t seconds."""
        get_match(mid); check_cam(cam)
        path = store.video_path(mid, cam)
        if path is None:
            raise HTTPException(404, "no video for this camera")
        cap = cv2.VideoCapture(str(path))
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, img = cap.read()
        cap.release()
        if not ok:
            raise HTTPException(404, "no frame at that time")
        return Response(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(), media_type="image/jpeg")

    # ---- calibration ----
    @app.post("/api/matches/{mid}/calibrate", status_code=202)
    def calibrate(mid: str, body: Calibrate | None = None):
        m = get_match(mid)
        body = body or Calibrate()
        if store.video_files(mid) is None:
            raise HTTPException(409, "both cameras' videos are needed first")
        done = [c for c, s in m["calibration"]["cameras"].items() if s == "tracked"]
        if done and not body.force:                       # auto_match refuses this too; say so before queueing
            raise HTTPException(409, f"{', '.join(done)} already calibrated for the whole match: force to redo it")
        return enqueue(mid, "calibrate", body.model_dump())

    @app.get("/api/matches/{mid}/cameras/{cam}/overlay")
    def overlay(mid: str, cam: int):
        """The automatic court candidate drawn on the camera picture (check before approving)."""
        get_match(mid); check_cam(cam)
        p = store.calib_dir(mid) / f"auto_overlay_cam{cam}.jpg"
        if not p.exists():
            raise HTTPException(404, "no candidate yet: POST calibrate first")
        return FileResponse(p, media_type="image/jpeg")

    # ---- analysis ----
    @app.post("/api/matches/{mid}/analyze", status_code=202)
    def analyze(mid: str, body: Analyze):
        m = get_match(mid)
        if store.video_files(mid) is None:
            raise HTTPException(409, "both cameras' videos are needed first")
        if not m["calibration"]["ready"]:
            raise HTTPException(409, "calibrate the match first (both cameras)")
        return enqueue(mid, "analyze", body.model_dump())

    @app.get("/api/matches/{mid}/runs/{run}/{name}")
    def run_file(mid: str, run: str, name: str):
        get_match(mid)
        if name not in RUN_FILES or not re.match(r"^\w[\w.-]*$", run):
            raise HTTPException(404, "unknown file")
        p = store.runs_dir(mid) / run / name
        if not p.exists():
            raise HTTPException(404, "not there")
        return FileResponse(p, media_type=RUN_FILES[name])

    @app.get("/api/matches/{mid}/tracks")
    def tracks(mid: str):
        m = get_match(mid)
        if not m["runs"]:
            raise HTTPException(404, "not analysed yet")
        return FileResponse(store.runs_dir(mid) / m["runs"][0]["id"] / "tracks.json", media_type="application/json")

    # ---- jobs ----
    @app.get("/api/jobs/{job_id}")
    def job(job_id: int, tail: int = 40):
        j = store.job(job_id)
        if j is None:
            raise HTTPException(404, "job not found")
        p = store.log_path(job_id)
        j["log"] = p.read_text(encoding="utf-8").splitlines()[-tail:] if p.exists() else []
        return j

    @app.get("/api/jobs/{job_id}/log", response_class=PlainTextResponse)
    def job_log(job_id: int):
        p = store.log_path(job_id)
        if not p.exists():
            raise HTTPException(404, "no log")
        return p.read_text(encoding="utf-8")

    @app.post("/api/demo", status_code=201)
    def demo(court: str = "40x20", seconds: float = 300, seed: int = 0):
        """A match filled with simulated tracks, so the viewer can be developed without footage."""
        from futsal.sim import layout, observe, scenario
        c = Court.parse(court)
        n = len([m for m in store.matches() if m["id"].startswith("demo")])
        mid = f"demo{n + 1}"
        store.create_match(mid, court, f"데모 경기 (시뮬레이션 {seconds:g}초)")
        truth = scenario.synthetic_match(c, seconds, seed=seed)
        est, _ = observe.run(truth, layout.diagonal(c, 5), layout.HFOV_AVERAGE, seed=seed)
        est.compute_stats()
        out = store.runs_dir(mid) / "sim"
        out.mkdir(parents=True, exist_ok=True)
        est.dump(str(out / "tracks.json"))
        return store.match(mid)

    if VIEWER.exists():
        app.mount("/viewer", StaticFiles(directory=VIEWER, html=True), name="viewer")

        @app.get("/")
        def root():
            return RedirectResponse("/viewer/")

    return app


app = create_app() if os.environ.get("FUTSAL_NO_AUTOAPP") != "1" else None
