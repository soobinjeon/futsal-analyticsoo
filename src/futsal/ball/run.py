"""The ball chain on one camera's whole video, once per video, for trackview --ball-model.

detect.detect_video at imgsz 1280 and 1920 (stride: about 30 frames a second) -> merge.merge -> static.filter_static
(cam2 only) -> kalman.track_ball (차재혁's futsal/ball/ scripts, now functions). Every step writes a CSV; they stay
in <out>/ball_<cam>/ as a cache (the detection takes about 2 hours per match on an RTX 5060), and only the final track
goes on to futsal.ball.pitch, which puts the ball into tracks.json.

The detection's times are frame index / CAP_PROP_FPS. A phone video with a variable frame rate (11/3 cam1: up to 4.6 s by the
end) is off by that much, so the track is re-timed with each frame's own timestamp (the clock the players and
HOGEUN's calibration use): Ultralytics' vid_stride s keeps frame i * s + s - 1 for result i."""
from __future__ import annotations

import csv
import hashlib
import inspect
import json
import os
from pathlib import Path

import cv2
import numpy as np

from futsal.ball import detect, kalman, merge, static
from futsal.calib import nearfar

STEPS = (detect, merge, static, kalman)          # their source is part of the cache key
RETIME = "result i is frame i * stride"          # what retime takes a result for: a cache without it is re-timed


def stride_for(fps: float) -> int:
    """About 30 frames a second, as in his README (60 fps -> 2, 30 fps -> 1)."""
    return max(1, int(round(fps / 30.0)))


def frame_times(video: str) -> np.ndarray:
    """Every frame's own timestamp in seconds (what detect/person.py reads per frame)."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {video}")
    out = []
    while cap.grab():
        out.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    cap.release()
    return np.array(out, float)


def retime(t: np.ndarray, fps: float, stride: int, pts: np.ndarray) -> np.ndarray:
    """His t = i * stride / fps (offset 0) -> the timestamp of the frame Ultralytics read for result i: with
    vid_stride it reads the frames 0, stride, 2 * stride, ... (tests/test_ball_run.py asks the installed loader)."""
    i = np.round(np.asarray(t, float) * fps / stride).astype(int)
    f = np.clip(i * stride, 0, len(pts) - 1)
    return pts[f]


def ball_track_csv(video: str, cam: str, model: str, out_dir: str) -> str:
    """The chain for one camera's whole video, cached in <out_dir>/ball_<cam>/; returns the re-timed track CSV."""
    video, model = os.path.abspath(video), os.path.abspath(model)
    folder = Path(out_dir).resolve() / f"ball_{cam}"
    folder.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    stride = stride_for(fps)
    code = "".join(inspect.getsource(m) for m in STEPS).encode("utf-8")
    want = {"video": nearfar.file_name(video), "video_bytes": os.path.getsize(video), "model": nearfar.file_name(model),
            "model_sha1": hashlib.sha1(Path(model).read_bytes()).hexdigest(),          # a retrained best.pt has the same size
            "code_sha1": hashlib.sha1(code).hexdigest(), "stride": stride, "filter_static": cam == "cam2", "retime": RETIME}
    final, meta_path, track = folder / "track_pts.csv", folder / "meta.json", folder / "track.csv"
    have = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    if final.exists() and have == want:
        print(f"  {cam}: 저장된 공 추적 결과 사용 ({final})")
        return str(final)
    if track.exists() and have is not None and {**have, "retime": RETIME} == want:
        print(f"  {cam}: 저장된 공 추적 결과의 시각만 다시 맞춤 ({track})")
    else:
        raw = {}
        for imgsz in (1280, 1920):
            raw[imgsz] = folder / f"raw_{imgsz}.csv"
            print(f"  {cam}: 공 검출 (futsal.ball.detect, imgsz {imgsz}, 영상 전체)...", flush=True)
            detect.detect_video(video, str(raw[imgsz]), 0.0, stride, imgsz, model)
        merged = folder / "merged.csv"
        merge.merge(str(raw[1280]), str(raw[1920]), str(merged))
        if want["filter_static"]:
            static.filter_static(str(merged), str(folder / "merged_ns.csv"))
            merged = folder / "merged_ns.csv"
        kalman.track_ball(str(merged), str(track))
    with open(track, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if rows:
        t = retime(np.array([float(r["t"]) for r in rows]), fps, stride, frame_times(video))
        for r, tt in zip(rows, t):
            r["t"] = f"{tt:.4f}"
    with open(final, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["t", "status", "x1", "y1", "x2", "y2", "conf", "track_id"])
        w.writeheader()
        w.writerows(rows)
    meta_path.write_text(json.dumps(want, ensure_ascii=False), encoding="utf-8")
    return str(final)
