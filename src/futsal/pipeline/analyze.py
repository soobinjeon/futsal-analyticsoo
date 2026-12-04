"""Match analysis: two camera videos -> player tracks (+ ball) on the pitch -> tracks.json, summary.json, events.csv
and the check video.

  python -m futsal.pipeline.analyze --video cam1.mp4 cam2.mp4 --start 600 --duration 180 [--ball-model ball]

Steps:
  detection     person detector (futsal.detect.person, configs/models.toml "person": YOLO26x COCO), --rate frames a
                second, conf 0.1 for the v2 trackers; cached per camera in the run folder (det_cam<N>.json)
  ReID          an OSNet embedding per box (futsal.detect.reid), needed by --ids v2 / v2gta
  calibration   the match's calibration in data/matches/<match>/ found by the video's name (futsal.pipeline.match):
                HOGEUN's whole-match timeline calib_cam<N>.json on the video's own clock, else a single-frame one
  clocks        offsets from the match's sync.json (0 for the start-aligned copies), or --offset; windows of 15 min
                or more re-measure the two phones' clock drift from player positions
  tracking      tracker v2 (futsal.track.run.build_tracks): per-camera tracklets -> cross-camera pairs -> 5+1 slots
                per team. --ids v2gta: the same tracklets linked without a roster (short windows only)
  ball          --ball-model: the ball chain once per whole video (futsal.ball.run, cached in the run folder); or
                --ball: track CSVs made elsewhere. Mapped with the players' calibration and clocks (futsal.ball.pitch)

Results (--out, default FUTSAL_RUNS/<match>/<start>-<duration>):
  tracks.json    per-player positions (and the ball), the format of futsal.analytics.tracks; service/viewer plays it
  summary.json   per-player distance, speed and time seen; models, calibration files and offsets used; the inputs
                 (so python -m futsal.viz.trackview <run folder> can render the check video again)
  events.csv     IDs that start or end mid-pitch (likely ID changes, futsal.analytics.events)
  trackview.mp4  the check video (futsal.viz.trackview; --no-video skips it)

--start is seconds on cam1's clock; --offset: cam1 time = that camera's time + offset (python -m futsal.sync).
Tracking methods (--ids): v2 (default; one ID per player for longest over a whole match, ReID needed), v2gta (no
roster, fewest swaps in short windows, ReID needed), appearance (old; used when ReID is unavailable), motion (oldest).
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass

import cv2
import numpy as np

from futsal import models
from futsal.analytics.events import find_events, fmt_time, write_events_csv
from futsal.ball import run as ball_run
from futsal.ball.pitch import ball_track, clock_shift, read_track
from futsal.calib import nearfar
from futsal.detect import person as detect
from futsal.geometry.court import Court
from futsal.pipeline.match import (calibration_record, default_out, load_team_calibration, rel, sync_offsets,
                                   team_calib_dir)
from futsal.track.align import corrected_sync
from futsal.track.run import IDS, LINKERS, build_tracks
from futsal.viz.trackview import render


class InputError(ValueError):
    """Inputs that cannot work, said before any detection runs."""


@dataclass
class Options:
    model: str = "person"              # person detector: configs/models.toml name or file
    imgsz: int = 1280
    conf: float | None = None          # None: 0.1 for v2 / v2gta, 0.3 otherwise
    rate: float = 10.0                 # frames a second for detection and tracking
    ids: str = "v2"                    # tracking method (IDS)
    reid: bool = True                  # False: skip ReID, track with "appearance"
    court: str = "40x20"
    team_calib: str | None = None      # calibration folder for every camera (default: the video's match folder)
    offsets: list[float] | None = None  # per video, cam1 time = camera time + offset (default: the match's sync.json)
    drifts: list[float] | None = None
    auto_moves: bool = False           # find camera knocks (futsal.calib.camshift) for single-frame calibrations
    ball_model: str | None = None      # run the ball chain with this model (name or file)
    ball_csvs: list[str] | None = None  # or: ball track CSVs per camera ("-" for none)
    ball_videos: list[str] | None = None  # the videos those CSVs were made from
    video: bool = True                 # render trackview.mp4


def frame_size(path: str) -> tuple[int, int]:
    cap = cv2.VideoCapture(path)
    wh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return wh


def run(videos: dict[str, str], cals: dict, offsets: dict[str, tuple[float, float]], start: float, duration: float,
        out_dir: str, detector_factory, court: Court, rate_hz: float = 10.0, fps_out: float = 10.0,
        det_tag: str = "", embedder=None, ids: str = "v2", video: bool = True, summary: dict | None = None,
        ball: dict[str, str] | None = None, ball_videos: dict[str, str] | None = None, log=print) -> dict:
    """Detect (cached per camera), track with build_tracks(ids=...), write tracks.json / events.csv / summary.json and,
    with `video`, trackview.mp4. `detector_factory(cam)` gives the camera's detector (detect.yolo_detector), run on the
    frames at `rate_hz`. `embedder` (futsal.detect.reid.reid_embedder) adds a ReID embedding to every kept box, which
    ids="v2" / "v2gta" need; without it they fall back to "appearance". The detection cache key is `det_tag` plus
    whether ReID was computed. `summary` (optional) goes into summary.json next to the run's own numbers (per-player
    distance, speed, time seen). `ball` {camera: ball track CSV} (made from `ball_videos` {camera: video}, default the
    camera's own video) adds the ball."""
    os.makedirs(out_dir, exist_ok=True)
    tag = det_tag + ("+reid" if embedder is not None else "")
    dets = {}
    for cam, path in videos.items():
        off, drift = offsets.get(cam, (0.0, 0.0))
        s_cam = (start - off) / (1 + drift)
        cache = os.path.join(out_dir, f"det_{cam}.json")
        want = {"video": nearfar.file_name(path), "start": round(s_cam, 3), "duration": duration, "rate": rate_hz, "tag": tag}
        # the file size tells two videos of the same name apart (say camera1.mp4 of two matches);
        # a cache written before it was recorded still counts
        size = os.path.getsize(path) if os.path.isfile(path) else None
        if os.path.exists(cache):
            d, meta = detect.load(cache)
            if all(meta.get(k) == v for k, v in want.items()) and meta.get("video_bytes", size) == size:
                dets[cam] = d
                log(f"  {cam}: 저장된 검출 결과 사용 ({len(d)}개)")
                continue
        log(f"  {cam}: 선수 검출 중 ({fmt_time(s_cam)}부터 {duration:.0f}초)...")
        d, fps, _ = detect.detect_video(path, detector_factory(cam), rate_hz=rate_hz, start_s=max(s_cam, 0.0),
                                        end_s=s_cam + duration, progress=True, embedder=embedder)
        detect.save(d, cache, **want, video_bytes=size)
        dets[cam] = detect.load(cache)[0]       # what a rerun reads (float16 ReID), so both give the same tracks
    # reference clock for tracking: 0 = window start on cam1's clock
    sync = {cam: {"offset": offsets.get(cam, (0.0, 0.0))[0] - start, "drift": offsets.get(cam, (0.0, 0.0))[1]} for cam in videos}
    info: dict = {}
    extra = {"frame_wh": {cam: frame_size(p) for cam, p in videos.items()}} if ids in LINKERS else {}
    ts = build_tracks(court, dets, cals, sync, fps_out=rate_hz, ids=ids, info=info, **extra)
    if info.get("fallback"):
        log("  ReID 특징이 없어 예전 방식(appearance)으로 추적합니다")
    clk = info.get("clock")
    if clk and clk["applied"]:          # the corrected camera is read on the players' clock, like its boxes
        offsets = dict(offsets)
        offsets[clk["camera"]] = corrected_sync(*offsets.get(clk["camera"], (0.0, 0.0)), clk, start)
        log(f"  {clk['camera']} 시계 보정: {clk['offset_s']:+.3f}초, {clk['drift'] * 1e6:+.0f} ppm")
    al = info.get("alignment")
    if info.get("ids") in LINKERS:
        log(f"  추적 {info['ids']}: 조각 {info['tracklets']}개 → 선수 {info['identities']}명"
            + (f", 두 카메라 위치 차 {al['median_before_m']} → {al['median_after_m']} m" if al else ""))
    n = int(round(duration * rate_hz))
    for p in ts.players:                                   # clip to the window
        xy = np.full((n, 2), np.nan)
        m = min(n, len(p.xy))
        xy[:m] = p.xy[:m]
        p.xy = xy
    ts.players = [p for p in ts.players if np.any(np.isfinite(p.xy[:, 0]))]
    ball_rec = None
    if ball:                                               # the players' calibration, corrected clock and alignment
        ts.ball, ts.ball_cam, ball_rec = ball_track(ball, ball_videos or {}, videos, cals, offsets, start, rate_hz, n, al, court)
        log(f"  공: 프레임 {ball_rec['frames_with_ball']:.0%}에 위치 (카메라별 {ball_rec['from_camera']})")
    ts.start = start
    ts.compute_stats()
    ts.dump(os.path.join(out_dir, "tracks.json"))
    events = find_events(ts, court)
    write_events_csv(events, os.path.join(out_dir, "events.csv"), start)
    seen = {p.id: float(np.mean(np.isfinite(p.xy[:, 0]))) for p in ts.players}
    res = {"ids": len(ts.players), "ids_over_half": sum(v > 0.5 for v in seen.values()), "events": len(events),
           "frames": 0, "detections": {c: len(d) for c, d in dets.items()}, "tracker": info.get("ids", ids)}
    record = {**(summary or {}), "window_cam1_s": [start, start + duration], "rate_hz": rate_hz, "offsets": offsets,
              **{k: res[k] for k in ("tracker", "detections", "ids", "ids_over_half", "events")},
              "tracklets": info.get("tracklets"), "clock": clk,
              "alignment": al and {k: al[k] for k in ("pairs", "median_before_m", "median_after_m") if k in al},
              **({"ball": ball_rec} if ball_rec else {}),
              "players": [{"id": p.id, "team": p.team, "seen_share": round(seen[p.id], 3), **p.stats} for p in ts.players]}
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1, default=str)
    if video:
        log("  영상 만드는 중...")
        res["frames"] = render(os.path.join(out_dir, "trackview.mp4"), videos, cals, offsets, ts, dets, court, start,
                               events, fps_out, log=log)
    return res


def analyze(videos: list[str], start: float, duration: float, out: str | None = None, opts: Options | None = None,
            log=print) -> dict:
    """The whole analysis of one window: checks the inputs (InputError before any detection), finds each video's
    calibration and the clock offsets, loads the models and calls run(). Returns run()'s numbers plus "out" (the run
    folder) and "files" (what it wrote)."""
    o = opts or Options()
    for opt, vals in (("--offset", o.offsets), ("--drift", o.drifts)):     # a missing one would silently become 0
        if vals is not None and len(vals) != len(videos):
            raise InputError(f"{opt} 는 --video 와 개수가 같아야 합니다 (영상마다 하나)")
    if duration <= 0 or o.rate <= 0:
        raise InputError("--duration 과 --rate 는 0보다 커야 합니다")
    if o.ids not in IDS:
        raise InputError(f"추적 방식은 {', '.join(IDS)} 중 하나입니다")
    out = out or default_out(videos, start, duration)
    calib_dirs = [o.team_calib or team_calib_dir(v) for v in videos]
    for i, d in enumerate(calib_dirs):
        if not os.path.exists(nearfar.team_file(i + 1, d)):
            raise InputError(f"{d} 에 cam{i + 1} 보정 파일(H_cam{i + 1}.json)이 없습니다")
    names = [f"cam{i + 1}" for i in range(len(videos))]
    offs = o.offsets or sync_offsets(videos)
    if o.offsets is None and offs is not None and len(offs) > 1:
        log(f"시간 차: {rel(os.path.join(nearfar.find_video(videos[0])[0], 'sync.json'))} 에서 읽음 ("
            + ", ".join(f"{n} {v:+.3f}초" for n, v in zip(names, offs)) + ")")
    elif o.offsets is None and len(names) > 1:
        log("시간 차를 모르는 영상이라 0으로 둡니다. 원본 영상이면 python -m futsal.sync 결과를 --offset 에 넣으세요")
    offs = offs or [0.0] * len(names)
    drifts = o.drifts or [0.0] * len(names)
    try:
        court = Court.parse(o.court)
    except ValueError as e:
        raise InputError(str(e)) from e
    os.makedirs(out, exist_ok=True)
    vids = dict(zip(names, videos))
    try:
        cals = {n: load_team_calibration(i + 1, v, o.auto_moves, out, calib_dirs[i], log) for i, (n, v) in enumerate(vids.items())}
    except ValueError as e:                                # a video in the other camera's place
        raise InputError(str(e)) from e
    team = any(isinstance(c[0][1] if isinstance(c, list) else c, nearfar.NearFarCalibration) for c in cals.values())
    if team and (court.length, court.width) != (40.0, 20.0):     # futsal.calib.court: L, W = 40, 20
        raise InputError("futsal.calib (HOGEUN) 좌표 변환은 40x20 코트만 됩니다 (--court 40x20)")
    offsets = {n: (v, d) for n, v, d in zip(names, offs, drifts)}
    if len(o.ball_csvs or []) > len(names) or (o.ball_videos and len(o.ball_videos) != len(o.ball_csvs or [])):
        raise InputError("--ball 은 영상 수까지, --ball-video 는 --ball 과 같은 개수로 주세요")
    if o.ball_csvs and not o.ball_videos:                  # a CSV does not say which file (original or copy) it timed
        raise InputError("--ball 을 쓰면 그 CSV를 만든 영상을 --ball-video 로 적어 주세요 (원본과 사본은 시각이 잘라 낸 만큼 다릅니다)")
    ball_model = None
    if o.ball_model:
        try:
            ball_model = models.resolve(o.ball_model)
        except (FileNotFoundError, KeyError) as e:
            raise InputError(str(e)) from e
        if o.ball_csvs or not os.path.isfile(ball_model):
            raise InputError("--ball-model 은 있는 파일(또는 모델 이름)이어야 하고, --ball 과 같이 쓰지 않습니다")
        import torch
        if not torch.cuda.is_available():                  # futsal.ball.detect runs on GPU 0
            raise InputError("공 검출(futsal.ball.detect)은 CUDA GPU가 있어야 돕니다. 공 결과를 다른 PC에서 만들었으면 --ball 로 넘기세요")
    ball = {n: p for n, p in zip(names, o.ball_csvs or []) if p != "-"}
    ball_videos = {n: v for n, v in zip(names, o.ball_videos or []) if v != "-"}
    for n, p in ball.items():                              # before hours of detection, not after
        if not os.path.isfile(p):
            raise InputError(f"공 결과 파일이 없습니다: {p}")
        try:
            read_track(p)
            clock_shift(ball_videos.get(n, vids[n]), vids[n])
        except ValueError as e:
            raise InputError(str(e)) from e
    try:
        weights = models.resolve(o.model)                  # the detection cache key names the weights file
    except (FileNotFoundError, KeyError) as e:
        raise InputError(str(e)) from e
    ids = "appearance" if not o.reid and o.ids in LINKERS else o.ids
    embedder = None
    if ids in LINKERS:
        from futsal.detect.reid import reid_embedder
        try:
            embedder = reid_embedder()
        except ImportError as e:
            log(f"ReID를 쓸 수 없어 예전 방식(appearance)으로 추적합니다: {e}")
            ids = "appearance"
    summary = {"inputs": {"videos": {n: os.path.abspath(v) for n, v in vids.items()},
                          "calib_dirs": [os.path.abspath(d) for d in calib_dirs], "auto_moves": o.auto_moves,
                          "court": o.court},
               "calibration": {n: calibration_record(i + 1, cals[n], calib_dirs[i]) for i, n in enumerate(vids)}}
    if ball_model:                                         # futsal.ball on each whole video, cached in the run folder
        ball = {n: ball_run.ball_track_csv(v, n, ball_model, out) for n, v in vids.items()}
        summary["ball_model"] = nearfar.file_name(ball_model)
    conf = o.conf if o.conf is not None else (0.1 if ids in LINKERS else 0.3)
    log(f"검출: {o.model} → {weights} (conf {conf}, imgsz {o.imgsz}, 초당 {o.rate:g}장)")
    summary["detection"] = {"detector": "futsal.detect.person", "model": o.model, "weights": nearfar.file_name(weights),
                            "imgsz": o.imgsz, "conf": conf}
    res = run(vids, cals, offsets, start, duration, out,
              lambda cam: detect.yolo_detector(weights, conf=conf, imgsz=o.imgsz), court, o.rate,
              det_tag=f"{nearfar.file_name(weights)}@{o.imgsz}/{conf}", embedder=embedder, ids=ids, video=o.video,
              summary=summary, ball=ball or None, ball_videos=ball_videos, log=log)
    files = ["tracks.json", "summary.json", "events.csv"] + (["trackview.mp4"] if o.video else [])
    return {**res, "out": out, "files": [os.path.join(out, f) for f in files]}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m futsal.pipeline.analyze",
                                 description="두 영상 → 선수(와 공) 추적: tracks.json, summary.json, events.csv, 확인 영상")
    ap.add_argument("--video", nargs="+", required=True, help="cam1 영상 [cam2 영상]")
    ap.add_argument("--team-calib", default=None, metavar="DIR",
                    help="보정 폴더 (기본: 영상 이름으로 data/matches/<경기> 를 찾고, 모르는 영상이면 data/matches/1008). "
                         "그 경기 영상이면 calib_camN.json (시간별), 아니면 H_camN_refined.json, H_camN.json")
    ap.add_argument("--offset", nargs="+", type=float, default=None, help="영상마다 시간 차 (cam1은 0, cam2는 futsal.sync 결과)")
    ap.add_argument("--drift", nargs="+", type=float, default=None)
    ap.add_argument("--start", type=float, required=True, help="cam1 영상 기준 시작 초")
    ap.add_argument("--duration", type=float, default=180.0)
    ap.add_argument("--court", default="40x20")
    ap.add_argument("--model", default="person", help="사람 검출 모델: configs/models.toml 의 이름 또는 파일 경로 (기본 person)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=None, help="검출 신뢰도 하한 (기본: --ids v2 / v2gta 는 0.1, 그 외 0.3)")
    ap.add_argument("--rate", type=float, default=10.0, help="검출·추적에 쓰는 초당 프레임 수")
    ap.add_argument("--ids", choices=IDS, default="v2", help="추적 방식: v2 (기본, 팀당 5+1 자리 배정, ReID 필요) / v2gta (정원 없는 연결, ReID 필요) / appearance (예전 방식) / motion")
    ap.add_argument("--no-reid", action="store_true", help="ReID 계산을 건너뛰고 예전 방식(appearance)으로 추적")
    ap.add_argument("--auto-moves", action="store_true", help="카메라가 움직인 순간을 자동으로 찾아 보정 (futsal.calib.camshift)")
    ap.add_argument("--no-video", action="store_true", help="확인 영상(trackview.mp4)을 만들지 않음")
    ap.add_argument("--ball", nargs="+", default=None, metavar="CSV",
                    help="공: 카메라마다 futsal.ball.kalman 결과 (cam1 [cam2], 없는 카메라는 -)")
    ap.add_argument("--ball-video", nargs="+", default=None, metavar="VIDEO",
                    help="--ball 의 CSV를 만든 영상 (--ball 과 같이 꼭 적음. 원본과 시작을 맞춘 사본(_sync)은 시각이 다름)")
    ap.add_argument("--ball-model", default=None, metavar="ball",
                    help="공 모델: configs/models.toml 의 이름(ball) 또는 파일 경로. 주면 futsal.ball 로 영상마다 한 번 "
                         "공을 찾아 넣음 (영상 전체를 검출해서 오래 걸림, 결과는 --out 의 ball_cam1/ 등에 저장해 다시 씀)")
    ap.add_argument("--out", default=None, help="결과 폴더 (기본: FUTSAL_RUNS/<경기>/<시작초>-<길이초>)")
    a = ap.parse_args(argv)
    opts = Options(model=a.model, imgsz=a.imgsz, conf=a.conf, rate=a.rate, ids=a.ids, reid=not a.no_reid, court=a.court,
                   team_calib=a.team_calib, offsets=a.offset, drifts=a.drift, auto_moves=a.auto_moves,
                   ball_model=a.ball_model, ball_csvs=a.ball, ball_videos=a.ball_video, video=not a.no_video)
    try:
        res = analyze(a.video, a.start, a.duration, a.out, opts)
    except InputError as e:
        ap.error(str(e))
    print(f"\n추적 방식 {res['tracker']}: ID {res['ids']}개 (구간 절반 이상 보인 ID {res['ids_over_half']}개), "
          f"경기장 한가운데서 생기거나 끊긴 ID {res['events']}건")
    print("→ " + ", ".join(res["files"]))


if __name__ == "__main__":
    main()
