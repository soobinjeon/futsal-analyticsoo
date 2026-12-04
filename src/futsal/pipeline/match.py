"""Which match a video belongs to, and what comes with it: the cameras' court calibration and the clock offsets
between cameras. Everything is looked up in data/matches/<match>/ (futsal.paths.matches()) by the video's name:

  sync.json          which file is cam1 / cam2 and how their clocks relate (futsal.calib.nearfar.find_video)
  calib_cam<N>.json  HOGEUN's whole-match calibration timeline (futsal.calib.auto_match or track.py); the camera
                     may move, the timeline follows it and has no positions where the court was not found
  H_cam<N>.json      a single-frame calibration (+ H_cam<N>_refined.json), used when there is no timeline

A video of no known match gets the 10/8 folder (nearfar.default_match_dir) and offset 0, with a notice.
"""
from __future__ import annotations

import json
import os

from futsal import paths
from futsal.analytics.events import fmt_time
from futsal.calib import nearfar
from futsal.geometry.homography import Calibration, CalibrationTimeline, timeline_from_json


def rel(path: str) -> str:
    """`path` relative to the repository, for messages and summary.json."""
    try:
        return os.path.relpath(path, paths.repo()).replace(os.sep, "/")
    except ValueError:                                     # another drive
        return str(path)


def team_calib_dir(video: str | None) -> str:
    """HOGEUN's folder for `video`: data/matches/<match> of the match it belongs to (nearfar.find_video), else the
    10/8 folder (nearfar.default_match_dir())."""
    found = nearfar.find_video(video) if video else None
    return found[0] if found else str(nearfar.default_match_dir())


def sync_offsets(videos: list[str]) -> list[float] | None:
    """Offsets for videos that are cam1, cam2, ... of one match in data/matches (nearfar.find_video): the
    start-aligned copies share one clock, so cam1 time = camN time + (cam1 file's shift - camN file's shift), i.e.
    0 for the copies and the difference of the cuts for the originals (10/8: 124.257 s). None otherwise."""
    found = [nearfar.find_video(v) for v in videos]
    if any(f is None for f in found) or len({f[0] for f in found}) != 1 or [f[1] for f in found] != list(range(1, len(found) + 1)):
        return None
    return [round(found[0][2] - f[2], 4) for f in found]


def default_out(videos: list[str], start: float, duration: float) -> str:
    """FUTSAL_RUNS/<match>/<start>-<duration>: the match folder name when the first video belongs to a calibrated match
    (nearfar.find_video), else the first video's file name stem."""
    found = nearfar.find_video(videos[0])
    match = os.path.basename(found[0]) if found else os.path.splitext(nearfar.file_name(videos[0]))[0]
    return str(paths.runs() / match / f"{start:g}-{duration:g}")


def load_calibration(path: str, video: str | None = None, auto_moves: bool = False, cache_dir: str | None = None,
                     log=print) -> Calibration | CalibrationTimeline:
    """A tapped calib.json (futsal.calib.calibtool fit) or a timeline list. With `auto_moves`, camera knocks found by
    futsal.calib.camshift over the whole video turn a single calibration into a timeline (cached as moves_<name>.json)."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    cal = timeline_from_json(d)
    if auto_moves and isinstance(cal, Calibration) and video:
        cal = with_moves(cal, video, float(d.get("at", 0.0)), cache_dir, log)
    return cal


def load_team_calibration(n: int, video: str | None = None, auto_moves: bool = False, cache_dir: str | None = None,
                          out_dir: str | None = None, log=print) -> Calibration | CalibrationTimeline:
    """Camera n of HOGEUN's calibration in our pitch coordinates (futsal.calib.nearfar). `out_dir` defaults to the folder of
    the match `video` belongs to (team_calib_dir). For a video of that match with HOGEUN's whole-match file
    (calib_cam<n>.json) it is that timeline on the video's own clock (nearfar.team_timeline): he followed the camera, so
    no knocks are added. Otherwise the single-frame calibration (H_cam<n>_refined.json, else H_cam<n>.json) with
    camera knocks: with `auto_moves` futsal.calib.camshift measures them against its frame (t_sec), as load_calibration does
    for a tapped one; otherwise the measured poses of the 10/8 test videos are used when `video` is one of them
    (nearfar.known_knocks, relative to t_sec), and none for other videos (with a notice). t_sec is moved onto `video`'s
    clock when HOGEUN clicked another file of the same camera (since 11/11 the start-aligned copy).
    ValueError when `video` is another camera of its match (videos given in the wrong order)."""
    found = nearfar.find_video(video) if video else None
    if found is not None and found[1] != n:           # videos given in the wrong order: cam1's calibration on cam2's video
        raise ValueError(f"{nearfar.file_name(video)} 은 {os.path.basename(found[0])} 경기 cam{found[1]} 영상인데 cam{n} "
                         "자리에 들어왔습니다 (--video 는 cam1 영상, cam2 영상 순서)")
    out_dir = out_dir or team_calib_dir(video)
    same = found is not None and os.path.normcase(os.path.abspath(out_dir)) == os.path.normcase(os.path.abspath(found[0]))
    if same and os.path.exists(nearfar.tracked_file(n, out_dir)):
        tl = nearfar.team_timeline(n, out_dir, found[2])
        log(f"  {nearfar.file_name(video)}: HOGEUN 시간별 보정 {rel(nearfar.tracked_file(n, out_dir))} "
            f"(영상 시각 = 보정 시각 + {found[2]:.3f}초, 코트를 못 찾은 구간은 좌표 없음)"
            + (" --auto-moves 는 쓰지 않습니다" if auto_moves else ""))
        return tl
    tracked = nearfar.tracked_file(n, out_dir)
    if found is None and video and os.path.exists(tracked):      # a new match without a sync.json yet
        with open(tracked, encoding="utf-8") as f:
            made_on = nearfar.file_name(json.load(f).get("video", ""))
        if made_on.lower() == nearfar.file_name(video).lower():    # tracked on this very file: its own clock
            log(f"  {nearfar.file_name(video)}: HOGEUN 시간별 보정 {rel(tracked)} (이 영상으로 만든 것, 코트를 못 찾은 "
                "구간은 좌표 없음)")
            return nearfar.team_timeline(n, out_dir, 0.0)
        log(f"  주의: {rel(tracked)} 은 {made_on} 으로 만든 시간별 보정이라 {nearfar.file_name(video)} 에는 쓰지 "
            "않습니다. 같은 영상을 넣거나 그 경기의 sync.json 을 만들면 씁니다")
    cal = nearfar.load_team(n, out_dir)
    at_s = cal.team.get("t_sec")
    made = nearfar.find_video(cal.team["video"]) if cal.team.get("video") else None
    same_cam = found is not None and made is not None and made[:2] == found[:2]   # he clicked another file of this camera
    if at_s is not None and same_cam:
        at_s = float(at_s) - made[2] + found[2]       # his t_sec onto our video's clock
    cam = nearfar.camera_20261008(video) if video else None
    if cam is not None and cam != f"cam{n}":          # videos given in the wrong order: cam1's calibration on cam2's video
        raise ValueError(f"{nearfar.file_name(video)} 은 10/8 경기 {cam} 영상인데 cam{n} 자리에 들어왔습니다 "
                         "(--video 는 cam1 영상, cam2 영상 순서)")
    if auto_moves and video:
        return with_moves(cal, video, float(at_s or 0.0), cache_dir, log)
    if cam is None or at_s is None:
        if video:
            log(f"  {nearfar.file_name(video)}: 기록된 카메라 움직임이 없어 촬영 내내 카메라가 그대로였다고 보고 계산합니다"
                " (움직였으면 --auto-moves)")
            made_on = nearfar.file_name(cal.team.get("video", ""))
            if cam is None and made_on and made_on != nearfar.file_name(video) and not same_cam:
                log(f"  주의: 이 보정은 HOGEUN이 {made_on} 영상에서 찍은 것입니다. 다른 경기이거나 카메라 자리가 바뀌었으면"
                    " futsal.calib 로 그 영상에서 다시 보정해야 합니다")
        return cal
    if nearfar.unsettled_20261008(cam, float(at_s)):
        log(f"  주의: HOGEUN 보정 프레임({fmt_time(float(at_s))})은 {cam} 카메라가 흔들리던 때라 기록된 움직임 보정이 맞지 않습니다")
    knocks = nearfar.knocks_20261008(cam, float(at_s))
    log(f"  {nearfar.file_name(video)}: 기록된 카메라 움직임 보정 (보정 프레임 {fmt_time(float(at_s))} 기준) "
        + ", ".join(f"{fmt_time(t)}부터 ({dx:+.1f}, {dy:+.1f})px" for t, (dx, dy) in knocks))
    return nearfar.knock_timeline(cal, knocks)


def with_moves(cal: Calibration, video: str, at_s: float, cache_dir: str | None = None, log=print
               ) -> Calibration | CalibrationTimeline:
    """`cal` (made on the frame at `at_s`) + the camera knocks futsal.calib.camshift finds over the whole video -> a
    timeline, or `cal` itself when the camera never moved. The scan is cached as <cache_dir>/moves_<name>.json."""
    from futsal.calib import camshift
    cache = os.path.join(cache_dir or ".", f"moves_{os.path.splitext(nearfar.file_name(video))[0]}.json")
    if os.path.exists(cache):
        with open(cache) as f:
            moves = json.load(f)
    else:
        log(f"  {nearfar.file_name(video)}: 카메라가 움직였는지 훑는 중 (영상 전체, 몇 분)...")
        moves = camshift.camera_moves(video)["moves"]
        with open(cache, "w") as f:
            json.dump(moves, f)
    if not moves:
        return cal
    for line in camshift.describe({"moves": moves}):
        log(f"    {line}")
    return camshift.timeline_from_moves(cal, moves, at_s)


def calibration_record(n: int, cal: Calibration | CalibrationTimeline, out_dir: str, tapped: str | None = None) -> dict:
    """What summary.json says about camera n's calibration: HOGEUN's file, the frame it was clicked on and the knock
    shifts applied to it; for a tapped calibration (load_calibration) its calib.json `tapped` and the timeline starts."""
    tl = cal if isinstance(cal, list) else [(0.0, cal)]
    if not isinstance(tl[0][1], nearfar.NearFarCalibration):
        return {"file": rel(tapped) if tapped else None, "timeline": [{"from_s": t} for t, _ in tl]}
    team = tl[0][1].team
    if "source" in team:                                   # nearfar.team_timeline: HOGEUN's whole-match file
        return {"file": rel(nearfar.tracked_file(n, out_dir)), "video": nearfar.file_name(team.get("video", "")),
                "t_sec": team.get("t_sec"),
                "timeline": [{"from_s": round(t, 3), "source": c.team["source"], "resolved": c.resolved,
                              "drift_px": [round(v, 2) for v in c.shift]} for t, c in tl]}
    return {"file": rel(nearfar.team_file(n, out_dir)), "video": nearfar.file_name(team.get("video", "")),
            "t_sec": team.get("t_sec"),
            "timeline": [{"from_s": t, "shift_px": [round(v, 2) for v in c.shift]} for t, c in tl]}
