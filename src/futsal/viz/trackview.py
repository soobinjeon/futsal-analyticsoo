"""The tracking check video: top, the two camera pictures with each player's ID on its box; bottom, the 2D map with
short trails, the ball and the ID events (new / lost mid-pitch, futsal.analytics.events).

futsal.pipeline.analyze renders it at the end of a run (unless --no-video). To render it again from a run folder
(tracks.json, summary.json, det_cam<N>.json; the videos must still be where summary.json says):

    python -m futsal.viz.trackview <run folder> [--out other.mp4]
"""
from __future__ import annotations

import argparse
import bisect
import json
import os

import cv2
import numpy as np

from futsal.analytics.events import find_events, fmt_time
from futsal.analytics.tracks import TrackSet
from futsal.geometry.court import Court
from futsal.geometry.homography import calibration_at

PANEL_W, PANEL_H = 960, 540


def color_of(pid: int) -> tuple[int, int, int]:
    h = int((pid * 0.618034 % 1.0) * 180)
    c = cv2.cvtColor(np.uint8([[[h, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(c[0]), int(c[1]), int(c[2])


class FrameReader:
    """Frames of one video by time, read forward (seeks only when going back or jumping far ahead)."""

    def __init__(self, path: str):
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.t, self.frame = -1e9, None

    def _read(self) -> bool:
        ok, f = self.cap.read()
        if ok:
            self.frame, self.t = f, self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        return ok

    def at(self, t: float) -> np.ndarray | None:
        if t < self.t - 0.5 or t > self.t + 5:
            self.cap.set(cv2.CAP_PROP_POS_MSEC, max(t - 0.5, 0) * 1000)
            self.t = -1e9
        half = 0.5 / self.fps
        while self.t < t - half:
            if not self._read():
                break
        return self.frame

    def close(self):
        self.cap.release()


def court_canvas(court: Court, w: int, h: int, margin: int = 30):
    """The empty 2D map picture and P(xy) -> picture pixels."""
    s = min((w - 2 * margin) / court.length, (h - 2 * margin) / court.width)
    ox, oy = (w - court.length * s) / 2, (h - court.width * s) / 2

    def P(xy):
        xy = np.atleast_2d(xy)
        return np.stack([ox + xy[:, 0] * s, oy + (court.width - xy[:, 1]) * s], 1)
    base = np.full((h, w, 3), (38, 92, 52), np.uint8)
    for m in court.markings():
        cv2.polylines(base, [np.round(P(m)).astype(np.int32)], False, (235, 235, 235), 2, cv2.LINE_AA)
    for gx in (0.0, court.length):
        a, b = P([[gx, court.width / 2 - 1.5], [gx, court.width / 2 + 1.5]])
        cv2.line(base, tuple(np.int32(a)), tuple(np.int32(b)), (255, 255, 255), 5)
    return base, P


# the 23 joints (COCO's 17, then big toe / small toe / heel of the left and of the right foot) as lines
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13),
            (13, 15), (12, 14), (14, 16), (15, 17), (15, 18), (15, 19), (16, 20), (16, 21), (16, 22)]


def draw_skeleton(img: np.ndarray, kp: np.ndarray, scale: float, colour: tuple, min_score: float = 0.3) -> None:
    """A person's joints kp (n, 3: x, y, score in the camera's pixels) as lines on a picture drawn at `scale`. A
    small figure (under 90 px on the picture) gets thin lines only, so that the person stays visible under them."""
    ok = np.isfinite(kp).all(-1) & (kp[:, 2] >= min_score)
    if not ok.any():
        return
    p = np.where(ok[:, None], kp[:, :2] * scale, 0).astype(int)
    lines = [(a, b) for a, b in SKELETON if a < len(kp) and b < len(kp) and ok[a] and ok[b]]
    big = np.ptp(p[ok], axis=0).max() >= 90
    if big:
        for a, b in lines:
            cv2.line(img, tuple(p[a]), tuple(p[b]), (0, 0, 0), 4, cv2.LINE_AA)
    for a, b in lines:
        cv2.line(img, tuple(p[a]), tuple(p[b]), colour, 2 if big else 1, cv2.LINE_AA)
    if big:
        for j in np.flatnonzero(ok):
            cv2.circle(img, tuple(p[j]), 3, (255, 255, 255), -1, cv2.LINE_AA)


def _rect(d) -> tuple[float, float, float, float]:
    """A detection's box in calibrated pixels: the stored box, or one rebuilt from the foot point and height for
    caches written before boxes were kept."""
    if d.box is not None:
        return d.box
    return d.u - 0.22 * d.h_px, d.v - d.h_px, d.u + 0.22 * d.h_px, d.v


def render(out_path: str, videos: dict[str, str], cals: dict, offsets: dict, ts: TrackSet, dets: dict[str, list],
           court: Court, start: float, events: list[dict], fps_out: float | None = None, tail_s: float = 2.0,
           log=print, joints: dict | None = None) -> int:
    """One output frame per tracking step: camera panels on top, 2D map + event list below. Returns frames written.
    `offsets` {camera: (offset, drift)}: camera time = (cam1 time - offset) / (1 + drift).
    `joints` {camera: {tracking step: [(person id, (n, 3) joints in that camera's pixels)]}} are drawn as skeletons."""
    fps_out = fps_out or ts.fps
    readers = {c: FrameReader(v) for c, v in videos.items()}
    det_times = {c: sorted({d.t for d in ds}) for c, ds in dets.items()}
    det_by_t = {c: {} for c in dets}
    for c, ds in dets.items():
        for d in ds:
            det_by_t[c].setdefault(d.t, []).append(d)
    map_w, map_h = 1180, PANEL_H
    base_map, P = court_canvas(court, map_w, map_h)
    W, H = PANEL_W * 2, PANEL_H * 2
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (W, H))
    cams = list(videos)[:2]
    n_out = int(ts.n_frames / ts.fps * fps_out)
    for j in range(n_out):
        t_rel = j / fps_out
        k = min(int(round(t_rel * ts.fps)), ts.n_frames - 1)
        canvas = np.zeros((H, W, 3), np.uint8)
        pos = {p.id: p.xy[k] for p in ts.players if np.all(np.isfinite(p.xy[k]))}
        for ci, cam in enumerate(cams):
            off, drift = offsets.get(cam, (0.0, 0.0))
            t_cam = (start + t_rel - off) / (1 + drift)
            frame = readers[cam].at(t_cam)
            panel = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
            if frame is not None:
                fh, fw = frame.shape[:2]
                sc = min(PANEL_W / fw, PANEL_H / fh)
                small = cv2.resize(frame, (int(fw * sc), int(fh * sc)))
                panel[:small.shape[0], :small.shape[1]] = small
                cal = calibration_at(cals[cam], t_cam)
                i = bisect.bisect_left(det_times[cam], t_cam)
                near = [det_times[cam][q] for q in (i - 1, i) if 0 <= q < len(det_times[cam])]
                boxes = det_by_t[cam].get(min(near, key=lambda q: abs(q - t_cam)), []) if near else []
                feet = np.array([(d.u, d.v) for d in boxes]).reshape(-1, 2)
                taken = set()
                if pos:
                    ids = list(pos)
                    uv = cal.to_image(np.array([pos[i_] for i_ in ids]))
                    for pid, (u, v) in zip(ids, uv):
                        if not (np.isfinite(u) and -50 < u < fw + 50 and -50 < v < fh + 50):
                            continue
                        col = color_of(pid)
                        b = None
                        if len(feet):
                            dist = np.hypot(feet[:, 0] - u, feet[:, 1] - v)
                            q = int(np.argmin(dist))
                            if dist[q] < max(25.0, 0.4 * boxes[q].h_px) and q not in taken:
                                b, _ = boxes[q], taken.add(q)
                        if b is not None:
                            x0, y0, x1, y1 = (int(c * sc) for c in _rect(b))
                            cv2.rectangle(panel, (x0, y0), (x1, y1), col, 2)
                            tx, ty = x0, y0 - 4
                        else:                       # tracked here from the other camera / smoothing, no box
                            cv2.circle(panel, (int(u * sc), int(v * sc)), 5, col, 2)
                            tx, ty = int(u * sc) + 6, int(v * sc) - 6
                        cv2.putText(panel, str(pid), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
                        cv2.putText(panel, str(pid), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
                for pid, kp in (joints or {}).get(cam, {}).get(k, []):
                    draw_skeleton(panel, kp, sc, color_of(pid))
                for q, b in enumerate(boxes):           # detections no track claimed: thin grey
                    if q not in taken:
                        x0, y0, x1, y1 = (int(c * sc) for c in _rect(b))
                        cv2.rectangle(panel, (x0, y0), (x1, y1), (160, 160, 160), 1)
            label = f"{cam}  {fmt_time(t_cam)}"
            cv2.putText(panel, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(panel, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            canvas[:PANEL_H, ci * PANEL_W:(ci + 1) * PANEL_W] = panel
        m = base_map.copy()
        k0 = max(0, k - int(tail_s * ts.fps))
        for p in ts.players:                      # trail: only connect consecutive seen frames, never across gaps
            seg = p.xy[k0:k + 1]
            ok = np.all(np.isfinite(seg), axis=1)
            runs = np.split(np.arange(len(seg)), np.where(np.diff(ok.astype(int)) != 0)[0] + 1)
            for r in runs:
                if len(r) >= 2 and ok[r[0]]:
                    cv2.polylines(m, [np.round(P(seg[r])).astype(np.int32)], False, color_of(p.id), 2, cv2.LINE_AA)
        for pid, xy in pos.items():
            (x, y), = P(xy)
            cv2.circle(m, (int(x), int(y)), 8, color_of(pid), -1, cv2.LINE_AA)
            cv2.putText(m, str(pid), (int(x) + 9, int(y) - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        if ts.ball is not None and k < len(ts.ball) and np.all(np.isfinite(ts.ball[k])):
            (x, y), = P(ts.ball[k])
            cv2.circle(m, (int(x), int(y)), 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(m, (int(x), int(y)), 6, (0, 0, 0), 1, cv2.LINE_AA)
        for e in events:
            if 0 <= t_rel - e["t"] < 2.5:            # flash the event for 2.5 s
                (x, y), = P([e["x"], e["y"]])
                cv2.circle(m, (int(x), int(y)), 22, (0, 0, 255) if e["kind"] == "lost" else (0, 220, 255), 3, cv2.LINE_AA)
        canvas[PANEL_H:, :map_w] = m
        side = canvas[PANEL_H:, map_w:]
        side[:] = (28, 28, 28)
        cv2.putText(side, f"{fmt_time(start + t_rel)}  ids:{len(pos)}", (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(side, "ID events (new / lost mid-pitch)", (14, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)
        past = [e for e in events if e["t"] <= t_rel][-14:]
        for r, e in enumerate(reversed(past)):
            fresh = t_rel - e["t"] < 2.5
            col = ((0, 0, 255) if e["kind"] == "lost" else (0, 220, 255)) if fresh else (200, 200, 200)
            txt = f"{fmt_time(start + e['t'])}  #{e['id']} {e['kind']}  ({e['x']:.0f},{e['y']:.0f})"
            cv2.putText(side, txt, (14, 102 + 30 * r), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2 if fresh else 1, cv2.LINE_AA)
        vw.write(canvas)
        if j and j % 300 == 0:
            log(f"    영상 {j}/{n_out}")
    vw.release()
    for r in readers.values():
        r.close()
    return n_out


def render_run(run_dir: str, out_path: str | None = None, log=print) -> str:
    """trackview.mp4 again from a finished run folder: the videos, calibration folders and offsets summary.json
    recorded (summary["inputs"], ["offsets"], ["window_cam1_s"]), the cached detections and tracks.json."""
    from futsal.detect import person as detect
    from futsal.pipeline.match import load_team_calibration
    with open(os.path.join(run_dir, "summary.json"), encoding="utf-8") as f:
        summary = json.load(f)
    inputs = summary.get("inputs")
    if not inputs:
        raise ValueError(f"{run_dir}/summary.json 에 입력 기록(inputs)이 없습니다. 이 기능 전에 만든 결과는 다시 분석해야 합니다")
    videos = inputs["videos"]
    missing = [v for v in videos.values() if not os.path.isfile(v)]
    if missing:
        raise ValueError(f"영상이 없습니다: {', '.join(missing)}")
    court = Court.parse(inputs.get("court", "40x20"))
    cals = {cam: load_team_calibration(i + 1, v, inputs.get("auto_moves", False), run_dir, inputs["calib_dirs"][i], log)
            for i, (cam, v) in enumerate(videos.items())}
    offsets = {cam: tuple(o) for cam, o in summary["offsets"].items()}
    dets = {cam: detect.load(os.path.join(run_dir, f"det_{cam}.json"))[0] for cam in videos}
    ts = TrackSet.load(os.path.join(run_dir, "tracks.json"))
    start = float(summary["window_cam1_s"][0])
    out_path = out_path or os.path.join(run_dir, "trackview.mp4")
    render(out_path, videos, cals, offsets, ts, dets, court, start, find_events(ts, court), summary.get("rate_hz"), log=log)
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m futsal.viz.trackview", description="분석 결과 폴더에서 확인 영상을 다시 만들기")
    ap.add_argument("run", help="분석 결과 폴더 (tracks.json, summary.json, det_cam1.json 이 있는 곳)")
    ap.add_argument("--out", default=None, help="영상 파일 (기본: <결과 폴더>/trackview.mp4)")
    a = ap.parse_args(argv)
    try:
        print("→", render_run(a.run, a.out))
    except (ValueError, FileNotFoundError) as e:
        ap.error(str(e))


if __name__ == "__main__":
    main()
