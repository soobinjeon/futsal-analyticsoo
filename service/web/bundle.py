"""A game's result bundle (docs/service-plan.md 3.2), in the recording's folder rec/<recording>/games/<n>/:

    people/tracks.json, people/joints.npz   the linker's output as it wrote it (stage 'link')
    people.npz    t (cam1's clock, 10 a second, the game's stretch), person (numbers), x, y (metres, NaN: no place)
    ball.npz      t (cam1's clock), frame2 (cam2's frame), xyz (metres, NaN: no place), how (path.py's codes),
                  box1, box2 (x1 y1 x2 y2 conf in each camera's picture, NaN: none)
    stats.json    per person: distance, top speed, seen share; the ball's share of time with a place
    issues.json   places worth a look: more than ten people on the court, jumps faster than a person runs, long
                  stretches without the ball
    manifest.json what it was made from: recording, game, clocks, venue, videos, calibration, ball model, the
                  stages' attempts and outputs, code version, when

Joints stay in people/joints.npz on each camera's own clock (cam2 = cam1 - offset); the review page asks for
them through the API, which puts them on cam1's clock. Corrections are not applied here: they are kept apart
(the edits table) and applied when the data is read (service/web/review.py).
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np

from futsal import paths

RATE = 10.0
CROWD = 10                  # more people than this on the court at once
FAST = 9.0                  # m/s over one second: faster than people run
BALL_GAP = 20.0             # s without the ball's place inside a game


def git_rev() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=paths.repo(), capture_output=True, text=True,
                              timeout=5).stdout.strip() or None
    except OSError:
        return None


def video_size(path: str) -> list[int] | None:
    """[width, height] of the original picture (the joints and boxes are in its pixels)."""
    import cv2
    cap = cv2.VideoCapture(path)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return [w, h] if w and h else None


def people_arrays(tracks: dict, start_s: float, end_s: float) -> dict:
    t = tracks["start"] + np.arange(tracks["n_frames"]) / tracks["fps"]
    keep = (t >= start_s - 1e-6) & (t <= end_s + 1e-6)
    players = tracks["players"]
    nan = lambda v: np.nan if v is None else v  # noqa: E731
    x = np.array([[nan(v) for v in p["x"]] for p in players], np.float32).reshape(len(players), -1)
    y = np.array([[nan(v) for v in p["y"]] for p in players], np.float32).reshape(len(players), -1)
    return {"t": t[keep], "person": np.array([p["id"] for p in players], np.int32), "x": x[:, keep], "y": y[:, keep]}


def ball_arrays(path: dict, start_s: float, end_s: float) -> dict:
    shift = float(path["shift"])
    t = path["t"] + shift
    sel = (t >= start_s) & (t <= end_s)
    return {"t": t[sel], "frame2": path["frame"][sel], "xyz": path["xyz"][sel].astype(np.float32),
            "how": path["how"][sel], "box1": path["box1"][sel].astype(np.float32),
            "box2": path["box2"][sel].astype(np.float32)}


def ball_share(ball: dict, start_s: float, end_s: float) -> float:
    """The share of the game's seconds in which the ball has a place."""
    n = int(np.ceil(end_s - start_s))
    if n <= 0 or not len(ball["t"]):
        return 0.0
    has = np.zeros(n, bool)
    placed = ball["t"][np.isfinite(ball["xyz"][:, 0])]
    has[np.clip(((placed - start_s) // 1).astype(int), 0, n - 1)] = True
    return round(float(has.mean()), 3)


def person_stats(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> dict:
    ok = np.isfinite(x)
    step = np.hypot(np.diff(x), np.diff(y))
    both = ok[1:] & ok[:-1]
    dist = float(np.nansum(np.where(both, step, 0.0)))
    w = int(RATE)                                           # one second
    if len(x) > w:
        d = np.hypot(x[w:] - x[:-w], y[w:] - y[:-w])
        d = d[np.isfinite(d)]
        top = float(np.percentile(d, 99.5)) if len(d) else 0.0
    else:
        top = 0.0
    return {"distance_m": round(dist, 1), "top_speed_ms": round(top, 2), "seen": round(float(ok.mean()) if len(ok) else 0.0, 3),
            "seen_s": round(float(ok.sum()) / RATE, 1)}


def stretches(mask: np.ndarray, t: np.ndarray, min_s: float) -> list[tuple[float, float]]:
    """[t0, t1] of the runs of True at least min_s long."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            if t[j] - t[i] >= min_s:
                out.append((float(t[i]), float(t[j])))
            i = j + 1
        else:
            i += 1
    return out


def find_issues(people: dict, ball: dict, court: tuple[float, float]) -> list[dict]:
    t, x, y = people["t"], people["x"], people["y"]
    issues = []
    inside = np.isfinite(x) & (x >= 0) & (x <= court[0]) & (y >= 0) & (y <= court[1])
    many = inside.sum(axis=0) > CROWD
    for a, b in stretches(many, t, 2.0):
        n = int(inside[:, (t >= a) & (t <= b)].sum(axis=0).max())
        issues.append({"t0": a, "t1": b, "kind": "crowd", "text": f"코트 안에 {n}명 (10명 넘음)"})
    w = int(RATE)
    for i, p in enumerate(people["person"].tolist()):
        if len(t) <= w:
            break
        d = np.hypot(x[i, w:] - x[i, :-w], y[i, w:] - y[i, :-w])
        fast = np.nan_to_num(d, nan=0.0) > FAST
        for a, b in stretches(fast, t[:-w], 0.0):
            issues.append({"t0": a, "t1": b + 1.0, "kind": "fast", "person": p,
                           "text": f"사람 {p}: 1초에 {float(np.nanmax(d[(t[:-w] >= a) & (t[:-w] <= b)])):.0f} m"})
    if len(ball["t"]) and len(t):
        grid = np.arange(t[0], t[-1], 1.0)
        has = np.zeros(len(grid), bool)
        placed = ball["t"][np.isfinite(ball["xyz"][:, 0])]
        has[np.clip(((placed - t[0]) // 1.0).astype(int), 0, len(grid) - 1)] = True
        for a, b in stretches(~has, grid, BALL_GAP):
            issues.append({"t0": a, "t1": b + 1.0, "kind": "ball_gap", "text": f"공의 자리 없음 {b + 1 - a:.0f}초"})
    merged = []                                            # fast jumps of one person close together: one row
    for it in sorted(issues, key=lambda i: (i["kind"], i.get("person", -1), i["t0"])):
        last = merged[-1] if merged else None
        if last and last["kind"] == it["kind"] == "fast" and last.get("person") == it.get("person") and it["t0"] - last["t1"] < 3:
            last["t1"] = it["t1"]
        else:
            merged.append(it)
    return sorted(merged, key=lambda i: i["t0"])


def build(ctx) -> dict:
    g = ctx.game_row()
    d = ctx.game_dir()
    pd_ = d / "people"
    tracks = json.loads((pd_ / "tracks.json").read_text(encoding="utf-8"))
    court = (float(tracks["court"]["length"]), float(tracks["court"]["width"]))
    people = people_arrays(tracks, g["start_s"], g["end_s"])
    np.savez_compressed(d / "people.npz", **people)
    path_file = ctx.folder / "ball" / "path.npz"
    ball = ball_arrays(dict(np.load(path_file)), g["start_s"], g["end_s"]) if path_file.exists() else \
        {"t": np.zeros(0), "frame2": np.zeros(0, int), "xyz": np.zeros((0, 3), np.float32), "how": np.zeros(0, int),
         "box1": np.zeros((0, 5), np.float32), "box2": np.zeros((0, 5), np.float32)}
    np.savez_compressed(d / "ball.npz", **ball)
    stats = {"people": {str(p): person_stats(people["t"], people["x"][i], people["y"][i])
                        for i, p in enumerate(people["person"].tolist())},
             "ball": {"placed": ball_share(ball, g["start_s"], g["end_s"])}}
    (d / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    issues = find_issues(people, ball, court)
    (d / "issues.json").write_text(json.dumps(issues, ensure_ascii=False, indent=1), encoding="utf-8")
    rec = ctx.rec
    venue = ctx.db.venue(rec["venue_id"]) if rec.get("venue_id") else None
    steps = {f"{s['game']}:{s['stage']}": {k: s[k] for k in ("status", "attempt", "started", "finished", "outputs")}
             for s in ctx.db.steps(ctx.rid) if s["game"] in (0, ctx.game)}
    manifest = {
        "recording": ctx.rid, "game": ctx.game, "name": g["name"], "start_s": g["start_s"], "end_s": g["end_s"],
        "clock": "cam1 (seconds of cam1's video); cam2 = cam1 - offset", "offset": ctx.offset(),
        "court": {"length": court[0], "width": court[1]},
        "venue": {k: venue[k] for k in ("id", "name", "length", "width", "size_measured")} if venue else None,
        "videos": {f"cam{c}": ctx.video(c) for c in (1, 2)}, "size": {f"cam{c}": video_size(ctx.video(c)) for c in (1, 2)},
        "calib_dir": str(ctx.calib_dir()),
        "files": {"people": "people.npz", "ball": "ball.npz", "joints": "people/joints.npz" if (pd_ / "joints.npz").exists() else None,
                  "tracks": "people/tracks.json", "stats": "stats.json", "issues": "issues.json"},
        "people": len(people["person"]), "issues": len(issues), "steps": steps, "code": git_rev(), "made": time.time(),
    }
    try:
        from service.web import stages
        manifest["ball_model"] = stages.ball_model()
    except Exception:  # noqa: BLE001 - recorded as unknown
        manifest["ball_model"] = None
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    ctx.say(f"{len(people['person'])} people, {len(people['t'])} grid frames, ball placed {stats['ball']['placed']:.0%}, "
            f"{len(issues)} issue(s)")
    return {"manifest": str(d / "manifest.json"), "people": str(d / "people.npz"), "ball": str(d / "ball.npz"),
            "stats": str(d / "stats.json"), "issues": str(d / "issues.json")}


def load_json(p: Path, default):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default
