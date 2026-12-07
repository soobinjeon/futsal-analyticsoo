"""A game's people and their paths on the court, in the result format of the pipeline (docs/inview-linker.md,
docs/bev-review.md section 6).

    python research/inview/game.py MODEL.json HEAD.npz LABEL_DIR RUNS_DIR MATCH OUT_DIR CLIP [CLIP ...]
                                   [--pose POSE_DIR NAME] [--min-seconds 60] [--court 40x20]
    python research/inview/game.py --load TABLE.npz OUT_DIR [--min-seconds 60] [--court 40x20]
    python research/inview/game.py video OUT_DIR RUNS_DIR FROM_S TO_S CLIP [CLIP ...]

The first assembly of the new tracking from end to end, for looking at: the analysis runs RUNS_DIR/CLIP of
consecutive clips are taken as one stretch,
  who     the in-view linker's people (bridge.py, xview.py, ident.py);
  where   each camera's point of a box from the box bottom and the foot joints, the two cameras and time in one
          filter (research/bev_review/feet.py: camera_points, merged). The joints come from the pre-label clip files
          LABEL_DIR/<match>_<clip>.npz, or with --pose from a joint model's output (what a run without SAM 3 has).
Writes OUT_DIR/tracks.json (futsal.analytics.tracks: one row of x / y per person at 10 frames a second), which
the 2D viewer opens:  python -m service.view OUT_DIR
and OUT_DIR/joints.npz, the skeletons of the same people: per camera c one row per box of a kept person, c_person,
c_k (the row of tracks.json), c_t (the camera's clock), c_kp (23 joints: x, y in the camera's picture, score) and
c_vis (seen 1, hidden 0, none -1); `people`, `start` and `rate` as tracks.json.
  - a person is kept when seen inside the lines of the court (--court length x width in metres, 40 x 20 when not
    given; 12/1 is 35 x 17.5) for at least --min-seconds (in all; people who stand at the line all game are left
    out); its number is the linker's;
  - a place is given where a camera sees the person, and through gaps of up to GAP_S seconds (the filter's path);
  - there are no teams and no ball yet (team "?").
--load takes the table of boxes that feet.py --save wrote instead of the runs.
video   the pipeline's check video (futsal.viz.trackview) of the seconds FROM_S..TO_S on cam1's clock, from
        OUT_DIR/tracks.json and the detections of the runs RUNS_DIR/CLIP that cover them: both cameras' pictures
        with each person's number on the box nearest to where its place falls in that picture (a circle where there
        is no box), the skeletons of OUT_DIR/joints.npz in the person's colour, and the 2D map below. Writes
        OUT_DIR/check_<from>-<to>.mp4.
tracks.json holds people's places and the video shows people: OUT_DIR belongs outside the repository.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("", "research/bev_review", "research/inview"):
    sys.path.insert(0, str(ROOT / p))
import feet  # noqa: E402

from futsal.analytics.tracks import PlayerTrack, TrackSet  # noqa: E402

GAP_S, RATE = 2.0, 10.0
COURT = (40.0, 20.0)


def lasting(tab: dict, min_s: float) -> list:
    """The people with at least min_s seconds of grid frames in which a camera has a sure box of theirs inside the
    lines of the court (the box bottom; somebody who stands at the line all game is left out)."""
    frames = {}
    for c in feet.CAMS:
        x, y = tab[c + "_xy"][:, 0], tab[c + "_xy"][:, 1]
        use = (tab[c + "_conf"] >= 0.5) & tab[c + "_court"] & (tab[c + "_person"] >= 0) & (tab[c + "_k"] >= 0)
        use &= (x >= 0) & (x <= COURT[0]) & (y >= 0) & (y <= COURT[1])
        for q, k in zip(tab[c + "_person"][use].tolist(), tab[c + "_k"][use].tolist()):
            frames.setdefault(q, set()).add(k)
    return sorted(q for q, v in frames.items() if len(v) >= min_s * RATE)


def shown(seen: np.ndarray, gap: int) -> np.ndarray:
    """seen (people, frames), and the frames of gaps of up to `gap` frames between two seen frames."""
    out = seen.copy()
    for i, row in enumerate(seen):
        at = np.flatnonzero(row)
        for a, b in zip(at[:-1], at[1:]):
            if 1 < b - a <= gap + 1:
                out[i, a:b] = True
    return out


def paths(tab: dict, min_s: float = 60.0) -> tuple[list, np.ndarray, dict]:
    """(the people, (people, frames, 2) their places with NaN where there is none, what was fitted)."""
    people = lasting(tab, min_s)
    top, g = feet.grid(tab, people=people)
    a, b = g["cam1"], g["cam2"]
    met = feet.standing(a["C"], a["floor"], a["ok"], b["C"], b["floor"], b["ok"])[..., :2]
    has = np.isfinite(met).all(-1)
    est, feet_seen, shift, height = feet.camera_points(g, met, has)
    way = feet.merged(g, est, feet_seen)
    seen = a["has"] | b["has"]
    xy = np.where(shown(seen, int(GAP_S * RATE))[..., None], way, np.nan)
    both = a["has"] & b["has"]
    return top, xy, {"people": len(top), "person_frames": int(seen.sum()), "both_cameras": round(float(both.sum() / max(seen.sum(), 1)), 3),
                     "meeting_points": int(has.sum()), "box_moved_m_px": shift, "foot_height_m": height}


def joints_of(tab: dict, top: list) -> dict | None:
    """The file of skeletons (module docstring) of the people `top`; None for a table saved without joints."""
    out = {"people": np.array(top, np.int32), "start": np.float64(tab.get("start", 0.0)), "rate": np.float64(RATE)}
    for c in feet.CAMS:
        if c + "_joints" not in tab:
            return None
        use = np.flatnonzero(np.isin(tab[c + "_person"], top) & (tab[c + "_k"] >= 0) & np.isfinite(tab[c + "_joints"][:, 0, 0]))
        out |= {c + "_person": tab[c + "_person"][use].astype(np.int32), c + "_k": tab[c + "_k"][use].astype(np.int32),
                c + "_t": tab[c + "_t"][use], c + "_kp": tab[c + "_joints"][use], c + "_vis": tab[c + "_jvis"][use]}
    return out


def joints_by_step(path: Path, k0: int, k1: int) -> dict:
    """{camera: {row of tracks.json - k0: [(person, joints)]}} of the rows k0..k1 of a joints file, for the video."""
    if not path.exists():
        return {}
    d, out = np.load(path), {}
    for c in feet.CAMS:
        use = np.flatnonzero((d[c + "_k"] >= k0) & (d[c + "_k"] < k1))
        kp, by = d[c + "_kp"][use], {}
        for i, (q, k) in enumerate(zip(d[c + "_person"][use].tolist(), d[c + "_k"][use].tolist())):
            by.setdefault(k - k0, []).append((q, kp[i]))
        out[c] = by
    return out


def trackset(top: list, xy: np.ndarray, start: float = 0.0) -> TrackSet:
    ts = TrackSet(length=COURT[0], width=COURT[1], fps=RATE, start=start,
                  players=[PlayerTrack(id=int(q), team="?", xy=xy[i], name=f"사람 {q}") for i, q in enumerate(top)])
    ts.compute_stats()
    return ts


def cut(ts: TrackSet, t0: float, t1: float) -> TrackSet:
    """The seconds t0..t1 (on the clock of ts.start) of a track set."""
    k0, k1 = max(int(round((t0 - ts.start) * ts.fps)), 0), min(int(round((t1 - ts.start) * ts.fps)), ts.n_frames)
    return TrackSet(length=ts.length, width=ts.width, fps=ts.fps, start=ts.start + k0 / ts.fps,
                    players=[PlayerTrack(id=p.id, team=p.team, xy=p.xy[k0:k1], name=p.name) for p in ts.players])


def check_video(out: Path, runs: Path, clips: list, t0: float, t1: float, log=print) -> Path:
    from futsal.detect import person as detect
    from futsal.geometry.court import Court
    from futsal.pipeline.match import load_team_calibration
    from futsal.viz import trackview
    whole = TrackSet.load(str(out / "tracks.json"))
    ts = cut(whole, t0, t1)
    k0 = max(int(round((t0 - whole.start) * whole.fps)), 0)
    covering = []
    for clip in clips:
        s = json.loads((runs / clip / "summary.json").read_text(encoding="utf-8"))
        if s["window_cam1_s"][0] < t1 and s["window_cam1_s"][1] > t0:
            covering.append((clip, s))
    if not covering or not ts.n_frames:
        sys.exit(f"no run of {clips} and no frame of tracks.json between {t0} and {t1} s")
    s = covering[0][1]
    videos = s["inputs"]["videos"]
    cals = {cam: load_team_calibration(i + 1, v, log=lambda m: None) for i, (cam, v) in enumerate(videos.items())}
    dets = {cam: [d for clip, _ in covering for d in detect.load(str(runs / clip / f"det_{cam}.json"))[0]] for cam in videos}
    path = out / f"check_{t0:g}-{t1:g}.mp4"
    trackview.render(str(path), videos, cals, {cam: tuple(o) for cam, o in s["offsets"].items()}, ts, dets,
                     Court(ts.length, ts.width), ts.start, [], log=log,
                     joints=joints_by_step(out / "joints.npz", k0, k0 + ts.n_frames))
    return path


def main():
    a = sys.argv[1:]
    if a[:1] == ["video"]:
        print("->", check_video(Path(a[1]), Path(a[2]), a[5:], float(a[3]), float(a[4])))
        return
    global COURT
    min_s, pose = 60.0, None
    if "--court" in a:
        i = a.index("--court")
        COURT, a = tuple(float(v) for v in a[i + 1].lower().split("x")), a[:i] + a[i + 2:]
    if "--min-seconds" in a:
        i = a.index("--min-seconds")
        min_s, a = float(a[i + 1]), a[:i] + a[i + 2:]
    if "--pose" in a:
        i = a.index("--pose")
        pose, a = (a[i + 1], a[i + 2]), a[:i] + a[i + 3:]
    if a[:1] == ["--load"]:
        tab, out = dict(np.load(a[1])), Path(a[2])
    else:
        import bridge
        bridge.HEAD = dict(np.load(a[1]))
        tab = feet.table(json.loads(Path(a[0]).read_text(encoding="utf-8")), Path(a[2]), Path(a[3]), a[4], a[6:], pose)
        out = Path(a[5])
    top, xy, fitted = paths(tab, min_s)
    ts = trackset(top, xy, float(tab.get("start", 0.0)))             # tables written before `start` was kept began at 0
    out.mkdir(parents=True, exist_ok=True)
    ts.dump(str(out / "tracks.json"))
    skeletons = joints_of(tab, top)
    if skeletons:
        np.savez_compressed(out / "joints.npz", **skeletons)
    print(json.dumps(fitted, ensure_ascii=False))
    print(f"{len(top)} people over {xy.shape[1] / RATE / 60:.1f} min -> {out / 'tracks.json'}")
    if skeletons:
        n = {c: len(skeletons[c + "_k"]) for c in feet.CAMS}
        print(f"   skeletons: {n['cam1']} boxes of cam1, {n['cam2']} of cam2 -> {out / 'joints.npz'}")
    print("   person: shown | km | top speed m/s | sprints")
    for p in ts.players:
        print(f"   {p.id:5d}: {p.stats['seen_ratio']:.2f} | {p.stats['distance_m'] / 1000:.2f} | {p.stats['max_speed_ms']:.1f} | {p.stats['sprints']}")
    print(f"   all: {sum(p.stats['distance_m'] for p in ts.players) / 1000:.1f} km")


if __name__ == "__main__":
    main()
