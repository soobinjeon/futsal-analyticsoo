"""A game's people and their paths on the court, in the result format of the pipeline (docs/inview-linker.md,
docs/bev-review.md section 6).

    python research/inview/game.py MODEL.json HEAD.npz LABEL_DIR RUNS_DIR MATCH OUT_DIR CLIP [CLIP ...]
                                   [--pose POSE_DIR NAME] [--min-seconds 60]
    python research/inview/game.py --load TABLE.npz OUT_DIR [--min-seconds 60]

The first assembly of the new tracking from end to end, for looking at: the analysis runs RUNS_DIR/CLIP of
consecutive clips are taken as one stretch,
  who     the in-view linker's people (bridge.py, xview.py, ident.py);
  where   each camera's point of a box from the box bottom and the foot joints, the two cameras and time in one
          filter (research/bev_review/feet.py: camera_points, merged). The joints come from the pre-label clip files
          LABEL_DIR/<match>_<clip>.npz, or with --pose from a joint model's output (what a run without SAM 3 has).
Writes OUT_DIR/tracks.json (futsal.analytics.tracks: one row of x / y per person at 10 frames a second), which
the 2D viewer opens:  python -m service.view OUT_DIR
  - a person is kept when seen inside the lines of the court for at least --min-seconds (in all; people who
    stand at the line all game are left out); its number is the linker's;
  - a place is given where a camera sees the person, and through gaps of up to GAP_S seconds (the filter's path);
  - there are no teams and no ball yet (team "?").
--load takes the table of boxes that feet.py --save wrote instead of the runs. The file holds people's places:
OUT_DIR belongs outside the repository.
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
    est, feet_seen, npx, height = feet.camera_points(g, met, has)
    way = feet.merged(g, est, feet_seen)
    seen = a["has"] | b["has"]
    xy = np.where(shown(seen, int(GAP_S * RATE))[..., None], way, np.nan)
    both = a["has"] & b["has"]
    return top, xy, {"people": len(top), "person_frames": int(seen.sum()), "both_cameras": round(float(both.sum() / max(seen.sum(), 1)), 3),
                     "meeting_points": int(has.sum()), "box_up_px": npx, "foot_height_m": height}


def trackset(top: list, xy: np.ndarray, start: float = 0.0) -> TrackSet:
    ts = TrackSet(length=COURT[0], width=COURT[1], fps=RATE, start=start,
                  players=[PlayerTrack(id=int(q), team="?", xy=xy[i], name=f"사람 {q}") for i, q in enumerate(top)])
    ts.compute_stats()
    return ts


def main():
    a = sys.argv[1:]
    min_s, pose = 60.0, None
    if "--min-seconds" in a:
        i = a.index("--min-seconds")
        min_s, a = float(a[i + 1]), a[:i] + a[i + 2:]
    if "--pose" in a:
        i = a.index("--pose")
        pose, a = (a[i + 1], a[i + 2]), a[:i] + a[i + 3:]
    if a[:1] == ["--load"]:
        tab, out, start = dict(np.load(a[1])), Path(a[2]), 0.0
    else:
        import bridge
        bridge.HEAD = dict(np.load(a[1]))
        tab = feet.table(json.loads(Path(a[0]).read_text(encoding="utf-8")), Path(a[2]), Path(a[3]), a[4], a[6:], pose)
        out, start = Path(a[5]), float(a[6].split("-")[0])
    top, xy, fitted = paths(tab, min_s)
    ts = trackset(top, xy, start)
    out.mkdir(parents=True, exist_ok=True)
    ts.dump(str(out / "tracks.json"))
    print(json.dumps(fitted, ensure_ascii=False))
    print(f"{len(top)} people over {xy.shape[1] / RATE / 60:.1f} min -> {out / 'tracks.json'}")
    print("   person: shown | km | top speed m/s | sprints")
    for p in ts.players:
        print(f"   {p.id:5d}: {p.stats['seen_ratio']:.2f} | {p.stats['distance_m'] / 1000:.2f} | {p.stats['max_speed_ms']:.1f} | {p.stats['sprints']}")
    print(f"   all: {sum(p.stats['distance_m'] for p in ts.players) / 1000:.1f} km")


if __name__ == "__main__":
    main()
