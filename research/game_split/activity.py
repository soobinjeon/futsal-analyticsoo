"""Game splitting (docs/redesign.md, step 0): per minute, the people on the court (per camera, conf >= 0.5) and how
fast they move (median step to the nearest position one second later), from sweep.py's boxes.

    python research/game_split/activity.py OUT_DIR MATCH
"""
import sys
from pathlib import Path
import numpy as np
from futsal import paths
from futsal.detect import person as detect
from futsal.geometry.court import Court
from futsal.geometry.homography import calibration_at
from futsal.pipeline.match import load_team_calibration

out, match = Path(sys.argv[1]), sys.argv[2]
court = Court()
vids = sorted(str(p) for p in (paths.videos() / match).glob("*_sync.mp4"))
rows = {}
for i, v in enumerate(vids):
    dets, _ = detect.load(str(out / f"{match}_cam{i + 1}.json"))
    cal = load_team_calibration(i + 1, v, log=lambda m: None)
    by = {}
    for d in dets:
        if d.conf >= 0.5:
            by.setdefault(int(round(d.t)), []).append((d.u, d.v))
    pos = {}
    for t, uv in by.items():
        xy = calibration_at(cal, float(t)).to_pitch(np.array(uv, float))
        xy = xy[np.isfinite(xy).all(1)]
        pos[t] = xy[court.contains(xy, 0.0)]
    T = max(pos)
    n = np.array([len(pos.get(t, ())) for t in range(T + 1)], float)
    sp = np.full(T + 1, np.nan)
    for t in range(T):
        a, b = pos.get(t), pos.get(t + 1)
        if a is not None and b is not None and len(a) >= 3 and len(b) >= 3:
            sp[t] = np.median(np.linalg.norm(a[:, None] - b[None], axis=2).min(1))
    rows[i] = (n, sp)
T = min(len(r[0]) for r in rows.values())
print(f"{match}  min | people in court cam1 cam2 | median speed m/s cam1 cam2")
for lo in range(0, T, 60):
    s = slice(lo, lo + 60)
    v = [np.nanmedian(rows[i][1][s]) for i in rows]
    print(f"{lo // 60:3d} | {np.median(rows[0][0][s]):4.0f} {np.median(rows[1][0][s]):4.0f} | " + " ".join(f"{x:4.1f}" for x in v) + "  " + "#" * int(round(np.mean(v) * 10)))
