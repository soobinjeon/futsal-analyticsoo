"""Game splitting (docs/redesign.md, step 0): where play stops in a recording, as candidates for game boundaries.

    python research/game_split/propose.py OUT_DIR MATCH [--sheets]        (OUT_DIR of sweep.py)

Per second and camera, from the boxes with conf >= 0.5 whose foot point is on the court: how many people there are,
and how fast they move (median step to the nearest position one second later). Both are averaged over the cameras
and smoothed with a median over +-SMOOTH s. Play has stopped where the speed is below FRACTION of the recording's
typical (median) speed, or the number of people below FRACTION of the typical number (they left the court; the speed
is not measured there). Stretches of at least MIN_S seconds are printed, neighbours closer than JOIN_S joined; a
person decides which of them is a boundary between games. --sheets writes OUT_DIR/<match>_stop_<mmss>.jpg per stop:
both cameras 60 s before, at the start, at the end and 60 s after (shows people: keep it out of the repository).

Not used: the people's clothes colours before and after a stop. On 11/03 that measure follows the light (dusk, the
floodlights at 47 min) and stays flat over the 37-minute stop where the teams were made anew.
"""
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np

from futsal import paths
from futsal.detect import person as detect
from futsal.geometry.court import Court
from futsal.geometry.homography import calibration_at
from futsal.pipeline.match import load_team_calibration

SMOOTH, FRACTION, MIN_S, JOIN_S = 15, 0.5, 10, 20


def activity(out: Path, match: str, vids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed people on the court and their speed (m/s), per second."""
    court, per_cam = Court(), []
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
        T = max(pos) + 1
        n, sp = np.array([len(pos.get(t, ())) for t in range(T)], float), np.full(T, np.nan)
        for t in range(T - 1):
            a, b = pos.get(t), pos.get(t + 1)
            if a is not None and b is not None and len(a) >= 3 and len(b) >= 3:
                sp[t] = np.median(np.linalg.norm(a[:, None] - b[None], axis=2).min(1))
        per_cam.append((n, sp))
    T = min(len(n) for n, _ in per_cam)
    smooth = lambda x: np.array([np.nanmedian(x[max(0, t - SMOOTH):t + SMOOTH + 1]) for t in range(T)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)               # seconds no camera has a speed for
        return (smooth(np.mean([n[:T] for n, _ in per_cam], 0)), smooth(np.nanmean([s[:T] for _, s in per_cam], 0)))


def stops(n: np.ndarray, sp: np.ndarray) -> list[tuple[int, int, float, float]]:
    """(first second, last second, slowest speed, fewest people) of every stop."""
    low = (sp < FRACTION * np.nanmedian(sp)) | (n < FRACTION * np.nanmedian(n))
    runs, t = [], 0
    while t < len(low):
        if low[t]:
            e = t
            while e + 1 < len(low) and low[e + 1]:
                e += 1
            if runs and t - runs[-1][1] <= JOIN_S:
                runs[-1][1] = e
            else:
                runs.append([t, e])
            t = e + 1
        else:
            t += 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return [(a, b, float(np.nanmin(sp[a:b + 1])), float(n[a:b + 1].min())) for a, b in runs if b - a + 1 >= MIN_S]


def sheet(path: Path, vids: list[str], times: list[int]):
    rows = []
    for t in times:
        row = []
        for v in vids:
            cap = cv2.VideoCapture(v)
            cap.set(cv2.CAP_PROP_POS_MSEC, max(t, 0) * 1000)
            ok, f = cap.read()
            cap.release()
            f = cv2.resize(f, (960, 540)) if ok else np.zeros((540, 960, 3), np.uint8)
            cv2.putText(f, f"{t // 60}:{t % 60:02d}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            row.append(f)
        rows.append(np.hstack(row))
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


def main():
    out, match = Path(sys.argv[1]), sys.argv[2]
    vids = sorted(str(p) for p in (paths.videos() / match).glob("*_sync.mp4"))
    n, sp = activity(out, match, vids)
    mmss = lambda t: f"{t // 60}:{t % 60:02d}"
    print(f"{match}: {mmss(len(n))} long, typically {np.nanmedian(n):.1f} people on the court per camera moving "
          f"{np.nanmedian(sp):.2f} m/s; play stops (either below {FRACTION} x typical for >= {MIN_S} s):")
    for a, b, slow, few in stops(n, sp):
        print(f"  {mmss(a)} - {mmss(b)}   {b - a + 1:4d} s   slowest {slow:.2f} m/s, fewest people {few:.1f}")
        if "--sheets" in sys.argv:
            sheet(out / f"{match}_stop_{a // 60:02d}{a % 60:02d}.jpg", vids, [a - 60, a, b, b + 60])


if __name__ == "__main__":
    main()
