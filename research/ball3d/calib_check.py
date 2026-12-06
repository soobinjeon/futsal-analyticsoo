"""Do the two cameras' calibrations agree? Told by the ball, stretch by stretch of each camera's calibration.

    python research/ball3d/calib_check.py VIDEO1 VIDEO2 CHAIN.npz [--min 150] [--every S]

CHAIN.npz is game.py's (the ball's boxes in both cameras at the same moments, and the clocks' difference it was made
with). VIDEO1 / VIDEO2 are the match's videos, for the calibrations.

A court that lies on the white lines of its picture can still be wrong: where every line of the picture is level
(the middle of the picture of a phone in a corner: halfway line, far sideline), a court pushed along them has the
same lines under it. The other camera sees that place from another side, and the ball is in both pictures at once:
its two rays pass each other at 3 to 4 cm (median over the chain) where both courts are right, 10/8, 11/3 and 12/3.

For every stretch of each camera's calibration (calib_cam<N>.json's segments, on the video's own clock):
  rows       the chain's frames in it
  as it is   the distance at which the two rays pass (median)
  pushed     the push (dx, dy) px of this camera's picture under its court that makes them pass nearest (a grid of
             STEP px within REACH), and the distance then
  "look"     when the distance is FINE_M or more and a push of PUSH px or more brings it under HALF of that: this
             stretch of this camera, or the other camera at that time, has its court beside where it is. (Under
             FINE_M a push still lowers the distance, on every recording: it then fits the cameras' centres and
             the lens, not a court that slid.)
Which camera it is the table does not say by itself: a push of either one brings the rays together. The stretches
do: the distance jumps where one camera's stretch ends and the other's goes on (12/3, 2697 s of cam2: 3.9 cm before,
15 cm after, cam1 one stretch throughout and its background unmoved). --every S cuts long stretches into parts of
S seconds, to see a jump inside one.

What to do with a stretch that is off: futsal.calib.chain MATCH CAM --redo T carries the court of a neighbouring
stretch over the camera's turn (12/3 cam2: 15 cm -> 3 cm), or a new anchor (line_anchor's "more").

The chain was made with these calibrations: pairs whose rays pass further than game.py's --meet (0.5 m) are not in
it. A stretch that is far off has few rows, or none (under --min: no line); a chain made with a larger --meet shows
it. A camera thought to stand at another height than it does spoils this check (12/1: every stretch asked for a
push): run centres.py first, which measures the heights from the same balls.
"""
import sys

import numpy as np

import agree
import game

REACH, STEP = (24.0, 10.0), 2.0      # px either way in x and y, and how fine
PUSH, HALF, FINE_M = 6.0, 0.5, 0.06


def stretches(cam, every: float | None = None) -> list:
    """[(t0, t1, source)] of the camera's calibration on the video's clock; long ones in parts of `every` seconds."""
    out = []
    ends = list(cam.starts[1:]) + [np.inf]
    for t0, t1, c in zip(cam.starts, ends, cam.cals):
        if not getattr(c, "resolved", True):
            continue
        seg = tuple((getattr(c, "team", None) or {}).get("segment_s") or (float(t0), float(t1)))
        src = (getattr(c, "team", None) or {}).get("source", "")
        if out and out[-1][3] == seg:
            out[-1][1] = float(t1)
        else:
            out.append([float(t0), float(t1), src, seg])
    cut = []
    for t0, t1, src, _ in out:
        if every and np.isfinite(t1) and t1 - t0 > 1.5 * every:
            marks = np.arange(t0, t1, every)
            cut += [(float(a), float(min(a + every, t1)) if a + 2 * every <= t1 else float(t1), src) for a in marks if a + every <= t1 or a == marks[0]]
        else:
            cut.append((t0, t1, src))
    return cut


def floor(cam, uv: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """The floor points (n, 2) of the picture points uv (n, 2) at the times ts (n,)."""
    idx = np.maximum(np.searchsorted(cam.starts, ts, side="right") - 1, 0)
    out = np.full((len(ts), 2), np.nan)
    for k in np.unique(idx):
        m = idx == k
        out[m] = cam.cals[k].to_pitch(uv[m])
    return out


def misses(cams: dict, t: np.ndarray, u1: np.ndarray, u2: np.ndarray, shift: float, d1=(0.0, 0.0), d2=(0.0, 0.0)) -> np.ndarray:
    """How far the two rays of every row pass from each other (m), with the pictures pushed d1 / d2 px."""
    p1, p2 = floor(cams["cam1"], u1 + d1, t + shift), floor(cams["cam2"], u2 + d2, t)
    return np.linalg.norm(agree.rays.meet(cams["cam1"].C, p1, cams["cam2"].C, p2)[1], axis=-1)


def best_push(cams: dict, t, u1, u2, shift: float, which: str) -> tuple:
    """(dx, dy, median miss) of the push of camera `which`'s picture that makes the rays pass nearest."""
    found = None
    for dx in np.arange(-REACH[0], REACH[0] + 1e-9, STEP):
        for dy in np.arange(-REACH[1], REACH[1] + 1e-9, STEP):
            d = (dx, dy)
            m = float(np.nanmedian(misses(cams, t, u1, u2, shift, d, (0.0, 0.0)) if which == "cam1" else misses(cams, t, u1, u2, shift, (0.0, 0.0), d)))
            if found is None or m < found[2] - 1e-9 or (abs(m - found[2]) <= 1e-9 and abs(dx) + abs(dy) < abs(found[0]) + abs(found[1])):
                found = (float(dx), float(dy), m)
    return found


def check(cams: dict, t, u1, u2, shift: float, least: int = 150, every: float | None = None) -> dict:
    """{camera: [(t0, t1, source, rows, miss as it is, dx, dy, miss pushed, look)]}; stretches with fewer rows than
    `least` have only the first four."""
    out = {}
    for which in ("cam1", "cam2"):
        own = t + shift if which == "cam1" else t
        rows = []
        for t0, t1, src in stretches(cams[which], every):
            k = np.flatnonzero((own >= t0) & (own < t1))
            if len(k) < least:
                rows.append((t0, t1, src, len(k)))
                continue
            now = float(np.nanmedian(misses(cams, t[k], u1[k], u2[k], shift)))
            dx, dy, m = best_push(cams, t[k], u1[k], u2[k], shift, which)
            rows.append((t0, t1, src, len(k), now, dx, dy, m, bool(now >= FINE_M and max(abs(dx), abs(dy)) >= PUSH and m < HALF * now)))
        out[which] = rows
    return out


def main():
    a = sys.argv[1:]
    opt = {"--min": 150.0, "--every": None}
    for k in list(opt):
        if k in a:
            i = a.index(k)
            opt[k], a = float(a[i + 1]), a[:i] + a[i + 2:]
    c = np.load(a[2])
    t, shift = c["t"], float(c["shift"])
    cams = {name: game.Camera(i + 1, a[i]) for i, name in enumerate(game.CAMS)}
    table = check(cams, t, agree.centre(c["box1"]), agree.centre(c["box2"]), shift, int(opt["--min"]), opt["--every"])
    print(f"{len(t)} rows of the chain, cam1 = cam2 + {shift:.3f} s; the rays pass at {100 * float(np.nanmedian(c['miss'])):.1f} cm (median) in the chain as it was made")
    for which, rows in table.items():
        print(f"{which}: stretch (s of its own video), rows, the rays' distance as it is, the best push of its picture, the distance then")
        for r in rows:
            end = f"{r[1]:8.1f}" if np.isfinite(r[1]) else "     end"
            if len(r) == 4:
                print(f"   {r[0]:8.1f} - {end}  {r[2]:<10s} {r[3]:6d}")
            else:
                print(f"   {r[0]:8.1f} - {end}  {r[2]:<10s} {r[3]:6d}  {100 * r[4]:5.1f} cm  ({r[5]:+3.0f}, {r[6]:+3.0f}) px  {100 * r[7]:5.1f} cm" + ("   look" if r[8] else ""))


if __name__ == "__main__":
    main()
