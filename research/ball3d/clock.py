"""How far apart the two cameras' clocks are, from the ball: the shift at which the two rays of the ball meet best.

    python research/ball3d/clock.py VIDEO1 VIDEO2 CAM1.csv CAM2.csv PTS1.npy PTS2.npy --around S
                                    [--span 1.0] [--step 0.05] [--from 0] [--to END] [--low 0.3] [--meet 0.5]

The arguments are game.py's. --around is the clock difference to look around (cam1's clock less cam2's, in seconds:
the audio offset of sync.json for raw videos, 0 for start-aligned copies), --span how far on either side, --step
how fine. For every shift: in how many of cam2's frames a pair of candidates has rays that pass within --meet
metres of one another (game.found_pairs), and among the frames with fast candidates (the best pair's box in cam2
moved FAST px or more since the frame before) how many have a pair and how near the rays pass (median).

A ball at rest meets at any shift, so the count over all frames is flat near the answer; a ball in flight at 10 m/s
is 0.5 m off after 0.05 s. The fast frames decide: the last line is "best shift S" by their count (ties: the lower
median). A second run with a smaller --span and --step around it gives the hundredths.
"""
import sys

import numpy as np

import agree
import game

FAST = 12.0      # px a frame in cam2: about 6 m/s at mid court


def scan(cams: dict, t1, b1, t2, b2, k0: int, k1: int, shifts, meet: float) -> list:
    """[(shift, frames with a pair, fast frames with a pair, median miss of those in m)]."""
    out = []
    for s in shifts:
        found = game.found_pairs(cams, t1, b1, t2, b2, k0, k1, float(s), meet)
        best = [max(f, key=lambda it: it[1]) if f else None for f in found]
        fast = []
        for a, b in zip(best[:-1], best[1:]):
            if a is not None and b is not None:
                move = np.linalg.norm(agree.centre(b[2][1][None])[0] - agree.centre(a[2][1][None])[0])
                if move >= FAST:
                    fast.append(b[2][2])
        out.append((float(s), sum(b is not None for b in best), len(fast), float(np.median(fast)) if fast else float("nan")))
    return out


def main():
    a = sys.argv[1:]
    opt = {"--around": 0.0, "--span": 1.0, "--step": 0.05, "--from": 0.0, "--to": None, "--low": 0.3, "--meet": 0.5}
    for k in list(opt):
        if k in a:
            i = a.index(k)
            opt[k], a = float(a[i + 1]), a[:i] + a[i + 2:]
    videos, lists, pts = a[0:2], [x.split(",") for x in a[2:4]], [np.load(p) for p in a[4:6]]
    (t1, b1), (t2, b2) = (game.results(lists[i], pts[i], opt["--low"]) for i in range(2))
    k0 = int(np.searchsorted(t2, opt["--from"]))
    k1 = int(np.searchsorted(t2, opt["--to"])) if opt["--to"] is not None else len(t2)
    cams = {c: game.Camera(i + 1, videos[i]) for i, c in enumerate(game.CAMS)}
    shifts = opt["--around"] + np.arange(-opt["--span"], opt["--span"] + 1e-9, opt["--step"])
    rows = scan(cams, t1, b1, t2, b2, k0, k1, shifts, opt["--meet"])
    print(f"cam2 frames {k0}..{k1}; shift (cam1 - cam2, s): frames with a pair, fast frames with a pair, their rays' distance (median)")
    for s, n, nf, miss in rows:
        print(f"   {s:10.3f}: {n:7d} {nf:6d}  {miss:.3f} m")
    best = max(rows, key=lambda r: (r[2], -r[3] if r[3] == r[3] else 0.0))
    print(f"best shift {best[0]:.3f}")


if __name__ == "__main__":
    main()
