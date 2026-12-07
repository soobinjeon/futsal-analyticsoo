"""The games of a recording, told by the ball: where the path has no place for a long time nobody plays.

    python research/ball3d/games.py PATH.npz PTS2.npy [--gap 60] [--least 120] [--from S]

PATH.npz is path.py's file (the ball's place per cam2 frame), PTS2.npy cam2's frame times. A recording of an
evening has several games with breaks between them, and the people change over a break: who is who is kept within
a game only (docs/redesign.md). During a game the path has the ball's place most of the time, and the longest
stretches without one are a few seconds to half a minute (a ball out of play, a ball nobody found). A stretch of
GAP seconds or more without a place is a break (12/3: the court is empty in both such stretches, by the picture).
What lies between two breaks is a game if it lasts LEAST seconds or more (somebody kicking a ball about in the
break is not one).

Printed per game: its start and end on cam2's clock and on cam1's (the path file's clocks' difference), its length,
and the share of its frames with a place. --from: the recording before S seconds of cam2 is not looked at (a
warm-up with several balls).
"""
import sys

import numpy as np

GAP_S, LEAST_S = 60.0, 120.0


def games(t: np.ndarray, placed: np.ndarray, gap_s: float = GAP_S, least_s: float = LEAST_S) -> list:
    """[(start, end, share of the frames with a place)] of the games: t (n,) the frames' times, placed (n,) bool."""
    k = np.flatnonzero(placed)
    if not len(k):
        return []
    cut = np.flatnonzero(np.diff(t[k]) >= gap_s)                     # a break after the place k[cut]
    first, last = np.r_[k[0], k[cut + 1]], np.r_[k[cut], k[-1]]
    return [(float(t[a]), float(t[b]), float(placed[a:b + 1].mean())) for a, b in zip(first, last) if t[b] - t[a] >= least_s]


def main():
    a = sys.argv[1:]
    opt = {"--gap": GAP_S, "--least": LEAST_S, "--from": 0.0}
    for k in list(opt):
        if k in a:
            i = a.index(k)
            opt[k], a = float(a[i + 1]), a[:i] + a[i + 2:]
    p, t2 = np.load(a[0]), np.load(a[1])
    placed = np.zeros(len(t2), bool)
    placed[p["frame"][np.isfinite(p["xyz"][:, 0])]] = True
    placed &= t2 >= opt["--from"]
    shift = float(p["shift"])
    found = games(t2, placed, opt["--gap"], opt["--least"])
    print(f"{len(found)} game(s): stretches of {opt['--gap']:.0f} s or more without the ball's place are breaks; cam1 = cam2 + {shift:.3f} s")
    for i, (t0, t1, share) in enumerate(found):
        print(f"   game {i + 1}: cam2 {t0:7.1f} - {t1:7.1f} s (cam1 {t0 + shift:7.1f} - {t1 + shift:7.1f} s), {(t1 - t0) / 60:4.1f} min, the ball's place in {share:.0%} of its frames")


if __name__ == "__main__":
    main()
