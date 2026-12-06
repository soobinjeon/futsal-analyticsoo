"""Where the ball's path loses the ball for more than a second: what was the ball doing, and was a player there?
(docs/ball-3d.md section 10, "the ball against the players")

    python research/ball3d/lost.py PATH.npz TRACKS.json

PATH.npz is path.py's (cam2's clock), TRACKS.json the players' places of research/inview/game.py
(futsal.analytics.tracks; its clock is cam1's, which the synchronised videos share with cam2 to a few hundredths
of a second). Only the part of the path inside the tracks' time is looked at.

1  How near the nearest player is to the ball on the floor, with the players' clock moved a little: the two
   results were made apart from each other, and this is the first time they are laid on each other.
2  The stretches of more than LONG seconds without a place, by what the ball was doing when it was last placed
   (the first that holds):
     in the air      the last place is HIGH or more off the floor, or one camera saw it flying in the stretch
     fast            it moved at more than FAST m/s
     at a player     a player was within NEAR m
     at the lines    it was within EDGE m of the lines or outside them
     lying           it moved at less than SLOW m/s
   and how often the player who was nearest when it went is near where it comes back (a ball that is kept).
"""
import json
import sys

import numpy as np

LONG = 1.0
HIGH, FLYING = 0.3, 0.3          # off the floor (m); this share of the stretch seen flying by one camera
FAST, SLOW = 6.0, 1.0            # m/s, over the last STEP placed frames (within STEP_S)
STEP, STEP_S = 4, 0.4
NEAR, EDGE = 1.5, 1.0            # m
AHEAD = 0.2                      # the players' places are taken this much later than the ball's (part 1)
COURT = (40.0, 20.0)
KINDS = ("in the air", "fast", "at a player", "at the lines", "lying", "other")


def people(path: str) -> tuple[np.ndarray, float]:
    """(places (frames, people, 2), NaN where a person is not seen; frames a second) of a tracks.json."""
    d = json.loads(open(path, encoding="utf-8").read())
    xy = np.array([[[np.nan if v is None else v for v in p[k]] for k in ("x", "y")] for p in d["players"]], float)
    return xy.transpose(2, 0, 1), float(d["fps"])


def nearest(P: np.ndarray, fps: float, ts: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the distance to the nearest person (n,), inf where nobody is seen; who (n,)) for the places xy (n, 2) at ts."""
    d = np.linalg.norm(P[np.clip(np.round(ts * fps).astype(int), 0, len(P) - 1)] - xy[:, None], axis=2)
    d = np.where(np.isfinite(d), d, np.inf)
    return d.min(1), d.argmin(1)


def kind(z: float, flying: float, speed: float, player: float, edge: float) -> str:
    """What the ball was doing when it was last placed (the module's list)."""
    if z >= HIGH or flying > FLYING:
        return KINDS[0]
    if speed > FAST:
        return KINDS[1]
    if player < NEAR:
        return KINDS[2]
    if edge < EDGE:
        return KINDS[3]
    return KINDS[4] if speed < SLOW else KINDS[5]


def main():
    path, (P, fps) = np.load(sys.argv[1]), people(sys.argv[2])
    m = path["t"] < len(P) / fps
    t, X, how = path["t"][m], path["xyz"][m], path["how"][m]
    ok = np.isfinite(X[:, 0])
    tp, Xp = t[ok], X[ok]
    print(f"{len(P) / fps:.0f} s of {P.shape[1]} players; the ball has a place in {ok.sum() / (len(P) / fps * 30):.1%} of the frames")
    floor = Xp[:, 2] < HIGH
    print("1  the nearest player to the ball on the floor (m, median; within 1 m; within 1.5 m), the players' clock moved by:")
    for ahead in (-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4):
        d = nearest(P, fps, tp[floor] + ahead, Xp[floor, :2])[0]
        print(f"   {ahead:+.1f} s: {np.median(d):.2f}, {(d < 1).mean():.0%}, {(d < 1.5).mean():.0%}")
    gaps = np.flatnonzero(np.diff(tp) > LONG)
    rows, kept = {k: [] for k in KINDS}, 0
    for g in gaps:
        ta, tb = tp[g], tp[g + 1]
        back = g - STEP
        speed = np.linalg.norm(Xp[g, :2] - Xp[back, :2]) / (ta - tp[back]) if back >= 0 and ta - tp[back] <= STEP_S else np.nan
        inside = (t > ta) & (t < tb)
        flying = np.isin(how[inside], (3, 4)).sum() / ((tb - ta) * 30)
        d0, who = nearest(P, fps, np.array([ta + AHEAD]), Xp[g:g + 1, :2])
        edge = min(Xp[g, 0], COURT[0] - Xp[g, 0], Xp[g, 1], COURT[1] - Xp[g, 1])
        rows[kind(Xp[g, 2], flying, speed, d0[0], edge)].append((tb - ta, np.linalg.norm(Xp[g + 1, :2] - Xp[g, :2])))
        there = P[min(int(round((tb + AHEAD) * fps)), len(P) - 1), who[0]]
        kept += bool(d0[0] < 2.0 and np.linalg.norm(there - Xp[g + 1, :2]) < 2.0)
    total = sum(r[0] for v in rows.values() for r in v)
    print(f"2  {len(gaps)} stretches of more than {LONG:.0f} s without a place: {total:.0f} s, {total / (len(P) / fps):.1%} of the time. When it was last placed the ball was:")
    for k in KINDS:
        v = np.array(rows[k]).reshape(-1, 2)
        if len(v):
            print(f"   {k:13s} {len(v):3d} stretches, {v[:, 0].sum():4.0f} s ({v[:, 0].sum() / total:.0%}), {np.median(v[:, 0]):.1f} s long (median), "
                  f"the ball comes back {np.median(v[:, 1]):.1f} m away")
    print(f"   the player nearest when the ball went (within 2 m) is within 2 m of where it comes back: {kept} of {len(gaps)}")


if __name__ == "__main__":
    main()
