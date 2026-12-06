"""What the ball is doing in every frame of its path, and who touches it (docs/ball-3d.md section 13).

    python research/ball3d/states.py PATH.npz TRACKS.json OUT.npz

PATH.npz is path.py's (cam2's clock), TRACKS.json the players' places of research/inview/game.py (lost.py reads
it the same way). Only the part of the path inside the tracks' time is looked at.

1  The state of every frame of cam2 (STATES; the first that holds):
     unseen   the path has no place and no camera sees the ball flying
     air      HIGH or more off the floor, or seen flying by one camera without a place
     out      more than OUT m outside the lines
     player   within HOLD m of a player
     rolling  moving at SLOW m/s or more
     lying    slower
   Read frame by frame the states flicker (a rolling ball crosses a player's HOLD circle for two frames, the
   height passes HIGH and comes back): a stretch shorter than LEAST s is given to the longer of its two
   neighbours, the shortest stretch first (settle()). The frame's own reading is kept as `raw`.
2  Touches. On the floor the ball goes straight between two touches: a line is fitted to the W frames before a
   frame and one to the W frames after it (at least FEW of them placed, on the floor, and within FIT m of the
   line), and where the two velocities differ by DV m/s or more, at the frame where they differ most within
   APART s, something has changed the ball's way: a kink. A kink with a player within REACH m of the ball (at
   the kink or up to LATE s after it: the player's place is between the feet, and the foot arrives first) is that
   player's touch; the others have no player (a post, the fence, somebody who is not among the tracked people,
   or a place that is wrong).
3  Who has the ball: touches of one player no more than KEEP s apart are one spell; from the last touch of a
   spell to the first touch of the next player's the ball goes from one to the other (a pass or a ball won: the
   tracks have no teams yet).

OUT.npz: names (STATES), frame, t, state (index into names, settled), raw (before settling), who (the player's id
in `player` frames, else -1; where such a frame has no place, the player of the frame before), near (m to the
nearest player, inf with none) per frame of cam2 in the tracks' time; touch_frame, touch_t, touch_who (-1: no
player), touch_dv, touch_xy; spell_who, spell_t0, spell_t1, spell_touches; move_from, move_to, move_t0, move_t1,
move_m (straight from touch to touch).
"""
import json
import sys

import numpy as np

import lost

STATES = ("unseen", "air", "out", "player", "rolling", "lying")
HIGH, OUT, HOLD, SLOW = 0.3, 0.3, 1.0, 1.0
LEAST = 0.3
W, FEW, FIT, DV, APART = 9, 5, 0.15, 3.0, 0.3
REACH, LATE, KEEP = 1.2, 0.2, 3.0
COURT = (40.0, 20.0)


def outside(xy: np.ndarray) -> np.ndarray:
    """How far (m) each place is outside the lines, 0 inside."""
    d = np.maximum(np.maximum(-xy, xy - COURT), 0.0)
    return np.linalg.norm(d, axis=1)


def speed(t: np.ndarray, xy: np.ndarray, step: int = 2) -> np.ndarray:
    """m/s on the floor plan from the places `step` frames before and after, NaN where one of them is missing."""
    out = np.full(len(t), np.nan)
    out[step:-step] = np.linalg.norm(xy[2 * step:] - xy[:-2 * step], axis=1) / (t[2 * step:] - t[:-2 * step])
    return out


def stretches(mask: np.ndarray) -> np.ndarray:
    """(k, 2) the first frame and the frame after the last of every run of True."""
    edge = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return edge.reshape(-1, 2)


def state(xyz: np.ndarray, flying: np.ndarray, near: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The index into STATES of every frame: xyz (n, 3) NaN without a place, flying (n,) seen in the air by one
    camera without a place, near (n,) m to the nearest player, v (n,) m/s (NaN counts as slow)."""
    has = np.isfinite(xyz[:, 0])
    z = np.where(has, xyz[:, 2], 0.0)
    out = np.full(len(xyz), STATES.index("lying"))
    out[has & (np.nan_to_num(v) >= SLOW)] = STATES.index("rolling")
    out[has & (near <= HOLD)] = STATES.index("player")
    out[has & (outside(np.nan_to_num(xyz[:, :2])) > OUT)] = STATES.index("out")
    out[(has & (z >= HIGH)) | (~has & flying)] = STATES.index("air")
    out[~has & ~flying] = STATES.index("unseen")
    return out


def settle(s: np.ndarray, t: np.ndarray, least: float = LEAST) -> np.ndarray:
    """The states (n,) at the times t with every stretch shorter than `least` s given to the longer of its two
    neighbours, the shortest stretch first: what is left are stretches of `least` s or more (or one stretch)."""
    edge = np.r_[t, 2 * t[-1] - t[-2]]                                  # a frame lasts until the next
    cut = np.r_[0, np.flatnonzero(np.diff(s)) + 1, len(s)]
    runs = [[int(s[a]), int(a), int(b)] for a, b in zip(cut[:-1], cut[1:])]      # state, first frame, the frame after the last
    took = [float(edge[b] - edge[a]) for _, a, b in runs]
    while len(runs) > 1 and min(took) < least:
        i = took.index(min(took))
        j = max((j for j in (i - 1, i + 1) if 0 <= j < len(runs)), key=lambda j: took[j])
        runs[j][1:] = min(runs[j][1], runs[i][1]), max(runs[j][2], runs[i][2])
        del runs[i], took[i]
        k = max(i - 1, 0)
        if k + 1 < len(runs) and runs[k][0] == runs[k + 1][0]:           # the two sides of what went are one stretch now
            runs[k][2] = runs[k + 1][2]
            del runs[k + 1], took[k + 1]
        for m in {k, min(i, len(runs) - 1), j if j < i else j - 1} & set(range(len(runs))):
            took[m] = float(edge[runs[m][2]] - edge[runs[m][1]])
    out = s.copy()
    for st, a, b in runs:
        out[a:b] = st
    return out


def line(t: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, float] | None:
    """(velocity (2,), the worst distance of a place from the line) of the least-squares line through the places
    that are there; None with fewer than FEW."""
    ok = np.isfinite(xy[:, 0])
    if ok.sum() < FEW:
        return None
    A = np.column_stack([t[ok], np.ones(ok.sum())])
    sol = np.linalg.lstsq(A, xy[ok], rcond=None)[0]
    return sol[0], float(np.linalg.norm(A @ sol - xy[ok], axis=1).max())


def kinks(t: np.ndarray, xy: np.ndarray) -> list:
    """[(frame, dv m/s, velocity before, velocity after)] where the ball's way on the floor changes (part 2). t
    (n,) and xy (n, 2) per frame, NaN where the ball has no place on the floor."""
    found = []
    for k in range(W + 1, len(t) - W - 1):
        if not np.isfinite(xy[k, 0]):
            continue
        a, b = line(t[k - W:k], xy[k - W:k]), line(t[k + 1:k + W + 1], xy[k + 1:k + W + 1])
        if a is None or b is None or a[1] > FIT or b[1] > FIT:
            continue
        dv = float(np.linalg.norm(b[0] - a[0]))
        if dv >= DV:
            found.append((k, dv, a[0], b[0]))
    out = []
    for it in sorted(found, key=lambda it: -it[1]):                   # the strongest first, the others near it are the same kink
        if all(abs(t[it[0]] - t[o[0]]) > APART for o in out):
            out.append(it)
    return sorted(out, key=lambda it: it[0])


def touched(P: np.ndarray, fps: float, t: float, xy: np.ndarray) -> tuple[int, float]:
    """(the row of the player who touches a ball at xy at the time t, -1 for none; m to the nearest player then)."""
    ts = t + np.arange(0.0, LATE + 1e-9, 1.0 / fps)
    d, who = lost.nearest(P, fps, ts, np.repeat(xy[None], len(ts), 0))
    i = int(d.argmin())
    return (int(who[i]) if d[i] <= REACH else -1), float(d[0])


def spells(t: np.ndarray, who: np.ndarray) -> tuple[list, list]:
    """([(player, first touch, last touch, touches)] of touches no more than KEEP s apart, [(spell, next spell)]
    where the ball goes from one player to another) of the touches at t (rising) by `who` (-1 ignored); the
    touches are indices into t."""
    runs = []
    for i in np.flatnonzero(who >= 0):
        if runs and runs[-1][0] == who[i] and t[i] - t[runs[-1][2]] <= KEEP:
            runs[-1][2:] = int(i), runs[-1][3] + 1
        else:
            runs.append([int(who[i]), int(i), int(i), 1])
    moves = [(a, a + 1) for a in range(len(runs) - 1) if runs[a][0] != runs[a + 1][0]]
    return [tuple(r) for r in runs], moves


def main():
    path, (P, fps) = np.load(sys.argv[1]), lost.people(sys.argv[2])
    ids = [p["id"] for p in json.loads(open(sys.argv[2], encoding="utf-8").read())["players"]]
    m = path["t"] < len(P) / fps
    fr, how = path["frame"][m], path["how"][m]
    k0, n = int(fr.min()), int(fr.max() - fr.min()) + 1
    t = path["t"][m][0] + np.arange(n) * float(np.median(np.diff(path["t"][m]) / np.diff(fr)))    # every frame of cam2, seen or not
    xyz, flying = np.full((n, 3), np.nan), np.zeros(n, bool)
    xyz[fr - k0], t[fr - k0] = path["xyz"][m], path["t"][m]
    flying[fr[(how == 3) | (how == 4)] - k0] = True
    has = np.isfinite(xyz[:, 0])
    near, who = np.full(n, np.inf), np.full(n, -1)
    near[has], w = lost.nearest(P, fps, t[has], xyz[has, :2])
    v = speed(t, xyz[:, :2])
    raw = state(xyz, flying, near, v)
    s = settle(raw, t)
    held = s == STATES.index("player")
    who[has] = np.where(held[has], np.array(ids)[w], -1)
    for k in np.flatnonzero(held & ~has):                               # held but not seen: the player of the frame before
        who[k] = who[k - 1] if k and held[k - 1] else -1
    print(f"{n / 30:.0f} s, {P.shape[1]} players")
    print(f"1  the state of every frame, as read and with the stretches under {LEAST} s given to a neighbour:")
    for i, name in enumerate(STATES):
        r0, r1 = stretches(raw == i), stretches(s == i)
        print(f"   {name:8s} {(raw == i).mean():6.1%} of the time in {len(r0)} stretches -> {(s == i).mean():6.1%} in {len(r1)}"
              + (f", {np.median(r1[:, 1] - r1[:, 0]) / 30:.1f} s (median), longest {(r1[:, 1] - r1[:, 0]).max() / 30:.1f} s" if len(r1) else ""))
    print(f"   {int((raw != s).sum())} frames ({(raw != s).mean():.1%}) change their state")
    floor = np.where((has & (xyz[:, 2] < HIGH))[:, None], xyz[:, :2], np.nan)
    K = kinks(t, floor)
    T = [(k, dv, *touched(P, fps, float(t[k]), floor[k])) for k, dv, _, _ in K]
    tk, tw = np.array([t[k] for k, *_ in T]), np.array([q for _, _, q, _ in T])
    mins = n / 30 / 60
    print(f"2  kinks of the ball's way on the floor: {len(K)} ({len(K) / mins:.1f} a minute); a player within {REACH} m at {int((tw >= 0).sum())} of them "
          f"({(tw >= 0).mean():.0%}): touches, {(tw >= 0).sum() / mins:.1f} a minute")
    for lo, hi in ((DV, 5.0), (5.0, 8.0), (8.0, np.inf)):
        sel = [x for x in T if lo <= x[1] < hi]
        if sel:
            print(f"   change of {lo:.0f}-{hi:.0f} m/s: {len(sel)} kinks, a player within {REACH} m at {np.mean([x[2] >= 0 for x in sel]):.0%}, the nearest player at {np.median([x[3] for x in sel]):.2f} m (median)")
    per = {ids[q]: int((tw == q).sum()) for q in range(len(ids))}
    print("   touches by player:", ", ".join(f"{q}: {c}" for q, c in sorted(per.items(), key=lambda x: -x[1])))
    runs, moves = spells(tk, tw)
    length = np.array([tk[c] - tk[b] for _, b, c, _ in runs])
    print(f"3  spells of one player: {len(runs)} ({len(runs) / mins:.1f} a minute), {np.mean([r[3] for r in runs]):.1f} touches each, "
          f"{(length > 0).mean():.0%} with more than one touch (median {np.median(length[length > 0]) if (length > 0).any() else 0:.1f} s)")
    mv = [(runs[a][0], runs[b][0], tk[runs[a][2]], tk[runs[b][1]], float(np.linalg.norm(floor[T[runs[b][1]][0]] - floor[T[runs[a][2]][0]]))) for a, b in moves]
    took = np.array([x[3] - x[2] for x in mv])
    print(f"   from one player to another: {len(mv)} ({len(mv) / mins:.1f} a minute), {np.median(took):.1f} s and {np.median([x[4] for x in mv]):.1f} m (median); "
          f"within 3 s: {(took <= 3).sum()}")
    np.savez_compressed(sys.argv[3], names=np.array(STATES), frame=np.arange(n) + k0, t=t, state=s, raw=raw, who=who, near=near,
                        touch_frame=np.array([k + k0 for k, *_ in T]), touch_t=tk, touch_who=np.array([ids[q] if q >= 0 else -1 for q in tw]),
                        touch_dv=np.array([x[1] for x in T]), touch_xy=np.array([floor[k] for k, *_ in T]).reshape(-1, 2),
                        spell_who=np.array([ids[r[0]] for r in runs]), spell_t0=np.array([tk[r[1]] for r in runs]), spell_t1=np.array([tk[r[2]] for r in runs]),
                        spell_touches=np.array([r[3] for r in runs]),
                        move_from=np.array([ids[x[0]] for x in mv]), move_to=np.array([ids[x[1]] for x in mv]), move_t0=np.array([x[2] for x in mv]),
                        move_t1=np.array([x[3] for x in mv]), move_m=np.array([x[4] for x in mv]))
    print("->", sys.argv[3])


if __name__ == "__main__":
    main()
