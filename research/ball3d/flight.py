"""Flights in the chain: do they follow gravity, and can one camera place a flying ball? (docs/ball-3d.md section 11)

    python research/ball3d/flight.py VIDEO1 VIDEO2 CHAIN.npz

CHAIN.npz is game.py's.

1  The stretches of the chain off the floor (HIGH or more, frame after frame): how long they are, and what
   acceleration a free fit of position, velocity and acceleration gives. A ball in flight shows gravity; a ball
   that is carried, or a pair of two other things, does not.
2  The clean flights (of LONG frames or more, gravity seen) with one camera taken away for most of the flight:
   a parabola under gravity is fitted to what is left - frames with the place from both cameras ("anchors") and
   the rays of the one camera - and compared with the place from both cameras in the frames it did not get.
3  As if the chain ended at a frame off the floor and one camera went on alone (path.py's case): landing() looks
   for the frame at which that camera sees the ball come down, and the frames up to it are put on the arc from
   the chain's last place to there; the frames after it on the floor, or on the arc of a bounce (bounces()).
   Compared with the chain's place in those frames, and with putting every frame on the floor.

The arc: a flight under gravity is known from two places and their times alone. One end is the chain's place.
The other is a floor contact, and a ball on the floor is where its ray meets the floor - one camera is enough
for that. So for every later frame of the one camera "the ball lands here, now" is an arc with nothing left to
choose, and the frames between tell whether it is the right one: the camera's rays must pass it, and the chain's
places just before the end must lie on it.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agree  # noqa: E402
import game  # noqa: E402

G = np.array([0.0, 0.0, -9.81])
HIGH = 0.3                       # off the floor: this high (m) or more
LONG = 12                        # frames of a stretch that is looked at
FALLS = -6.0                     # a free fit's vertical acceleration under this (m/s2): a flight
CLEAN = 0.1                      # and the fit is within this (m, rms)
S_ANCHOR, S_PX = 0.1, 2.0        # how far an anchor (m) and a ray (px) may be off: the weights of the fit
MAX_AIR = 3.0                    # a landing is looked for this long after the chain's end (s)
WORST = 2.5                      # an arc is taken if places and rays are within this many S_ANCHOR / S_PX of it (rms)
SAME = (0.2, 5, 2)               # the chain's places before its end that are of the same flight: this high (m) or
                                 # more, frame after frame, at most this many; fewer than the last: no arc is looked for
BOUNCE = {"s": 1.5,              # an arc between two floor contacts of one camera: at most this long,
          "worst": 1.5,          # the rays within this many S_PX of it (rms),
          "line": 2.0,           # and this many times further from a straight roll between the two contacts,
          "low": 0.1,            # its top this high (m) or more,
          "less": 0.8,           # and at most this much of the top of the arc before it
          "rays": 5}             # with this many rays between the contacts


def runs(mask: np.ndarray, frames: np.ndarray) -> list:
    """[(first row, row after the last)] of the stretches of rows where mask holds and the frames follow each other."""
    out, i, n = [], 0, len(frames)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1] and frames[j + 1] == frames[j] + 1:
            j += 1
        out.append((i, j + 1))
        i = j + 1
    return out


def free_fit(ts: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, float]:
    """Place, velocity and acceleration (3, 3) that fit the places P (n, 3) at the times ts best, and the rms (m)."""
    A = np.stack([np.ones_like(ts), ts, 0.5 * ts ** 2], 1)
    sol, *_ = np.linalg.lstsq(A, P, rcond=None)
    return sol, float(np.sqrt(((A @ sol - P) ** 2).sum(1).mean()))


def parabola(sol: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """The places (n, 3) at the times ts of a flight that starts at sol[:3] with the velocity sol[3:]."""
    return sol[:3] + sol[3:] * ts[:, None] + 0.5 * G * ts[:, None] ** 2


def fit(ts: np.ndarray, anchors: list, rays: list, C: np.ndarray, f: float) -> np.ndarray:
    """The flight (start place and velocity, (6,)) under gravity through anchors [(row, place)] and past a camera's
    rays [(row, unit direction)] from its centre C. Both are linear in the six numbers; a ray's weight is one over
    the distance (a pixel is further across far away), found by doing it again."""
    sol = None
    for _ in range(4 if rays else 1):
        A, B = [], []
        for i, P in anchors:
            A.append(np.concatenate([np.eye(3), np.eye(3) * ts[i]], 1) / S_ANCHOR)
            B.append((P - 0.5 * G * ts[i] ** 2) / S_ANCHOR)
        for i, d in rays:
            far = np.linalg.norm(parabola(sol, ts[i:i + 1])[0] - C) if sol is not None else 20.0
            w = f / (max(far, 1.0) * S_PX)
            across = np.eye(3) - np.outer(d, d)                              # what is left of a vector across the ray
            A.append(across @ np.concatenate([np.eye(3), np.eye(3) * ts[i]], 1) * w)
            B.append(across @ (C - 0.5 * G * ts[i] ** 2) * w)
        sol, *_ = np.linalg.lstsq(np.concatenate(A), np.concatenate(B), rcond=None)
    return sol


def rays_of(cam, boxes: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Unit directions (n, 3) from the camera through the centres of its boxes at its times ts."""
    p = np.array([cam.floor(agree.centre(b[None, :4]), float(t))[0] for b, t in zip(boxes, ts)])
    d = np.concatenate([p, np.zeros((len(p), 1))], 1) - cam.C
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def arc(P0: np.ndarray, t0: float, P1: np.ndarray, t1: float, ts: np.ndarray) -> np.ndarray:
    """The places (n, 3) at the times ts of the flight under gravity that is at P0 at t0 and at P1 at t1."""
    ts = np.asarray(ts, float)[:, None]
    return P0 + (P1 - P0) * (ts - t0) / (t1 - t0) + 0.5 * G * (ts - t0) * (ts - t1)


def top(P0: np.ndarray, t0: float, P1: np.ndarray, t1: float) -> float:
    """The greatest height of that flight between the two."""
    return float(arc(P0, t0, P1, t1, np.linspace(t0, t1, 30))[:, 2].max())


def off_ray(P: np.ndarray, C: np.ndarray, F: np.ndarray, f: np.ndarray) -> np.ndarray:
    """How far (px) the places P (n, 3) are from the rays of the cameras at C (n, 3) through the places F (n, 3);
    f (n,) the cameras' focal lengths."""
    d = F - C
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    v = P - C
    return np.linalg.norm(v - d * (v * d).sum(1, keepdims=True), axis=1) / np.maximum(np.linalg.norm(v, axis=1), 1.0) * f


def same_flight(frame: np.ndarray, z: np.ndarray, j: int, step: int) -> np.ndarray:
    """The chain's rows just before row j (after it, step -1) that are of the flight row j is in (SAME)."""
    a = []
    while len(a) < SAME[1] and 0 <= j - step * (len(a) + 1) < len(frame):
        i = j - step * (len(a) + 1)
        if frame[i] != frame[j] - step * (len(a) + 1) or z[i] < SAME[0]:
            break
        a.append(i)
    return np.array(a, int)


def landing(t0: float, P0: np.ndarray, ta: np.ndarray, Pa: np.ndarray, tr: np.ndarray, Fr: np.ndarray, Cr: np.ndarray,
            fr: np.ndarray, last: tuple | None = None) -> tuple:
    """Where the flight that is at P0 at t0 ends: (the number of the ray at which the ball is on the floor, or
    len(tr) for `last`, or None; how far places and rays are from that arc, in S_ANCHOR and S_PX, rms).
    ta, Pa: the chain's other places of the same flight. tr, Fr, Cr, fr: one camera's frames after t0 in order
    away from it - their times, the places where their rays meet the floor, the camera's centre and focal length
    for each. last: (time, place) of the chain's next place, where the flight may end instead."""
    best, ends = (None, WORST), [(j, tr[j], Fr[j]) for j in range(len(tr))] + ([(len(tr), *last)] if last else [])
    for j, t1, P1 in ends:
        if abs(t1 - t0) < 1e-6:
            continue
        between = slice(0, j)
        err = [np.linalg.norm(arc(P0, t0, P1, t1, ta) - Pa, axis=1) / S_ANCHOR,
               off_ray(arc(P0, t0, P1, t1, tr[between]), Cr[between], Fr[between], fr[between]) / S_PX]
        cost = float(np.sqrt((np.concatenate(err) ** 2).mean()))
        if cost < best[1]:
            best = (j, cost)
    return best


def bounces(tr: np.ndarray, Fr: np.ndarray, Cr: np.ndarray, fr: np.ndarray, j: int, before: float) -> list:
    """The arcs between floor contacts after the landing at ray j: [(ray of the first contact, of the second)].
    before: the top of the flight that landed. A ball that rolls fits the straight line between two of its floor
    places and not the arc; one that bounces fits the arc (BOUNCE)."""
    out = []
    while True:
        best = (None, BOUNCE["worst"])
        for k in range(j + BOUNCE["rays"] + 1, len(tr)):
            T = abs(tr[k] - tr[j])
            if T > BOUNCE["s"]:
                break
            if not BOUNCE["low"] <= -G[2] * T * T / 8 <= BOUNCE["less"] * before:
                continue
            m = slice(j + 1, k)
            on_arc = float(np.sqrt(((off_ray(arc(Fr[j], tr[j], Fr[k], tr[k], tr[m]), Cr[m], Fr[m], fr[m]) / S_PX) ** 2).mean()))
            roll = Fr[j] + (Fr[k] - Fr[j]) * ((tr[m] - tr[j]) / (tr[k] - tr[j]))[:, None]
            on_line = float(np.sqrt(((off_ray(roll, Cr[m], Fr[m], fr[m]) / S_PX) ** 2).mean()))
            if on_arc < best[1] and on_line > BOUNCE["line"] * on_arc:
                best = (k, on_arc)
        if best[0] is None:
            return out
        out.append((j, best[0]))
        before, j = -G[2] * (tr[best[0]] - tr[j]) ** 2 / 8, best[0]


def cases(n: int) -> dict:
    """What the fit gets of a flight of n frames: name -> (anchor rows, ray rows, rows it is tested on)."""
    rest, mid, ends = np.arange(3, n), np.arange(3, n - 3), [0, 1, 2, n - 3, n - 2, n - 1]
    return {"3 frames of both cameras, then one camera": ([0, 1, 2], rest, rest),
            "3 frames of both cameras, then nothing": ([0, 1, 2], [], rest),
            "1 frame of both cameras, then one camera": ([0], np.arange(1, n), np.arange(1, n)),
            "3 frames of both at each end, one camera between": (ends, mid, mid),
            "3 frames of both at each end, nothing between": (ends, [], mid),
            "one camera only": ([], np.arange(n), np.arange(n))}


def main():
    videos, chain = sys.argv[1:3], np.load(sys.argv[3])
    t, frame, X, shift = chain["t"], chain["frame"], chain["xyz"], float(chain["shift"])
    cams = [game.Camera(i + 1, videos[i]) for i in range(2)]
    R = runs(X[:, 2] >= HIGH, frame)
    length = np.array([b - a for a, b in R])
    print(f"1  off the floor ({HIGH} m or more): {len(R)} stretches, {length.sum()} frames ({length.sum() / len(t):.1%} of the chain); "
          f"median {np.median(length):.0f} frames, {(length >= LONG).sum()} of {LONG} or more, longest {length.max()}")
    flights, az = [], []
    for a, b in R:
        if b - a >= LONG:
            sol, rms = free_fit(t[a:b] - t[a], X[a:b])
            az.append(sol[2, 2])
            if sol[2, 2] < FALLS and rms < CLEAN:
                flights.append((a, b))
    az = np.array(az)
    print(f"   of {LONG} frames or more: {len(az)}; they fall (vertical acceleration under {FALLS:.0f} m/s2) in {(az < FALLS).sum()}, "
          f"median {np.median(az[az < FALLS]):.1f} m/s2; no fall (over -2) in {(az > -2).sum()}; between {((az >= FALLS) & (az <= -2)).sum()}")
    print(f"2  {len(flights)} clean flights, {sum(b - a for a, b in flights)} frames; error against the place from both cameras (m: median, 90% within; "
          f"and later than 0.3 s after the last anchor):")
    E = {}
    for a, b in flights:
        ts, P = t[a:b] - t[a], X[a:b]
        for n, cam in enumerate(cams):
            d = rays_of(cam, chain["box1" if n == 0 else "box2"][a:b], t[a:b] + (shift if n == 0 else 0.0))
            for name, (anchor, ray, test) in cases(b - a).items():
                sol = fit(ts, [(i, P[i]) for i in anchor], [(i, d[i]) for i in ray], cam.C, cam.f)
                since = ts[test] - (ts[max(k for k in anchor if k < test[0])] if anchor else 0.0)
                E.setdefault(name, []).append(np.stack([np.linalg.norm(parabola(sol, ts[test]) - P[test], axis=1), since], 1))
            floor = cam.C - d * ((cam.C[2] - agree.BALL_R) / d[:, 2:3])
            E.setdefault("one camera, put on the floor", []).append(np.stack([np.linalg.norm(floor - P, axis=1), ts], 1))
    for name, v in E.items():
        v = np.concatenate(v)
        late = v[:, 1] > 0.3
        print(f"   {name:50s} {np.median(v[:, 0]):5.2f}, {np.percentile(v[:, 0], 90):5.2f} | {np.median(v[late, 0]):5.2f}, {np.percentile(v[late, 0], 90):5.2f} ({late.sum()} frames)")
    hidden_ends(t, frame, X, cams, [rays_of(cam, chain["box1" if n == 0 else "box2"], t + (shift if n == 0 else 0.0)) for n, cam in enumerate(cams)])


def hidden_ends(t: np.ndarray, frame: np.ndarray, X: np.ndarray, cams: list, rays: list, ahead: int = 45) -> None:
    """Part 3: every second frame off the floor that has `ahead` frames of the chain after it (before it), as if
    the chain ended there and each camera went on alone."""
    rows = []                                # per hidden frame: places before the end, s from the end, true height, error on the floor, error by the rule, what the rule did
    tried = found = 0
    for step in (1, -1):
        for i in np.flatnonzero(X[:, 2] >= HIGH)[::2]:
            j = i + step * np.arange(1, ahead + 1)
            if j.min() < 0 or j.max() >= len(frame) or not (frame[j] - frame[i] == step * np.arange(1, ahead + 1)).all():
                continue
            a = same_flight(frame, X[:, 2], i, step)
            for cam, d in zip(cams, rays):
                F = cam.C - d[j] * ((cam.C[2] - agree.BALL_R) / d[j][:, 2:3])
                C, f = np.tile(cam.C, (ahead, 1)), np.full(ahead, cam.f)
                on_floor = np.linalg.norm(F[:, :2] - X[j, :2], axis=1)
                err, what = np.full(ahead, np.nan), np.full(ahead, 2)                    # 0 on the arc, 1 on the floor after it, 2 no place, 3 on a bounce
                tried += len(a) >= SAME[2]
                b = landing(t[i], X[i], t[a], X[a], t[j], F, C, f)[0] if len(a) >= SAME[2] else None
                if b is not None:
                    found += 1
                    err[:b] = np.linalg.norm(arc(X[i], t[i], F[b], t[j[b]], t[j[:b]])[:, :2] - X[j[:b], :2], axis=1)
                    err[b:], what[:b], what[b:] = on_floor[b:], 0, 1
                    for b0, b1 in bounces(t[j], F, C, f, b, top(X[i], t[i], F[b], t[j[b]])) if step == 1 else []:
                        m = slice(b0 + 1, b1)
                        err[m] = np.linalg.norm(arc(F[b0], t[j[b0]], F[b1], t[j[b1]], t[j[m]])[:, :2] - X[j[m], :2], axis=1)
                        what[m] = 3
                rows += [(len(a), abs(t[j[q]] - t[i]), X[j[q], 2], on_floor[q], err[q], what[q]) for q in range(ahead)]
    R = np.array(rows)
    n, dt, z, e0, e1, what = R.T
    show = lambda e: f"{np.median(e):.2f}, {np.percentile(e, 90):.2f}, over 1 m {(e > 1).mean():.0%}" if len(e) else "-"  # noqa: E731
    print(f"3  the chain hidden after (before) a frame off the floor: {tried} ends with {SAME[2] + 1} or more places of the flight, "
          f"a landing found for {found} ({found / max(tried, 1):.0%}). Error (m: median, 90% within):")
    ok = n >= SAME[2]
    for lo, hi in ((0, 0.34), (0.34, 1.0), (1.0, 9.0)):
        w = ok & (dt > lo) & (dt <= hi)
        if w.any():
            print(f"   {lo}-{hi if hi < 9 else ''} s from the end: off the floor in truth {(z[w] >= HIGH).mean():.0%} | all on the floor: {show(e0[w])} | "
                  f"a place by the rule in {(what[w] != 2).mean():.0%}: {show(e1[w & (what != 2)])}")
            print(f"      on the arc ({(w & (what == 0)).sum()} frames): {show(e1[w & (what == 0)])} | on the floor after the landing ({(w & (what == 1)).sum()}): "
                  f"{show(e1[w & (what == 1)])}, off the floor in truth {(z[w & (what == 1)] >= HIGH).mean():.0%} | on a bounce ({(w & (what == 3)).sum()}): "
                  f"{show(e1[w & (what == 3)])} (on the floor they would be {show(e0[w & (what == 3)])})")


if __name__ == "__main__":
    main()
