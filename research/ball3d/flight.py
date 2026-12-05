"""Flights in the chain: do they follow gravity, and can one camera place a flying ball? (docs/ball-3d.md section 11)

    python research/ball3d/flight.py VIDEO1 VIDEO2 CHAIN.npz

CHAIN.npz is game.py's.

1  The stretches of the chain off the floor (HIGH or more, frame after frame): how long they are, and what
   acceleration a free fit of position, velocity and acceleration gives. A ball in flight shows gravity; a ball
   that is carried, or a pair of two other things, does not.
2  The clean flights (of LONG frames or more, gravity seen) with one camera taken away for most of the flight:
   a parabola under gravity is fitted to what is left - frames with the place from both cameras ("anchors") and
   the rays of the one camera - and compared with the place from both cameras in the frames it did not get.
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


if __name__ == "__main__":
    main()
