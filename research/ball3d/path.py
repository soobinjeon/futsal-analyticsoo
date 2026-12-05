"""The ball's place where only one camera sees it: a first measurement (docs/ball-3d.md section 10).

    python research/ball3d/path.py VIDEO1 VIDEO2 CAM1.csv[,..] CAM2.csv[,..] PTS1.npy PTS2.npy CHAIN.npz LABELS.npz OUT.npz [--low 0.03]

CHAIN.npz is game.py's, LABELS.npz labels.py's (with the ball followed in one camera); the other arguments are theirs.

1  How far off is one camera alone? In the frames where the chain has the place from both cameras, each camera's
   box is placed by itself in two ways and compared with that place:
     floor   on the ray of the box's centre, at the height of a ball that lies on the floor (agree.BALL_R)
     size    on that ray, at the distance at which a ball is as many pixels wide as the box
   and how well the box's width tells a ball in the air (BIG times wider than a ball on the floor there would be).
2  The path: the chain's place, and where it has none the followed ball of one camera (labels.py), placed by
   "floor" - but not within AIR_S of an end of the chain at which the ball was HIGH or more off the floor: a ball in
   the air is metres from its floor place, and until there is a flight model those frames have no place ("flying").
   How much of the time has a place then, and how far the place jumps where the source changes.

OUT.npz, one row per cam2 frame in which the ball is seen: frame, t, xyz (NaN: flying), how (0 both cameras, 1 cam1
alone, 2 cam2 alone, 3 / 4 cam1 / cam2 alone and flying), big (one camera alone and its box is BIG times a floor
ball's).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agree  # noqa: E402
import game  # noqa: E402
import labels  # noqa: E402

CAMS = agree.CAMS
BIG = 1.3                        # a box this many times wider than a ball on the floor there: the ball may be in the air
HIGH, AIR_S = 0.3, 1.0           # the chain ends with the ball this high (m): one camera's frames within (s) are flying
HEIGHTS = ((-1.0, HIGH, f"on the floor (under {HIGH} m)"), (HIGH, 1.0, f"{HIGH}-1 m"), (1.0, 9.0, "over 1 m"))


def box_px(B: np.ndarray) -> np.ndarray:
    return (B[:, 2] - B[:, 0] + B[:, 3] - B[:, 1]) / 2


def alone(cam, B: np.ndarray, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One camera's boxes (n, 4+) at its times ts placed by themselves: (floor (n, 3), size (n, 3), how many times
    wider the box is than a ball lying at the floor place). A box over the horizon has no floor place (NaN)."""
    C = cam.C
    p = np.array([cam.floor(agree.centre(b[None]), float(t))[0] for b, t in zip(B, ts)]).reshape(-1, 2)
    to = np.concatenate([p, np.zeros((len(p), 1))], axis=1) - C              # from the camera to the floor point
    floor = C + to * ((C[2] - agree.BALL_R) / C[2])
    far = cam.f * 2 * agree.BALL_R / box_px(B)                               # the distance the box's width says
    size = C + to / np.linalg.norm(to, axis=1, keepdims=True) * far[:, None]
    return floor, size, box_px(B) / agree.ball_px(C, cam.f, floor)


def joined(t2: np.ndarray, chain: dict, one: dict, shift: float) -> dict:
    """The path on cam2's frames: the chain's place, else cam2's own, else cam1's. one: {cam: (t, xyz, big)}.
    how: 0 both cameras, 1 / 2 cam1 / cam2 alone, 3 / 4 the same and flying (no place), -1 not seen."""
    n = len(t2)
    xyz, how, big = np.full((n, 3), np.nan), np.full(n, -1), np.zeros(n, bool)
    for c, code, dt in (("cam1", 1, shift), ("cam2", 2, 0.0)):               # cam2 is written last: it is the clock
        t, X, b = one[c]
        if not len(t):
            continue
        k = np.clip(np.searchsorted(t2, t - dt), 1, n - 1)
        k = np.where(np.abs(t2[k - 1] - (t - dt)) < np.abs(t2[k] - (t - dt)), k - 1, k)
        ok = np.abs(t2[k] - (t - dt)) <= 0.02
        xyz[k[ok]], how[k[ok]], big[k[ok]] = X[ok], code, b[ok]
    kc = chain["frame"]
    xyz[kc], how[kc], big[kc] = chain["xyz"], 0, False
    k = np.flatnonzero(how > 0)                                              # one camera: is the chain's nearest end in the air?
    if len(k) and len(kc):
        after = np.clip(np.searchsorted(kc, k), 0, len(kc) - 1)
        before = np.clip(after - 1, 0, len(kc) - 1)
        fly = np.zeros(len(k), bool)
        for j in (before, after):
            fly |= (np.abs(t2[kc[j]] - t2[k]) <= AIR_S) & (chain["xyz"][j, 2] >= HIGH)
        how[k[fly]] += 2
        xyz[k[fly]] = np.nan
    return {"xyz": xyz, "how": how, "big": big}


def gaps(has: np.ndarray, fps: float) -> np.ndarray:
    """Lengths (s) of the stretches of frames without a place."""
    edge = np.flatnonzero(np.diff(np.concatenate([[0], (~has).astype(int), [0]])))
    return (edge[1::2] - edge[::2]) / fps if len(edge) else np.zeros(1)


def main():
    a = sys.argv[1:]
    low = agree.LOW
    if "--low" in a:
        i = a.index("--low")
        low, a = float(a[i + 1]), a[:i] + a[i + 2:]
    videos, lists, pts = a[0:2], [x.split(",") for x in a[2:4]], [np.load(p) for p in a[4:6]]
    chain, lab, out = dict(np.load(a[6])), dict(np.load(a[7])), a[8]
    shift = float(chain["shift"])
    t2 = game.results(lists[1], pts[1], low)[0]
    fps = (len(t2) - 1) / (t2[-1] - t2[0])
    cams = {c: game.Camera(i + 1, videos[i]) for i, c in enumerate(CAMS)}

    print("1  one camera alone against the place from both (m on the floor plan: median, 90% within):")
    one = {}
    for n, c in enumerate(CAMS):
        t, B, kind = lab[c + "_t"], lab[c + "_box"], lab[c + "_kind"]
        m = kind == 1
        X = labels.place_at(chain, t[m] - (shift if n == 0 else 0.0))
        floor, size, wide = alone(cams[c], B[m], t[m])
        ok = np.isfinite(X[:, 0]) & np.isfinite(floor[:, 0])
        X, floor, size, wide = X[ok], floor[ok], size[ok], wide[ok]
        for z0, z1, name in HEIGHTS:
            h = (X[:, 2] >= z0) & (X[:, 2] < z1)
            if h.sum() < 20:
                continue
            ef, es = np.linalg.norm(floor[h, :2] - X[h, :2], axis=1), np.linalg.norm(size[h, :2] - X[h, :2], axis=1)
            print(f"   {c}, ball {name}: {h.sum()} frames ({h.mean():.0%}) | floor {np.median(ef):.2f}, {np.percentile(ef, 90):.2f} | "
                  f"size {np.median(es):.2f}, {np.percentile(es, 90):.2f} | box {np.median(wide[h]):.2f} x a floor ball's, {(wide[h] > BIG).mean():.0%} over {BIG}")
        f = kind == 3
        floor, _, wide = alone(cams[c], B[f], t[f])
        ok = np.isfinite(floor[:, 0])
        one[c] = (t[f][ok], floor[ok], wide[ok] > BIG)
        print(f"   {c}, followed alone: {f.sum()} frames, box {np.median(wide[ok]):.2f} x a floor ball's, {(wide[ok] > BIG).mean():.0%} over {BIG}")

    P = joined(t2, chain, one, shift)
    how = P["how"]
    placed = (how >= 0) & (how <= 2)
    print(f"2  the path: a place in {placed.mean():.0%} of cam2's {len(t2)} frames (both cameras {(how == 0).mean():.0%}, cam1 alone "
          f"{(how == 1).mean():.0%}, cam2 alone {(how == 2).mean():.0%}); seen by one camera while flying, no place: {(how > 2).mean():.1%}")
    for name, m in (("both cameras only", how == 0), ("with one camera alone", placed), ("counting the flying frames as known", how >= 0)):
        g = gaps(m, fps)
        print(f"   {name}: without a place {len(g)} stretches, longest {g.max():.1f} s, {g[g > 1].sum() / (len(t2) / fps):.0%} of the time in "
              f"stretches over 1 s, {g[g > 5].sum() / (len(t2) / fps):.0%} over 5 s")
    k = np.flatnonzero(placed)
    jump = np.linalg.norm(np.diff(P["xyz"][k, :2], axis=0), axis=1)
    near, h0, h1 = np.diff(k) == 1, how[k[:-1]], how[k[1:]]
    change = near & (h0 != h1) & ((h0 == 0) | (h1 == 0))
    big = P["big"][k[1:]] | P["big"][k[:-1]]
    for name, m in (("both cameras", near & (h0 == 0) & (h1 == 0)), ("one camera", near & (h0 > 0) & (h0 == h1)),
                    ("the source changes", change), ("the source changes, the one camera's box is not big", change & ~big)):
        print(f"   from one frame to the next, {name}: {m.sum()} steps, {np.median(jump[m]):.2f} m (median), 90% within {np.percentile(jump[m], 90):.2f} m, "
              f"over 1.2 m (35 m/s) in {(jump[m] > 1.2).mean():.1%}")
    k = np.flatnonzero(how >= 0)
    np.savez_compressed(out, frame=k, t=t2[k], xyz=P["xyz"][k], how=how[k], big=P["big"][k])
    print("->", out)


if __name__ == "__main__":
    main()
