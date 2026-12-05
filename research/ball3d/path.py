"""The ball's place where only one camera sees it: a first measurement (docs/ball-3d.md section 10).

    python research/ball3d/path.py VIDEO1 VIDEO2 CAM1.csv[,..] CAM2.csv[,..] PTS1.npy PTS2.npy CHAIN.npz LABELS.npz OUT.npz [--low 0.03]

CHAIN.npz is game.py's, LABELS.npz labels.py's (with the ball followed in one camera); the other arguments are theirs.

1  How far off is one camera alone? In the frames where the chain has the place from both cameras, each camera's
   box is placed by itself in two ways and compared with that place:
     floor   on the ray of the box's centre, at the height of a ball that lies on the floor (agree.BALL_R)
     size    on that ray, at the distance at which a ball is as many pixels wide as the box
   and how well the box's width tells a ball in the air (BIG times wider than a ball on the floor there would be).
2  One camera's candidates joined on their own, without the chain (tracklets): how many there are, and whether
   they are the chain's ball in the frames where the chain has it.
3  The path: the chain's place, and where it has none the followed ball of one camera (labels.py), and where that
   has none a tracklet of one camera, placed by "floor" - but not within AIR_S of an end of the chain at which the
   ball was HIGH or more off the floor: a ball in the air is metres from its floor place, and those frames have no
   place ("flying"). How much of the time has a place then, and how far the place jumps where the source changes.

4  What there is in the stretches that have no place without the tracklets: candidates in one camera or none.

OUT.npz, one row per cam2 frame in which the ball is seen: frame, t, xyz (NaN: flying), how (0 both cameras, 1 cam1
alone, 2 cam2 alone, 3 / 4 cam1 / cam2 alone and flying, 5 / 6 a tracklet of cam1 / cam2 alone), big (one camera
alone and its box is BIG times a floor ball's).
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
TRACK = {"gap_s": 0.12,           # a tracklet ends after this long without its candidate
         "min_s": 0.5,            # tracklets shorter than this are dropped,
         "conf": 0.5,             # and those whose median conf is under this,
         "move_px": 30.0,         # and those that do not move this far in the picture (a thing that lies there)
         "off_m": 3.0}            # and those whose floor place is this far off the court
GATE, LIKE = labels.FOLLOW["gate"], labels.FOLLOW["like"]
SAME_PX = 12.0                   # a tracklet's box within this (or half its width) of the chain's box: the same thing
COURT = (40.0, 20.0)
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


def moving(times: np.ndarray, boxes: list, cells: set) -> list:
    """Per result the candidates (n, 5) that are not in a cell where candidates stay (game.staying)."""
    return [np.array([b for b in B if not game.stays(cells, float(t), agree.centre(b[None, :4])[0])]).reshape(-1, 5) for t, B in zip(times, boxes)]


def tracklets(times: np.ndarray, boxes: list) -> list:
    """One camera's candidates joined from frame to frame on their own: [(result indices (n,), boxes (n, 5))].
    A candidate goes to the tracklet that expects it nearest (labels.py's gate), else it starts one. The
    tracklets TRACK drops are left out. boxes: moving()'s."""
    live, done = [], []
    for r, B in enumerate(boxes):
        t = float(times[r])
        done += [tr for tr in live if t - times[tr["r"][-1]] > TRACK["gap_s"]]
        live = [tr for tr in live if t - times[tr["r"][-1]] <= TRACK["gap_s"]]
        if not len(B):
            continue
        uv, size = agree.centre(B[:, :4]), box_px(B)
        options = []
        for i, tr in enumerate(live):
            dt = t - times[tr["r"][-1]]
            d = np.linalg.norm(uv - (tr["uv"] + tr["v"] * dt), axis=1)
            gate = GATE[0] * tr["size"] + GATE[1] * np.linalg.norm(tr["v"]) * dt + GATE[2]
            options += [(d[j], i, j) for j in np.flatnonzero((d < gate) & (size > LIKE[0] * tr["size"]) & (size < LIKE[1] * tr["size"]))]
        taken, used = set(), set()
        for _, i, j in sorted(options):
            if i in taken or j in used:
                continue
            taken.add(i), used.add(j)
            tr = live[i]
            tr["v"], tr["uv"], tr["size"] = (uv[j] - tr["uv"]) / (t - times[tr["r"][-1]]), uv[j], size[j]
            tr["r"].append(r), tr["b"].append(B[j])
        live += [{"r": [r], "b": [B[j]], "uv": uv[j], "v": np.zeros(2), "size": size[j]} for j in range(len(B)) if j not in used]
    out = []
    for tr in done + live:
        r, b = np.array(tr["r"]), np.array(tr["b"])
        c = agree.centre(b[:, :4])
        if times[r[-1]] - times[r[0]] >= TRACK["min_s"] and np.median(b[:, 4]) >= TRACK["conf"] and np.linalg.norm(c.max(0) - c.min(0)) >= TRACK["move_px"]:
            out.append((r, b))
    return out


def off_court(p: np.ndarray) -> bool:
    """Is the middle of the floor points (n, 2) more than TRACK["off_m"] off the court (or is there no point)?"""
    if not len(p):
        return True
    q = np.median(p, axis=0)
    return bool((q < -TRACK["off_m"]).any() or (q > np.array(COURT) + TRACK["off_m"]).any())


def joined(t2: np.ndarray, chain: dict, one: dict, shift: float, more: dict | None = None) -> dict:
    """The path on cam2's frames: the chain's place, else cam2's own, else cam1's. one: {cam: (t, xyz, big)} the
    followed ball, more: the same of tracklets (used where there is no followed ball).
    how: 0 both cameras, 1 / 2 cam1 / cam2 alone, 3 / 4 the same and flying (no place), 5 / 6 a tracklet of
    cam1 / cam2 alone, -1 not seen."""
    n = len(t2)
    xyz, how, big = np.full((n, 3), np.nan), np.full(n, -1), np.zeros(n, bool)
    sources = [(more[c], code, dt) for c, code, dt in (("cam1", 5, shift), ("cam2", 6, 0.0))] if more else []
    for (t, X, b), code, dt in sources + [(one[c], code, dt) for c, code, dt in (("cam1", 1, shift), ("cam2", 2, 0.0))]:
        if not len(t):                                                       # written last wins: cam2 is the clock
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
        how[k[fly]] = np.where(how[k[fly]] % 2 == 1, 3, 4)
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
    res = [game.results(lists[i], pts[i], low) for i in range(2)]
    t2 = res[1][0]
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

    print(f"2  one camera's candidates joined on their own (over {TRACK['min_s']} s, median conf {TRACK['conf']} or more, moving {TRACK['move_px']:.0f} px or more):")
    more, kc, cand = {}, chain["frame"], []
    row = np.full(len(t2), -1)
    row[kc] = np.arange(len(kc))
    for n, c in enumerate(CAMS):
        times = res[n][0]
        boxes = moving(times, res[n][1], game.staying(res[n][1], times))
        at = np.clip(np.searchsorted(times, t2 + (shift if n == 0 else 0.0)), 0, len(times) - 1)     # cam2's frame -> this camera's result
        cand.append(np.array([B[:, 4].max() if len(B) else 0.0 for B in boxes])[at])
        T = tracklets(times, boxes)
        r, B = np.concatenate([x for x, _ in T]), np.concatenate([b for _, b in T])
        own = np.concatenate([np.full(len(x), i) for i, (x, _) in enumerate(T)])
        floor, _, wide = alone(cams[c], B, times[r])
        seen = np.isfinite(floor[:, 0])
        off = np.array([off_court(floor[(own == i) & seen, :2]) for i in range(len(T))])
        tc = times[r] - (shift if n == 0 else 0.0)                           # on cam2's clock
        k = np.clip(np.searchsorted(t2, tc), 1, len(t2) - 1)
        k = np.where(np.abs(t2[k - 1] - tc) < np.abs(t2[k] - tc), k - 1, k)
        known = (row[k] >= 0) & (np.abs(t2[k] - tc) <= 0.02)
        apart = np.abs(agree.centre(B[known, :4]) - agree.centre(chain["box1" if n == 0 else "box2"][row[k[known]], :4])).max(1)
        same = apart < np.maximum(SAME_PX, box_px(B[known]) / 2)
        length = np.array([times[x[-1]] - times[x[0]] for x, _ in T])
        print(f"   {c}: {len(T)} tracklets, {len(r)} frames ({len(r) / len(times):.0%}), median {np.median(length):.1f} s, longest {length.max():.1f} s; "
              f"{off.sum()} of them over {TRACK['off_m']:.0f} m off the court ({np.isin(own, np.flatnonzero(off)).sum()} frames, left out); "
              f"where the chain has the ball ({known.sum()} frames): on its box {same.mean():.1%}, elsewhere {(~same).sum()}")
        ok = np.isfinite(floor[:, 0]) & ~off[own]
        more[c] = (times[r][ok], floor[ok], wide[ok] > BIG)

    P0, P = joined(t2, chain, one, shift), joined(t2, chain, one, shift, more)
    how = P["how"]
    placed = (how >= 0) & (how != 3) & (how != 4)
    old = (P0["how"] >= 0) & (P0["how"] <= 2)
    print(f"3  the path: a place in {placed.mean():.0%} of cam2's {len(t2)} frames (both cameras {(how == 0).mean():.0%}, followed in cam1 alone "
          f"{(how == 1).mean():.0%}, in cam2 alone {(how == 2).mean():.0%}, a tracklet of cam1 alone {(how == 5).mean():.0%}, of cam2 alone {(how == 6).mean():.0%}); "
          f"seen by one camera while flying, no place: {((how == 3) | (how == 4)).mean():.1%}")
    for name, m in (("both cameras only", how == 0), ("with the followed ball", old), ("with the tracklets too", placed), ("counting the flying frames as known", how >= 0)):
        g = gaps(m, fps)
        print(f"   {name}: without a place {len(g)} stretches, longest {g.max():.1f} s, {g[g > 1].sum() / (len(t2) / fps):.0%} of the time in "
              f"stretches over 1 s, {g[g > 5].sum() / (len(t2) / fps):.0%} over 5 s")
    k = np.flatnonzero(placed)
    jump = np.linalg.norm(np.diff(P["xyz"][k, :2], axis=0), axis=1)
    near, h0, h1 = np.diff(k) == 1, how[k[:-1]], how[k[1:]]
    change = near & (h0 != h1) & ((h0 == 0) | (h1 == 0))
    big = P["big"][k[1:]] | P["big"][k[:-1]]
    track = (h0 >= 5) | (h1 >= 5)
    for name, m in (("both cameras", near & (h0 == 0) & (h1 == 0)), ("one camera", near & (h0 > 0) & (h0 == h1)),
                    ("the source changes (followed)", change & ~track), ("the source changes (tracklet)", change & track),
                    ("the source changes, the one camera's box is not big", change & ~big)):
        print(f"   from one frame to the next, {name}: {m.sum()} steps, {np.median(jump[m]):.2f} m (median), 90% within {np.percentile(jump[m], 90):.2f} m, "
              f"over 1.2 m (35 m/s) in {(jump[m] > 1.2).mean():.1%}")
    print("4  the stretches without a place (chain and followed ball only): a candidate that does not stay, in at least one camera")
    best = np.maximum(cand[0], cand[1])
    edge = np.flatnonzero(np.diff(np.concatenate([[0], (~old).astype(int), [0]])))
    first, after = edge[::2], edge[1::2]
    for lo, hi in ((0, 1), (1, 5), (5, 20), (20, 1e9)):
        g = ((after - first) / fps > lo) & ((after - first) / fps <= hi)
        if g.any():
            idx = np.concatenate([np.arange(x, y) for x, y in zip(first[g], after[g])])
            print(f"   {lo}-{hi if hi < 1e8 else ''} s: {g.sum()} stretches, {len(idx) / len(t2):.1%} of the time; a candidate of {low} or more in {(best[idx] >= low).mean():.0%}, "
                  f"of 0.5 or more in {(best[idx] >= 0.5).mean():.0%}; a tracklet's place in {placed[idx].mean():.0%}")
    k = np.flatnonzero(how >= 0)
    np.savez_compressed(out, frame=k, t=t2[k], xyz=P["xyz"][k], how=how[k], big=P["big"][k])
    print("->", out)


if __name__ == "__main__":
    main()
