"""The ball's place where only one camera sees it: a first measurement (docs/ball-3d.md section 10).

    python research/ball3d/path.py VIDEO1 VIDEO2 CAM1.csv[,..] CAM2.csv[,..] PTS1.npy PTS2.npy CHAIN.npz LABELS.npz OUT.npz [--low 0.03]
                                   [--gt GT_DIR CLIP_START|FRAMES.json]

CHAIN.npz is game.py's, LABELS.npz labels.py's (with the ball followed in one camera); the other arguments are theirs.

1  How far off is one camera alone? In the frames where the chain has the place from both cameras, each camera's
   box is placed by itself in two ways and compared with that place:
     floor   on the ray of the box's centre, at the height of a ball that lies on the floor (agree.BALL_R)
     size    on that ray, at the distance at which a ball is as many pixels wide as the box
   and how well the box's width tells a ball in the air (BIG times wider than a ball on the floor there would be).
2  One camera's candidates joined on their own, without the chain (tracklets): how many there are, and whether
   they are the chain's ball in the frames where the chain has it.
3  The path: the chain's place, and where it has none the followed ball of one camera (labels.py), and where that
   has none a tracklet of one camera, placed by "floor". A ball in the air is metres from its floor place, so at
   an end of the chain at which the ball was HIGH or more off the floor (arcs()):
     - the frame at which the one camera sees the ball come down is looked for (flight.landing: the arc from the
       chain's last place to a floor contact is known without anything to choose, and the camera's rays between
       must pass it). The frames up to it are put on that arc, the frames after it stay on the floor, or go on
       the arc of a bounce (flight.bounces);
     - where no landing is found, the one camera's frames within AIR_S of that end have no place ("flying").
   Two more things take a place away again:
     - one camera's floor place more than TRACK["off_m"] outside the lines: a ball in the air seen near the horizon
       is put tens of metres away (or behind the camera). Those frames are "flying" too;
     - islands: a stretch shorter than ISLAND_S that no ball reaches from the place before it or leaves to the
       place after it (over FAR m at more than FAST m/s), while the place after it is reached from the one before.
       Another ball, or a pair of two other things. No place (how 9).
   And one thing gives a place: a gap of at most BETWEEN_S between two places that a ball gets from one to the
   other is filled straight between them (how 10). Only gaps that short: measured against the ground truth, the
   ball is on the straight line in gaps up to 0.3 s and mostly not in longer ones (docs/ball-3d.md section 10).
   How much of the time has a place then, and how far the place jumps where the source changes.

4  What there is in the stretches that have no place without the tracklets: candidates in one camera or none.

--gt counts the path's boxes against the ball ground truth (game.py's arguments): in every picture the box of the
camera the frame's place (or its flying ball) comes from, by where it comes from (SOURCES); a filled frame has
no box of its own: a floor ball's box is put where each camera would see the filled place.

OUT.npz, one row per cam2 frame in which the ball is seen: frame, t, xyz (NaN: flying), how (0 both cameras, 1 cam1
alone, 2 cam2 alone, 3 / 4 cam1 / cam2 alone and flying, 5 / 6 a tracklet of cam1 / cam2 alone, 7 on the arc
between the chain's end and a landing, 8 on the arc of a bounce, 9 an island: no place, 10 filled straight
between the places before and after), big (one camera alone
and its box is BIG times a floor ball's), box1 / box2 (each camera's own box of the ball in that frame: the
chain's, else the followed ball's, else a tracklet's; NaN where the camera has none. show.py draws them).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agree  # noqa: E402
import flight  # noqa: E402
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
FAST, FAR = 35.0, 3.0            # a step of more than FAR m at more than FAST m/s: no ball makes it
ISLAND_S = 5.0                   # an island is shorter than this
BETWEEN_S = 0.3                  # a gap of at most this between two places is filled straight between them
SOURCES = (("both cameras", {0: (0, 1)}), ("followed in one camera", {1: (0,), 2: (1,)}), ("a tracklet of one camera", {5: (0,), 6: (1,)}),
           ("on an arc", {7: (0, 1), 8: (0, 1)}), ("filled between two places", {10: (0, 1)}),
           ("flying, no place", {3: (0,), 4: (1,)}))                         # name, {how: the cameras whose box counts}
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


def arcs(t2: np.ndarray, chain: dict, xyz: np.ndarray, how: np.ndarray, when: np.ndarray, cams: dict) -> tuple[np.ndarray, dict]:
    """The flights at the chain's ends that are off the floor, written into xyz and how (7 on the arc from the
    chain's end to the landing, 8 on the arc of a bounce after it). when: the moment (cam2's clock) of the one
    camera's frame behind each row, cams: {camera: (centre, focal length)}.
    -> (the chain's rows whose flight is known (n,), counts)."""
    kc, X = chain["frame"], chain["xyz"]
    known, count = np.zeros(len(kc), bool), {"ends": 0, "tried": 0, "landed": 0, "to the chain": 0, "bounces": 0}
    C, f = np.array([cams[c][0] for c in CAMS]), np.array([cams[c][1] for c in CAMS])
    for j in np.flatnonzero(X[:, 2] >= HIGH):
        for step in (1, -1):
            o = j + step
            there = 0 <= o < len(kc)
            if (there and kc[o] == kc[j] + step) or known[j]:
                continue                                                     # not an end, or known from the other side
            count["ends"] += 1
            stop = kc[o] if there else (len(t2) if step == 1 else -1)
            g = np.arange(kc[j] + step, stop, step)
            g = g[np.abs(t2[g] - t2[kc[j]]) <= flight.MAX_AIR]
            if len(g) and (how[g] >= 7).any():
                g = g[:np.argmax(how[g] >= 7)]                               # up to the arc found from the other end
            g = g[how[g] > 0]
            a = flight.same_flight(kc, X[:, 2], j, step)
            if len(a) < flight.SAME[2] or not len(g):
                continue
            count["tried"] += 1
            cam = (how[g] - 1) % 2
            F, tr = xyz[g].copy(), when[g]
            last = (t2[kc[o]], X[o]) if there and not known[o] and abs(t2[kc[o]] - t2[kc[j]]) <= flight.MAX_AIR else None
            b, _ = flight.landing(t2[kc[j]], X[j], t2[kc[a]], X[a], tr, F, C[cam], f[cam], last)
            if b is None:
                continue
            known[j] = True
            t1, P1, end = (tr[b], F[b], g[b]) if b < len(g) else (*last, stop)
            fill = np.arange(kc[j] + step, end, step)
            xyz[fill], how[fill] = flight.arc(X[j], t2[kc[j]], P1, t1, t2[fill]), 7
            if b == len(g):
                known[o] = True
                count["to the chain"] += 1
                continue
            count["landed"] += 1
            for b0, b1 in flight.bounces(tr, F, C[cam], f[cam], b, flight.top(X[j], t2[kc[j]], P1, t1)) if step == 1 else []:
                fill = np.arange(g[b0] + 1, g[b1])
                xyz[fill], how[fill] = flight.arc(F[b0], tr[b0], F[b1], tr[b1], t2[fill]), 8
                count["bounces"] += 1
    return known, count


def own_boxes(t2: np.ndarray, chain: dict, seen: dict, shift: float) -> np.ndarray:
    """Each camera's own box of the ball on cam2's frames (2, n, 5), NaN where it has none. seen: {camera:
    [(times on its clock, boxes (m, 5))]}, the later of the list over the earlier; the chain's boxes over both."""
    out = np.full((2, len(t2), 5), np.nan)
    for n, c in enumerate(CAMS):
        for t, B in seen[c]:
            if len(t):
                tc = t - (shift if n == 0 else 0.0)
                k = np.clip(np.searchsorted(t2, tc), 1, len(t2) - 1)
                k = np.where(np.abs(t2[k - 1] - tc) < np.abs(t2[k] - tc), k - 1, k)
                ok = np.abs(t2[k] - tc) <= 0.02
                out[n, k[ok]] = B[ok, :5]
        out[n, chain["frame"]] = chain["box1" if n == 0 else "box2"][:, :5]
    return out


def hidden(at: dict, times: dict, t2: np.ndarray, shift: float, how: np.ndarray, own: np.ndarray, gt: dict, parked: dict) -> tuple[list, list]:
    """Of the both-camera boxes on pictures whose ground truth has no ball: (all of them, those where the pair's box
    in the other camera is on the ball of the other camera's picture). A pair places one thing; where the other
    picture's truth says that thing is the ball, the box here is on the ball too, hidden in this picture (behind a
    leg, mostly): the count calls it false, the place is right. The two cameras' pictures of one name are up to
    0.08 s apart (the clips were cut at a fixed rate), so this finds the ball that hardly moves: the one at a foot."""
    none, there = [], []
    for f, i in sorted(at.items()):
        n = CAMS.index(f.split("_")[0])
        t = times[CAMS[n]][i] - (shift if n == 0 else 0.0)
        k = int(np.argmin(np.abs(t2 - t)))
        if f in gt or abs(t2[k] - t) >= 0.02 or how[k] != 0 or not labels.score.drop_parked({f: [tuple(own[n, k])]}, parked)[f]:
            continue
        none.append(f)
        o = CAMS[1 - n] + f[len(CAMS[n]):]
        if o in gt and o in at and labels.score.iou(own[1 - n, k], gt[o]) >= labels.score.IOU:
            there.append(f)
    return none, there


def gt_boxes(at: dict, times: dict, t2: np.ndarray, shift: float, how: np.ndarray, own: np.ndarray) -> dict:
    """{source: {picture: [box]}} of the path's boxes on the ground-truth pictures. at: {picture: its camera's
    result} (game.picture_results), times: {camera: its results' times}; how (n,) and own (2, n, 5) per cam2 frame.
    A cam1 picture is the cam2 frame of its moment. A box counts where the frame's place is from its camera."""
    out = {name: {} for name, _ in SOURCES}
    for f, i in at.items():
        n = CAMS.index(f.split("_")[0])
        t = times[CAMS[n]][i] - (shift if n == 0 else 0.0)
        k = int(np.argmin(np.abs(t2 - t)))
        if abs(t2[k] - t) >= 0.02 or not np.isfinite(own[n, k, 0]):
            continue
        for name, cams in SOURCES:
            if n in cams.get(int(how[k]), ()):
                out[name][f] = [tuple(own[n, k])]
    return out


def outside(p: np.ndarray) -> np.ndarray:
    """How far (m) the floor points (n, 2+) are outside the lines (0 inside)."""
    return np.maximum.reduce([-p[:, 0], p[:, 0] - COURT[0], -p[:, 1], p[:, 1] - COURT[1], np.zeros(len(p))])


def islands(t: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Which of the places X (n, 3) at the times t are an island (n,): a stretch shorter than ISLAND_S, and with
    fewer frames than the stretches around it, that is cut off by steps no ball makes on both sides while the
    place after it is reached from the place before it. The one of fewest frames is taken out first and the rest
    looked at again: what was cut off by an island is not one itself."""
    def cannot(i, j):
        d = np.linalg.norm(X[j, :2] - X[i, :2])
        return d > FAR and d > FAST * (t[j] - t[i])

    drop = np.zeros(len(t), bool)
    while True:
        keep = np.flatnonzero(~drop)
        step = np.linalg.norm(np.diff(X[keep, :2], axis=0), axis=1)
        seg = np.split(keep, np.flatnonzero((step > FAR) & (step > FAST * np.diff(t[keep]))) + 1)
        found = [s for a, s, b in zip(seg[:-2], seg[1:-1], seg[2:])
                 if t[s[-1]] - t[s[0]] < ISLAND_S and len(s) < len(a) + len(b) and not cannot(a[-1], b[0])]
        if not found:
            return drop
        drop[min(found, key=len)] = True


def between(t: np.ndarray, X: np.ndarray, least: float = BETWEEN_S) -> tuple[np.ndarray, np.ndarray]:
    """(which frames get a place (n,), the places X (n, 3) with them filled): the frames without a place in a gap
    of at most `least` s between two places, straight between the two. A gap whose ends no ball joins (islands'
    rule: over FAR m at more than FAST m/s) stays."""
    out, fill = X.copy(), np.zeros(len(t), bool)
    k = np.flatnonzero(np.isfinite(X[:, 0]))
    for a, b in zip(k[:-1], k[1:]):
        d, dt = np.linalg.norm(X[b, :2] - X[a, :2]), t[b] - t[a]
        if b - a > 1 and dt <= least and not (d > FAR and d > FAST * dt):
            w = ((t[a + 1:b] - t[a]) / dt)[:, None]
            out[a + 1:b], fill[a + 1:b] = X[a] * (1 - w) + X[b] * w, True
    return fill, out


def joined(t2: np.ndarray, chain: dict, one: dict, shift: float, more: dict | None = None, cams: dict | None = None) -> dict:
    """The path on cam2's frames: the chain's place, else cam2's own, else cam1's. one: {cam: (t, xyz, big)} the
    followed ball, more: the same of tracklets (used where there is no followed ball). cams: {cam: (centre, focal
    length)} - with it the flights at the chain's ends are looked for (arcs()).
    how: 0 both cameras, 1 / 2 cam1 / cam2 alone, 3 / 4 the same and flying (no place), 5 / 6 a tracklet of
    cam1 / cam2 alone, 7 / 8 on the arc of a flight / of a bounce, 9 an island (no place), 10 filled between two
    places, -1 not seen. With cams the places far outside the lines and the islands are taken away too, and
    then the short gaps are filled (between())."""
    n = len(t2)
    xyz, how, big, when = np.full((n, 3), np.nan), np.full(n, -1), np.zeros(n, bool), t2.copy()
    sources = [(more[c], code, dt) for c, code, dt in (("cam1", 5, shift), ("cam2", 6, 0.0))] if more else []
    for (t, X, b), code, dt in sources + [(one[c], code, dt) for c, code, dt in (("cam1", 1, shift), ("cam2", 2, 0.0))]:
        if not len(t):                                                       # written last wins: cam2 is the clock
            continue
        k = np.clip(np.searchsorted(t2, t - dt), 1, n - 1)
        k = np.where(np.abs(t2[k - 1] - (t - dt)) < np.abs(t2[k] - (t - dt)), k - 1, k)
        ok = np.abs(t2[k] - (t - dt)) <= 0.02
        xyz[k[ok]], how[k[ok]], big[k[ok]], when[k[ok]] = X[ok], code, b[ok], (t - dt)[ok]
    kc = chain["frame"]
    xyz[kc], how[kc], big[kc], when[kc] = chain["xyz"], 0, False, t2[kc]
    known, count = arcs(t2, chain, xyz, how, when, cams) if cams and len(kc) else (np.zeros(len(kc), bool), {})
    k = np.flatnonzero((how > 0) & (how < 7))                                # one camera: is the chain's nearest end in the air?
    if len(k) and len(kc):
        at = np.searchsorted(kc, k)
        after, before = np.clip(at, 0, len(kc) - 1), np.clip(at - 1, 0, len(kc) - 1)
        fly = np.zeros(len(k), bool)
        for j in (before, after):
            fly |= (np.abs(t2[kc[j]] - t2[k]) <= AIR_S) & (chain["xyz"][j, 2] >= HIGH) & ~known[j]
        how[k[fly]] = np.where((how[k[fly]] - 1) % 2 == 0, 3, 4)
        xyz[k[fly]] = np.nan
    if cams:
        k = np.flatnonzero(np.isin(how, (1, 2, 5, 6)))
        k = k[outside(xyz[k]) > TRACK["off_m"]]
        how[k], xyz[k], count["far outside"] = np.where((how[k] - 1) % 2 == 0, 3, 4), np.nan, len(k)
        k = np.flatnonzero(np.isfinite(xyz[:, 0]))
        k = k[islands(t2[k], xyz[k])]
        how[k], xyz[k], count["islands"] = 9, np.nan, len(k)
        fill, xyz = between(t2, xyz)
        how[fill], big[fill], count["between"] = 10, False, int(fill.sum())
    return {"xyz": xyz, "how": how, "big": big, "arcs": count}


def gaps(has: np.ndarray, fps: float) -> np.ndarray:
    """Lengths (s) of the stretches of frames without a place."""
    edge = np.flatnonzero(np.diff(np.concatenate([[0], (~has).astype(int), [0]])))
    return (edge[1::2] - edge[::2]) / fps if len(edge) else np.zeros(1)


def main():
    a = sys.argv[1:]
    low, truth = agree.LOW, None
    if "--low" in a:
        i = a.index("--low")
        low, a = float(a[i + 1]), a[:i] + a[i + 2:]
    if "--gt" in a:
        i = a.index("--gt")
        truth, a = (Path(a[i + 1]), game.gt_where(a[i + 2])), a[:i] + a[i + 3:]
    videos, lists, pts = a[0:2], [x.split(",") for x in a[2:4]], [np.load(p) for p in a[4:6]]
    chain, lab, out = dict(np.load(a[6])), dict(np.load(a[7])), a[8]
    shift = float(chain["shift"])
    res = [game.results(lists[i], pts[i], low) for i in range(2)]
    t2 = res[1][0]
    fps = (len(t2) - 1) / (t2[-1] - t2[0])
    cams = {c: game.Camera(i + 1, videos[i]) for i, c in enumerate(CAMS)}

    print("1  one camera alone against the place from both (m on the floor plan: median, 90% within):")
    one, mine = {}, {}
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
        mine[c] = [(t[f][ok], B[f][ok])]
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
        mine[c].insert(0, (times[r][ok], B[ok]))

    lens = {c: (cams[c].C, cams[c].f) for c in CAMS}
    P0, P1, P = joined(t2, chain, one, shift), joined(t2, chain, one, shift, more), joined(t2, chain, one, shift, more, lens)
    how = P["how"]
    placed = np.isfinite(P["xyz"][:, 0])
    old = (P0["how"] >= 0) & (P0["how"] <= 2)
    flat = (P1["how"] >= 0) & (P1["how"] != 3) & (P1["how"] != 4)
    n = P["arcs"]
    print(f"3  the path: a place in {placed.mean():.1%} of cam2's {len(t2)} frames (both cameras {(how == 0).mean():.0%}, followed in cam1 alone "
          f"{(how == 1).mean():.0%}, in cam2 alone {(how == 2).mean():.0%}, a tracklet of cam1 alone {(how == 5).mean():.0%}, of cam2 alone {(how == 6).mean():.0%}, "
          f"on the arc of a flight {(how == 7).mean():.1%}, of a bounce {(how == 8).mean():.1%}, filled between two places {(how == 10).mean():.1%}); "
          f"seen by one camera while flying, no place: {((how == 3) | (how == 4)).mean():.1%}")
    print(f"   flights: {n['ends']} ends of the chain off the floor; {n['tried']} with {flight.SAME[2] + 1} places of the flight and one camera going on; "
          f"a landing found for {n['landed']}, the flight goes to the chain's next place for {n['to the chain']}; {n['bounces']} bounces after them. "
          f"Without them: a place in {flat.mean():.1%}, flying {((P1['how'] == 3) | (P1['how'] == 4)).mean():.1%}")

    def jumps(Q):
        k = np.flatnonzero(np.isfinite(Q["xyz"][:, 0]))
        d = np.linalg.norm(np.diff(Q["xyz"][k, :2], axis=0), axis=1)
        return int(((d > FAR) & (d > FAST * np.diff(t2[k]))).sum())

    print(f"   taken away again: {n['far outside']} frames of one camera over {TRACK['off_m']:.0f} m outside the lines ({n['far outside'] / len(t2):.1%}), "
          f"{n['islands']} frames of islands ({n['islands'] / len(t2):.1%}); steps no ball makes (over {FAR:.0f} m at over {FAST:.0f} m/s): {jumps(P1)} -> {jumps(P)}")
    print(f"   filled: {n['between']} frames in gaps of {BETWEEN_S} s or less ({n['between'] / len(t2):.1%})")
    for name, m in (("both cameras only", how == 0), ("with the followed ball", old), ("with the tracklets too", flat), ("with the flights too", placed & (how != 10)),
                    ("with the short gaps filled", placed), ("counting the flying frames as known", how >= 0)):
        g = gaps(m, fps)
        print(f"   {name}: without a place {len(g)} stretches, longest {g.max():.1f} s, {g[g > 1].sum() / (len(t2) / fps):.0%} of the time in "
              f"stretches over 1 s, {g[g > 5].sum() / (len(t2) / fps):.0%} over 5 s")
    k = np.flatnonzero(placed)
    jump = np.linalg.norm(np.diff(P["xyz"][k, :2], axis=0), axis=1)
    near, h0, h1 = np.diff(k) == 1, how[k[:-1]], how[k[1:]]
    change = near & (h0 != h1) & ((h0 == 0) | (h1 == 0))
    big = P["big"][k[1:]] | P["big"][k[:-1]]
    track, air, filled = ((h0 >= 5) | (h1 >= 5)) & (h0 < 7) & (h1 < 7), (h0 >= 7) | (h1 >= 7), (h0 == 10) | (h1 == 10)
    for name, m in (("both cameras", near & (h0 == 0) & (h1 == 0)), ("one camera", near & (h0 > 0) & (h0 == h1) & (h0 < 7)),
                    ("the source changes (followed)", change & ~track & ~air), ("the source changes (tracklet)", change & track),
                    ("an arc begins or ends (at one camera's floor place)", near & (h0 != h1) & air & ~filled & (h0 != 0) & (h1 != 0)),
                    ("the source changes, the one camera's box is not big", change & ~big & ~filled)):
        if not m.any():                                                      # 12/1: no arc at all in the whole recording
            print(f"   from one frame to the next, {name}: 0 steps")
            continue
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
                  f"of 0.5 or more in {(best[idx] >= 0.5).mean():.0%}; a tracklet's place in {flat[idx].mean():.0%}")
    k = np.flatnonzero(how >= 0)
    own = own_boxes(t2, chain, mine, shift)
    np.savez_compressed(out, frame=k, t=t2[k], xyz=P["xyz"][k], how=how[k], big=P["big"][k], box1=own[0, k], box2=own[1, k], shift=shift)
    if truth:
        files, gt = labels.score.load_gt(truth[0])
        parked = labels.score.load_parked(truth[0])
        times = {c: res[n][0] for n, c in enumerate(CAMS)}
        seen = own.copy()
        for k in np.flatnonzero(how == 10):                                  # no box of its own: where each camera would see the place
            for i, c in enumerate(CAMS):
                uv = cams[c].pixel(P["xyz"][k], float(t2[k] + (shift if i == 0 else 0.0)))[0]
                seen[i, k] = (*agree.box_at(uv, float(agree.ball_px(cams[c].C, cams[c].f, P["xyz"][k][None])[0])), 0.0)
        by = gt_boxes(game.picture_results(files, truth[1], times), times, t2, shift, how, seen)
        print("5  the path's boxes on the ground truth:")
        for name, _ in SOURCES:
            print(agree.line(name, agree.tally(by[name], files, gt, parked)))
        none, there = hidden(game.picture_results(files, truth[1], times), times, t2, shift, how, own, gt, parked)
        print(f"   both cameras, on a picture without a ball in the ground truth: {len(none)} boxes; at {len(there)} of them the other "
              f"camera's picture has its ball on the pair's box there (the ball, hidden in this picture)" + (": " + " ".join(f[:11] for f in there) if there else ""))
        with_place = {f: b for name, _ in SOURCES[:-1] for f, b in by[name].items()}
        print(agree.line("all with a place", agree.tally(with_place, files, gt, parked)))
        print(agree.line("and the flying ball", agree.tally({**with_place, **by[SOURCES[-1][0]]}, files, gt, parked)))
    print("->", out)


if __name__ == "__main__":
    main()
