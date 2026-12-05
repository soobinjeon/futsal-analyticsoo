"""Join the in-view tracklets of one camera across gaps, with a pair model that the pre-labels teach
(docs/inview-linker.md).

    python research/inview/bridge.py fit MODEL.json LABEL_DIR RUNS_DIR MATCH CLIP [CLIP ...] [--hold CLIP ...]
    python research/inview/bridge.py score MODEL.json GT_CLIP_DIR CAM VIDEO_OFFSET_S RUN_DIR [RUN_DIR ...]
    python research/inview/bridge.py check MODEL.json LABEL_DIR RUNS_DIR MATCH CLIP [CLIP ...]
    (any of them with --head HEAD.npz: the recording's own appearance head of look.py in place of the ReID vectors)

The pieces to join ("atoms") are the current tracker's in-view tracklets
(futsal.track.tracklets.conservative_tracklets): cut wherever two people come close, so each holds one person
(docs/inview-linker.md). Seven in ten of them are scraps of a few frames from the moments when people overlap;
only the solid ones (at least SOLID frames, at least one clean box) are joined, the scraps stay as they are and
are no rivals either. A pair is a solid atom that ends and one that starts 1..MAX_GAP grid frames later within
reach (REACH); it gets the numbers in FEATURES, and a logistic model turns them into the probability that the two
are the same person.
fit    teaches the model from pre-label clip files (docs/prelabel.md) and the runs they were made from
       (RUNS_DIR/<clip>), both cameras. An atom's person is the SAM 3 track that at least 90 % of its boxes are on;
       tracks the track check flagged count as unknown. Same track: same person. Two tracks that exist together in
       at least 5 frames: two people. Every other pair is left out (SAM 3 gives one person several tracks over a
       clip, so two tracks that never meet say nothing). --hold: clips kept out of the fit, on which the links of
       the rule below are counted at several thresholds: right, wrong, and those the pre-labels cannot judge.
score  links the atoms of the runs and scores them on a tracking ground truth, as pieces.py does.
check  the third check of the pre-labels (docs/prelabel.md): links the atoms of pre-labelled clips and lists every
       link whose two atoms (each at least CHECK_LEN frames) lie on two SAM 3 tracks that exist together. Either
       the link is wrong or a SAM 3 track changed person; the wrong link among the first ones looked at was between
       two atoms of 5 frames. If the link is right, the track before it holds two people when it goes on for more
       than BEYOND seconds after the link (it is on somebody else there), and the track after it when it began
       more than BEYOND seconds before the link. A track that only overlaps the other for a moment is a second
       track on the same person or a slip of under a second, and is not listed. Writes
       LABEL_DIR/<match>_<clip>_links.csv (also when it is empty: the clip was checked);
       research/prelabel/chains.py keeps the suspect tracks out of every chain.
Linking: a pair is linked when its probability is at least P_MIN and its log odds are at least MARGIN above those
of every rival. The rivals of the pair a, b are the other open pairs at its two ends that cannot be true together
with it: a, c unless c starts after b has ended (then a, b, c can be one chain), and d, b unless d ended before a
started. A linked end closes its other pairs, which can settle more pairs, so this repeats until nothing changes.
(Deciding the short gaps first instead, and the long ones among what is left, joined two players who crossed: the
piece right after the crossing took the wrong one of the two before it, whose own piece began a few frames later.)
With the appearance head (--head) every chain is then looked at as a whole (cut): a chain can walk from one person
to another over an atom that holds parts of both, each link looking fine by itself. (Seen on 18 minutes taken as
one stretch: a man with a bag and a player, both in red, became one chain over two links whose atoms were 0.23 and
0.26 apart, each with a probability of 0.98; in the head's vectors one person is within 0.01 of himself, 0.13 at
the 95th percentile, and two people are 0.97 apart.) The chain is cut at the link where all its clean boxes before
the link and all after it look most unlike, if that is more than LOOK_CUT, and the parts are looked at again.
A link that was cut is no pair any more, and the atoms are linked once more without it (and cut, and so on), so
that the two ends it held can go to the pieces they belong to.
(Refusing every link whose atoms are more than 0.15 apart instead also removed the two wrong chains found, but
broke three right links in the two minutes of ground truth: 12 pieces became 15.)
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("", "research/prelabel", "research/sam3_teacher", "research/bev_review", "research/inview"):
    sys.path.insert(0, str(ROOT / p))

MAX_GAP = 100                               # grid frames (10 a second)
REACH = (1.0, 0.5)                          # box heights: the two ends lie within REACH[0] + REACH[1] * gap
N_END, CLEAN = 10, (0.5, 40, 0.2)           # boxes in an end's picture; clean box: conf >=, height >=, IoU with others <=
SOLID, CHECK_LEN, BEYOND = 5, 10, 1.0       # frames, frames, seconds
P_MIN, MARGIN = 0.9, 2.0
HEAD = None                                 # a recording's appearance head (look.py), set by --head
LOOK_CUT, LOOK_MIN_N = 0.3, 5               # with the head: a chain is cut where its two sides look more unlike; clean boxes a side needs
FEATURES = ["picture distance of the two ends", "picture distance of the whole atoms",
            "motion error / height", "distance / height", "|log height ratio|", "log gap", "distance / height / gap"]


def atom(ks: np.ndarray, idx: np.ndarray, box: np.ndarray, reid: np.ndarray, clean: np.ndarray) -> dict:
    """One tracklet: grid frames ks, its boxes (rows idx of the camera), their ReID vectors and which are clean."""
    good = np.flatnonzero(clean & (np.abs(reid).sum(1) > 0))

    def mean(sel):
        if not len(sel):
            return None
        v = reid[sel].astype(float).mean(0)
        return v / max(np.linalg.norm(v), 1e-9)

    top = np.stack([(box[:, 0] + box[:, 2]) / 2, box[:, 1]], 1)        # the head end: the feet are what gets hidden
    h = box[:, 3] - box[:, 1]

    def velocity(sl):
        k, p = ks[sl], top[sl]
        return (p[-1] - p[0]) / max(k[-1] - k[0], 1) if len(k) >= 3 else np.zeros(2)

    return {"k0": int(ks[0]), "k1": int(ks[-1]), "idx": idx, "solid": len(ks) >= SOLID and len(good) > 0, "e0": mean(good[:N_END]), "e1": mean(good[-N_END:]), "ea": mean(good),
            "look": reid[good].astype(float).sum(0), "n": len(good),
            "top0": top[0], "top1": top[-1], "h0": float(np.median(h[:5])), "h1": float(np.median(h[-5:])),
            "v0": velocity(slice(0, 6)), "v1": velocity(slice(-6, None))}


def overlap(c) -> np.ndarray:
    """Per box of a camera: the largest IoU with another box of its frame."""
    from training.person.eval import iou_matrix
    over = np.zeros(len(c.conf))
    for idx in c.by_k.values():
        if len(idx) > 1:
            m = iou_matrix(c.xyxy[idx].astype(float), c.xyxy[idx].astype(float))
            np.fill_diagonal(m, 0)
            over[idx] = m.max(1)
    return over


def breaks(look: np.ndarray, n: np.ndarray, most: float | None = None, least: int = LOOK_MIN_N) -> list[int]:
    """Where a row of pieces changes its look: every j such that pieces j - 1 and j lie on two sides. look: per
    piece the sum of the head's vectors of its clean boxes, n: how many those are. The row is cut where all before
    and all after look most unlike, if that is more than `most` (LOOK_CUT when None; cosine distance of the two
    sums) with at least `least` clean boxes on each side, and the two sides are looked at again. Two neighbouring
    sides that are not unlike after all are then put together again: a row A A B is cut A | A B when that happens
    to be its largest distance, and then A | B."""
    most = LOOK_CUT if most is None else most
    if len(n) < 2:
        return []
    look = np.asarray(look, float).reshape(len(n), -1)
    S, N = np.vstack([np.zeros(look.shape[1]), np.cumsum(look, axis=0)]), np.r_[0, np.cumsum(n)]

    def far(a, j, b):                                                # pieces a..j-1 against pieces j..b-1, for every j given
        u, v = S[j] - S[a], S[b] - S[j]
        return 1 - (u * v).sum(-1) / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-9)
    cuts, todo = [], [(0, len(n))]
    while todo:
        a, b = todo.pop()
        js = np.arange(a + 1, b)
        js = js[(N[js] - N[a] >= least) & (N[b] - N[js] >= least)]
        if len(js):
            d = far(a, js, b)
            if d.max() > most:
                j = int(js[d.argmax()])
                cuts.append(j)
                todo += [(a, j), (j, b)]
    while cuts:
        cuts.sort()
        edge = [0] + cuts + [len(n)]
        d = [float(far(edge[k], edge[k + 1], edge[k + 2])) for k in range(len(cuts))]
        if min(d) > most:
            break
        cuts.pop(int(np.argmin(d)))
    return cuts


def parts(vec: np.ndarray, clean: np.ndarray, most: float | None = None, least: int = LOOK_MIN_N) -> list[np.ndarray]:
    """A tracklet cut where its look changes (breaks, over its clean boxes): [rows of its boxes], in order. vec: the
    head's vector per box. The boxes between two looks (after the last clean box of one, before the first of the
    next: the moment the two people overlap) are a part of their own, which belongs to neither."""
    good = np.flatnonzero(clean & (np.abs(vec).sum(1) > 0))
    out, start = [], 0
    for j in breaks(vec[good], np.ones(len(good), int), most, least):   # good[j - 1] ends one look, good[j] starts the next
        out += [np.arange(start, good[j - 1] + 1), np.arange(good[j - 1] + 1, good[j])]
        start = good[j]
    return [r for r in out + [np.arange(start, len(vec))] if len(r)]


def atoms(cams: dict, cam: str, rate: float = 10.0) -> list[dict]:
    """The tracklets of a camera. HEAD (look.py) replaces the ReID vectors in their pictures, and a tracklet whose
    look changes is cut there (parts): the tracker's tracklet can pass from one person to another who walks by."""
    from futsal.track.tracklets import conservative_tracklets
    c = cams[cam]
    over = overlap(c)
    reid = c.reid
    if HEAD is not None:
        import look
        reid = look.apply(HEAD, c.reid)
    out = []
    for tr in conservative_tracklets(cams, cam, rate):
        ks = np.array(sorted(tr))
        idx = np.array([tr[k].boxes[0][1] for k in ks])
        clean = (c.conf[idx] >= CLEAN[0]) & (c.h[idx] >= CLEAN[1]) & (over[idx] <= CLEAN[2])
        for r in parts(reid[idx], clean) if HEAD is not None else [np.arange(len(ks))]:
            out.append(atom(ks[r], idx[r], c.xyxy[idx[r]].astype(float), reid[idx[r]], clean[r]))
    return out


def pairs(T: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """([n, 3] a, b, gap; [n, len(FEATURES)]) for every solid atom a that ends and solid atom b that starts after it,
    within reach."""
    P, X = [], []
    for a, A in enumerate(T):
        for b, B in enumerate(T):
            gap = B["k0"] - A["k1"]
            if a == b or not 1 <= gap <= MAX_GAP or not (A["solid"] and B["solid"]):
                continue
            h = (A["h1"] + B["h0"]) / 2
            d = float(np.linalg.norm(A["top1"] - B["top0"])) / h
            if d > REACH[0] + REACH[1] * gap:
                continue
            motion = min(np.linalg.norm(A["top1"] + A["v1"] * gap - B["top0"]), np.linalg.norm(B["top0"] - B["v0"] * gap - A["top1"])) / h
            X.append([1 - float(A["e1"] @ B["e0"]), 1 - float(A["ea"] @ B["ea"]),
                      min(motion, 3.0), min(d, 5.0), abs(np.log(A["h1"] / B["h0"])), np.log(gap), min(d / gap, 1.0)])
            P.append((a, b, gap))
    return np.array(P, int).reshape(-1, 3), np.array(X, float).reshape(-1, len(FEATURES))


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> dict:
    """Logistic regression (Newton steps), the two classes weighted alike."""
    mean, scale = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[(X - mean) / scale, np.ones(len(X))]
    sw = np.where(y > 0, (y == 0).sum() / max((y > 0).sum(), 1), 1.0)
    w, reg = np.zeros(Z.shape[1]), l2 * np.diag(np.r_[np.ones(Z.shape[1] - 1), 0.0])
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
        step = np.linalg.solve((Z * (sw * p * (1 - p))[:, None]).T @ Z + reg, Z.T @ (sw * (p - y)) + reg @ w)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return {"features": FEATURES, "mean": mean.tolist(), "scale": scale.tolist(), "weights": w[:-1].tolist(), "bias": float(w[-1])}


def prob(model: dict, X: np.ndarray) -> np.ndarray:
    z = ((X - np.array(model["mean"])) / np.array(model["scale"])) @ np.array(model["weights"]) + model["bias"]
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def link(T: list[dict], P: np.ndarray, p: np.ndarray, p_min: float = P_MIN, margin: float = MARGIN, banned: np.ndarray | None = None) -> tuple[np.ndarray, list]:
    """(chain id per atom, the linked rows of P), see the top. banned: rows of P that are no pairs (not linked, no rivals)."""
    z = np.log(np.clip(p, 1e-12, 1) / np.clip(1 - p, 1e-12, 1))
    k0, k1 = [A["k0"] for A in T], [A["k1"] for A in T]
    nxt, prv, made, todo = {}, {}, [], [i for i in range(len(P)) if banned is None or not banned[i]]
    while True:
        todo = [i for i in todo if P[i, 0] not in nxt and P[i, 1] not in prv]
        by_a, by_b = defaultdict(list), defaultdict(list)
        for i in todo:
            by_a[P[i, 0]].append(i)
            by_b[P[i, 1]].append(i)

        def clear(i):
            a, b = P[i, 0], P[i, 1]
            rivals = [z[j] for j in by_a[a] if j != i and k0[P[j, 1]] <= k1[b]] + [z[j] for j in by_b[b] if j != i and k1[P[j, 0]] >= k0[a]]
            return z[i] - max(rivals, default=-np.inf) >= margin
        new = 0
        for i in sorted((i for i in todo if p[i] >= p_min and clear(i)), key=lambda i: -z[i]):
            if P[i, 0] not in nxt and P[i, 1] not in prv:
                nxt[int(P[i, 0])], prv[int(P[i, 1])] = int(P[i, 1]), int(P[i, 0])
                made.append(i)
                new += 1
        if not new:
            break
    chain = np.arange(len(T))
    for a in range(len(T)):
        r = a
        while r in prv:
            r = prv[r]
        chain[a] = r
    return chain, made


def cut(T: list[dict], P: np.ndarray, made: list, most: float | None = None, least: int = LOOK_MIN_N) -> tuple[np.ndarray, list]:
    """The chains of the linked rows `made`, each looked at as a whole: (chain id per atom, the rows kept). A chain is
    cut at the links where its look changes (breaks, over its atoms)."""
    nxt = {int(P[i, 0]): (int(P[i, 1]), i) for i in made}
    chain, kept = np.arange(len(T)), []
    for a in set(range(len(T))) - {b for b, _ in nxt.values()}:
        seq, rows = [a], []
        while seq[-1] in nxt:
            b, i = nxt[seq[-1]]
            seq.append(b)
            rows.append(i)
        gone = set(breaks([T[x]["look"] for x in seq], [T[x]["n"] for x in seq], most, least)) if rows else set()
        for j, x in enumerate(seq):
            chain[x] = x if j == 0 or j in gone else chain[seq[j - 1]]
        kept += [i for j, i in enumerate(rows, 1) if j not in gone]
    return chain, kept


def chains(T: list[dict], P: np.ndarray, p: np.ndarray, p_min: float = P_MIN, margin: float = MARGIN) -> tuple[np.ndarray, list]:
    """(chain id per atom, the linked rows of P): link(), and with a head cut(). A link that was cut is no pair any
    more and the atoms are linked again without it, until nothing is cut: the two ends it held are free for the
    pieces they belong to."""
    banned = np.zeros(len(P), bool)
    while True:
        chain, made = link(T, P, p, p_min, margin, banned)
        if HEAD is None:
            return chain, made
        chain, kept = cut(T, P, made)
        if len(kept) == len(made):
            return chain, kept
        banned[sorted(set(made) - set(kept))] = True


def sam_people(T: list[dict], t: np.ndarray, box: np.ndarray, d: dict):
    """(SAM 3 track of each atom or None, f(track, track) -> the two exist together) from a camera of a clip file."""
    from chains import TRACK_BIT

    def key(tt, b):
        return round(float(tt), 3), round(float(b[0]), 1), round(float(b[1]), 1)
    row = {key(d["t"][i], d["box"][i]): i for i in np.flatnonzero(d["src"] == 0)}
    flagged = set(d["track"][(d["look"] & TRACK_BIT) > 0].tolist())
    who = []
    for A in T:
        r = [row.get(key(t[i], box[i])) for i in A["idx"]]
        n = Counter(int(d["track"][i]) for i in r if i is not None and d["track"][i] >= 0)
        k, top = n.most_common(1)[0] if n else (None, 0)
        who.append(k if top >= 3 and top >= 0.9 * sum(n.values()) and k not in flagged else None)
    frames = defaultdict(set)
    for f, k in zip(d["frame"].tolist(), d["track"].tolist()):
        if k >= 0:
            frames[k].add(f)
    return who, lambda x, y: len(frames[x] & frames[y]) >= 5


def truth_of(P: np.ndarray, who: list, together) -> np.ndarray:
    """1 same person, 0 two people, -1 the pre-labels cannot tell."""
    y = np.full(len(P), -1)
    for i, (a, b, _) in enumerate(P):
        if who[a] is not None and who[b] is not None:
            y[i] = 1 if who[a] == who[b] else 0 if together(who[a], who[b]) else -1
    return y


def suspects(T: list[dict], P: np.ndarray, made: list, y: np.ndarray, who: list, t: np.ndarray, span: dict) -> list[dict]:
    """The links that the pre-labels call two people, and the SAM 3 tracks that hold two people if the link is right.
    t: time of every box of the camera; span: {track: (first, last time)}."""
    out = []
    for i in made:
        a, b = int(P[i, 0]), int(P[i, 1])
        if y[i] != 0 or min(len(T[a]["idx"]), len(T[b]["idx"])) < CHECK_LEN:
            continue
        ta, tb = float(t[T[a]["idx"][-1]]), float(t[T[b]["idx"][0]])
        hit = [k for k, on in ((who[a], span[who[a]][1] > tb + BEYOND), (who[b], span[who[b]][0] < ta - BEYOND)) if on]
        if hit:
            out.append({"before_track": who[a], "before_until_s": round(ta, 3), "after_track": who[b], "after_from_s": round(tb, 3), "suspects": hit})
    return out


def labelled(labels: Path, runs: Path, match: str, clip: str) -> list:
    """[(camera, atoms, P, X, y, who, time of every box, {track: (first, last time)})] of one pre-labelled clip."""
    from build import load
    from measure import load_window
    cams, out = load_window(runs / clip)[2], []
    lab = load(labels / f"{match}_{clip}.npz")[1]
    for cam in sorted(cams):
        T = atoms(cams, cam)
        P, X = pairs(T)
        d = lab[cam]
        who, together = sam_people(T, cams[cam].t, cams[cam].xyxy, d)
        span = {int(k): (float(d["t"][d["track"] == k].min()), float(d["t"][d["track"] == k].max())) for k in np.unique(d["track"][d["track"] >= 0])}
        out.append((cam, T, P, X, truth_of(P, who, together), who, cams[cam].t, span))
    return out


def main():
    global HEAD
    mode, a = sys.argv[1], sys.argv[2:]
    if "--head" in a:
        i = a.index("--head")
        HEAD = dict(np.load(a[i + 1]))
        a = a[:i] + a[i + 2:]
    if mode == "fit":
        hold = a[a.index("--hold") + 1:] if "--hold" in a else []
        clips = a[4:a.index("--hold")] if "--hold" in a else a[4:]
        data = {clip: labelled(Path(a[1]), Path(a[2]), a[3], clip) for clip in clips + hold}
        X = np.concatenate([X[y >= 0] for clip in clips for _, _, _, X, y, *_ in data[clip]])
        y = np.concatenate([y[y >= 0] for clip in clips for _, _, _, _, y, *_ in data[clip]])
        model = fit_logistic(X, y)
        Path(a[0]).write_text(json.dumps(model, indent=1), encoding="utf-8")
        print(f"fit on {len(clips)} clips: {int((y == 1).sum())} pairs of one person, {int((y == 0).sum())} of two people")
        for name, w in zip(FEATURES, model["weights"]):
            print(f"   {w:+7.2f}  {name}")
        for clip in hold:
            print(f"held out {clip}: links at (P_MIN, MARGIN) -> right / wrong / the pre-labels cannot tell; solid atoms -> chains")
            for p_min, margin in ((0.5, 0.5), (0.5, 1.0), (0.5, 2.0), (0.9, 0.5), (0.9, 1.0), (0.9, 2.0), (0.9, 3.0), (0.98, 2.0)):
                n, atoms_, chains_ = Counter(), 0, 0
                for _, T, P, X, y, *_ in data[clip]:
                    chain, made = chains(T, P, prob(model, X), p_min, margin)
                    n.update(y[made].tolist())
                    ok = [i for i, A in enumerate(T) if A["solid"]]
                    atoms_, chains_ = atoms_ + len(ok), chains_ + len(set(chain[ok].tolist()))
                print(f"   ({p_min}, {margin}): {n[1]} / {n[0]} / {n[-1]}; {atoms_} -> {chains_}")
    elif mode == "score":
        from measure import load_window
        from pieces import Truth
        from score import report
        model, truth, cam = json.loads(Path(a[0]).read_text(encoding="utf-8")), Truth(Path(a[1]), float(a[3])), a[2]
        parts, before, n_atoms, n_links = [], [], 0, 0
        for run in a[4:]:
            cams = load_window(Path(run))[2]
            T = atoms(cams, cam)
            P, X = pairs(T)
            chain, made = chains(T, P, prob(model, X))
            ids, own = np.full(len(cams[cam].conf), -1), np.full(len(cams[cam].conf), -1)
            for i, A in enumerate(T):
                ids[A["idx"]], own[A["idx"]] = chain[i], i
            parts.append((cams[cam].t, cams[cam].xyxy, ids))
            before.append((cams[cam].t, cams[cam].xyxy, own))
            n_atoms, n_links = n_atoms + len(T), n_links + len(made)
        print(f"{n_atoms} atoms, {n_links} links (P_MIN {P_MIN}, MARGIN {MARGIN})")
        for name, pp in (("atoms", before), ("linked", parts)):
            print(name)
            print("\n".join(report(truth.gt, truth.tracks(pp)[0]).split("\n")[1:-1]))
    elif mode == "check":
        import csv
        model, total = json.loads(Path(a[0]).read_text(encoding="utf-8")), Counter()
        for clip in a[4:]:
            rows = []
            for cam, T, P, X, y, who, t, span in labelled(Path(a[1]), Path(a[2]), a[3], clip):
                p = prob(model, X)
                made = chains(T, P, p)[1]
                total.update(y[made].tolist())
                found = suspects(T, P, made, y, who, t, span)
                rows += [{"camera": cam, **{k: v for k, v in r.items() if k != "suspects"}, "suspects": " ".join(map(str, r["suspects"]))} for r in found]
            with open(Path(a[1]) / f"{a[3]}_{clip}_links.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, ["camera", "before_track", "before_until_s", "after_track", "after_from_s", "suspects"])
                w.writeheader()
                w.writerows(rows)
            print(f"{a[3]}_{clip}: {len(rows)} links say that a SAM 3 track holds two people"
                  + "".join(f"\n   {r['camera']} track {r['before_track']} until {r['before_until_s']:.1f} s = track {r['after_track']} from "
                            f"{r['after_from_s']:.1f} s; holds two people: {r['suspects']}" for r in rows))
        print(f"all clips: links on one SAM 3 track {total[1]}, across two that exist together {total[0]}, the pre-labels cannot tell {total[-1]}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
