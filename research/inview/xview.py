"""Join one camera's chains of the in-view linker through the other camera's chains (docs/inview-linker.md).

    python research/inview/xview.py MODEL.json GT_CLIP_DIR CAM VIDEO_OFFSET_S RUN_DIR [RUN_DIR ...] [--head HEAD.npz]

Each camera's atoms are linked by bridge.py (MODEL.json from its fit). Then, per grid frame, the people of the two
cameras on the court are matched by their place on the court (one to one, the nearest overall): a match counts when
the two are within GATE metres and nobody else is within TIE metres of being as near. A chain of one camera and a
chain of the other are joined when they are matched in at least MIN_PAIR frames and in at least SHARE of the frames
in which either is matched to anything while the other exists, strongest first; a join that would put two chains
of one camera that exist at the same time (>= 5 frames) into one group is refused. These are the rules of
research/prelabel/chains.py, on the linker's chains instead of SAM 3 tracks.
Prints pieces and mixed (research/sam3_teacher/score.py) of CAM against the ground truth: the linker alone, and
with the other camera.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
for p in ("", "research/sam3_teacher", "research/bev_review", "research/inview"):
    sys.path.insert(0, str(ROOT / p))
import bridge  # noqa: E402

GATE, TIE, MIN_PAIR, SHARE, CLASH = 1.0, 0.3, 10, 0.8, 5


def chain_ids(cams: dict, cam: str, model: dict) -> np.ndarray:
    """Chain of every box of the camera (-1: in no atom)."""
    T = bridge.atoms(cams, cam)
    P, X = bridge.pairs(T)
    chain = bridge.link(T, P, bridge.prob(model, X))[0]
    ids = np.full(len(cams[cam].conf), -1)
    for i, A in enumerate(T):
        ids[A["idx"]] = chain[i]
    return ids


def join(cams: dict, ids: dict) -> tuple[dict, int, int]:
    """({camera: group of every box}, joins made, joins refused). cams: {camera: boxes with k, by_k, xy, in_court},
    exactly two; ids: {camera: chain of every box}."""
    (n1, c1), (n2, c2) = sorted(cams.items())
    when = defaultdict(set)
    for cam, c in cams.items():
        for i in np.flatnonzero(ids[cam] >= 0):
            when[cam, int(ids[cam][i])].add(int(c.k[i]))
    n, seen = Counter(), defaultdict(Counter)
    for k in sorted(set(c1.by_k) & set(c2.by_k)):
        i1 = [i for i in c1.by_k[k] if ids[n1][i] >= 0 and c1.in_court[i]]
        i2 = [i for i in c2.by_k[k] if ids[n2][i] >= 0 and c2.in_court[i]]
        if not i1 or not i2:
            continue
        D = np.linalg.norm(c1.xy[i1][:, None] - c2.xy[i2][None], axis=2)
        for a, b in zip(*linear_sum_assignment(D)):
            other = min(np.delete(D[a], b).min(initial=np.inf), np.delete(D[:, b], a).min(initial=np.inf))
            if D[a, b] > GATE or other - D[a, b] < TIE:
                continue
            A, B = (n1, int(ids[n1][i1[a]])), (n2, int(ids[n2][i2[b]]))
            n[A, B] += 1
            for j in i2:                                             # A was matched while this chain of the other camera existed
                seen[A][n2, int(ids[n2][j])] += 1
            for j in i1:
                seen[B][n1, int(ids[n1][j])] += 1
    parent, members = {x: x for x in when}, {x: [x] for x in when}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    made = refused = 0
    for (A, B), v in sorted(n.items(), key=lambda kv: -kv[1]):
        if v < MIN_PAIR or v < SHARE * max(seen[A][B], seen[B][A]):
            continue
        ra, rb = find(A), find(B)
        if ra == rb:
            continue
        if any(x[0] == y[0] and len(when[x] & when[y]) >= CLASH for x in members[ra] for y in members[rb]):
            refused += 1
            continue
        parent[rb] = ra
        members[ra] += members[rb]
        made += 1
    number, out = {}, {}
    for cam, c in cams.items():
        out[cam] = np.full(len(ids[cam]), -1)
        for i in np.flatnonzero(ids[cam] >= 0):
            out[cam][i] = number.setdefault(find((cam, int(ids[cam][i]))), len(number))
    return out, made, refused


def main():
    from measure import load_window
    from pieces import Truth
    from score import report
    a = sys.argv[1:]
    if "--head" in a:                                                # the recording's appearance head (look.py)
        i = a.index("--head")
        bridge.HEAD = dict(np.load(a[i + 1]))
        a = a[:i] + a[i + 2:]
    model, truth, cam = json.loads(Path(a[0]).read_text(encoding="utf-8")), Truth(Path(a[1]), float(a[3])), a[2]
    alone, both, made, refused = [], [], 0, 0
    for run in a[4:]:
        cams = load_window(Path(run))[2]
        ids = {c: chain_ids(cams, c, model) for c in cams}
        group, m, r = join(cams, ids)
        made, refused = made + m, refused + r
        alone.append((cams[cam].t, cams[cam].xyxy, ids[cam]))
        both.append((cams[cam].t, cams[cam].xyxy, group[cam]))
    for name, parts in (("the linker alone", alone), (f"with the other camera ({made} joins, {refused} refused)", both)):
        print(name)
        print("\n".join(report(truth.gt, truth.tracks(parts)[0]).split("\n")[1:-1]))


if __name__ == "__main__":
    main()
