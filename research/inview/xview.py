"""Join one camera's chains of the in-view linker through the other camera's chains (docs/inview-linker.md).

    python research/inview/xview.py MODEL.json GT_CLIP_DIR CAM VIDEO_OFFSET_S RUN_DIR [RUN_DIR ...] [--head HEAD.npz]
                                    [--joined] [--trackeval]

Each camera's atoms are linked by bridge.py (MODEL.json from its fit). Then, per grid frame, the people of the two
cameras on the court are matched by their place on the court (one to one, the nearest overall): a match counts when
the two are within GATE metres and nobody else is within TIE metres of being as near. A chain of one camera and a
chain of the other are joined when they are matched in at least MIN_PAIR frames and in at least SHARE of the frames
in which either is matched to anything while the other exists, strongest first; a join that would put two chains
of one camera that exist at the same time (>= 5 frames) into one group is refused. These are the rules of
research/prelabel/chains.py, on the linker's chains instead of SAM 3 tracks.
Prints pieces and mixed (research/sam3_teacher/score.py) of CAM against the ground truth: the atoms, the linker
alone, and with the other camera.
--joined     the runs are consecutive clips and are taken as one stretch (their boxes put after one another), so
             that no clip border cuts a player's track: what a run over the whole game would give
--trackeval  also HOTA, IDF1 and the rest (needs the TrackEval package), with every atom outside a chain as an id
             of its own, and again without the ids of under 5 boxes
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


def joined(loaded: list) -> dict:
    """Consecutive runs as one stretch. loaded: [(start s, {camera: CamBoxes})] in order; grid frames count from the
    first run's start."""
    import dataclasses
    out = {}
    for name in loaded[0][1]:
        cs = [cams[name] for _, cams in loaded]
        kw = {}
        for f in dataclasses.fields(cs[0]):
            v = [getattr(c, f.name) for c in cs]
            if f.name == "k":
                kw["k"] = np.concatenate([np.where(k >= 0, k + int(round((start - loaded[0][0]) * 10)), -1) for k, (start, _) in zip(v, loaded)])
            elif isinstance(v[0], np.ndarray):
                kw[f.name] = np.concatenate(v)
        c = dataclasses.replace(cs[0], **kw)
        order = np.argsort(c.k, kind="stable")
        ks = c.k[order]
        c.by_k = {int(k): order[ks == k] for k in np.unique(ks[ks >= 0])}
        out[name] = c
    return out


def chain_ids(cams: dict, cam: str, model: dict, linked: bool = True) -> np.ndarray:
    """Chain of every box of the camera (-1: in no atom). linked False: the atoms as they are."""
    T = bridge.atoms(cams, cam)
    P, X = bridge.pairs(T)
    chain = bridge.link(T, P, bridge.prob(model, X))[0] if linked else np.arange(len(T))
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
    from score import report, score
    a = sys.argv[1:]
    if "--head" in a:                                                # the recording's appearance head (look.py)
        i = a.index("--head")
        bridge.HEAD = dict(np.load(a[i + 1]))
        a = a[:i] + a[i + 2:]
    one, full = "--joined" in a, "--trackeval" in a
    a = [x for x in a if x not in ("--joined", "--trackeval")]
    model, clip, cam = json.loads(Path(a[0]).read_text(encoding="utf-8")), Path(a[1]), a[2]
    truth = Truth(clip, float(a[3]))
    loaded = [(start, cams) for _, start, cams in (load_window(Path(run)) for run in a[4:])]
    stretches = [joined(loaded)] if one else [cams for _, cams in loaded]
    parts, made, refused = {"the atoms": [], "the linker alone": [], "with the other camera": []}, 0, 0
    for cams in stretches:
        ids = {c: chain_ids(cams, c, model) for c in cams}
        group, m, r = join(cams, ids)
        made, refused = made + m, refused + r
        for name, x in zip(parts, (chain_ids(cams, cam, model, linked=False), ids[cam], group[cam])):
            parts[name].append((cams[cam].t, cams[cam].xyxy, x))
    print(f"{len(stretches)} stretch(es); the other camera: {made} joins, {refused} refused")
    for name, pp in parts.items():
        print(name)
        if not full:
            print("\n".join(report(truth.gt, truth.tracks(pp)[0]).split("\n")[1:-1]))
            continue
        print("\n".join(score(clip, truth.gt, truth.tracks(pp)[0], Path(a[0]).with_suffix(".mot.tmp")).split("\n")[1:-1]))
        solid = []
        for t, box, x in pp:
            ids_, n = np.unique(x[x >= 0], return_counts=True)
            solid.append((t, box, np.where(np.isin(x, ids_[n < 5]), -1, x)))
        print("   without the ids of under 5 boxes: " + score(clip, truth.gt, truth.tracks(solid)[0], Path(a[0]).with_suffix(".mot.tmp")).split("\n")[1].strip())


if __name__ == "__main__":
    main()
