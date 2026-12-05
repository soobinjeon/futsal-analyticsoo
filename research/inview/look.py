"""A recording's own appearance head on the frozen ReID vectors, taught without labels (docs/inview-linker.md).

    python research/inview/look.py HEAD.npz MODEL.json RUN_DIR [RUN_DIR ...] [--hold RUN_DIR ...] [--head HEAD0.npz]

The pipeline's ReID model tells the two teams apart but hardly two team mates in the same bib. A small network
(512 -> HIDDEN -> OUT, unit length) re-weights its vectors for this recording. What it learns from needs no person:
the in-view linker (bridge.py, MODEL.json) and the join through the other camera (xview.py) give groups of boxes
that are one person, and two groups that have a box of the same camera in the same frame are two people.
One training step is one moment of one run: every group with a box of one camera in that frame (and at least
MIN_CLEAN clean boxes) gives PER boxes from anywhere in its life in either camera; the loss pulls boxes of a group
together and pushes the groups of that moment apart (supervised contrastive, temperature TEMP). Groups that never
meet are never pushed apart, since they can be one person.
--head: a second round. The groups are made with the head HEAD0.npz (MODEL.json is then the pair model that was fit
with it): with a head the linker cuts the chains and tracklets that hold two people, so the new head is not told
that those two are one, and longer chains meet more other people to be told apart from.
--hold: runs kept out of the training. For them and for the training runs it prints how well the vectors tell
"same group, >= 2 s apart" from "two groups of one moment" (AUC), for all pairs and for pairs of one team, before
and after the head.
Writes HEAD.npz (two weight matrices; apply() needs numpy only). bridge.py --head HEAD.npz uses it for the pictures
of the atoms; the atoms themselves are still cut on the pipeline's vectors.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("", "research/bev_review", "research/inview"):
    sys.path.insert(0, str(ROOT / p))
import bridge  # noqa: E402
import xview  # noqa: E402

HIDDEN, OUT, TEMP, PER, MIN_CLEAN, STEPS, LR = 256, 128, 0.1, 4, 8, 4000, 1e-3


def apply(head: dict, reid: np.ndarray) -> np.ndarray:
    """The head's vectors (unit length) for ReID vectors; rows without a vector (all zero) stay zero."""
    h = np.maximum(reid.astype(np.float32) @ head["w1"] + head["b1"], 0) @ head["w2"] + head["b2"]
    h /= np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-9)
    return h * (np.abs(reid).sum(1, keepdims=True) > 0)


def people(run: Path, model: dict) -> dict:
    """One run as flat arrays over the boxes of both cameras: reid, group (-1 none), camera (0/1), frame k, clean, team."""
    from measure import load_window
    cams = load_window(run)[2]
    ids = {c: xview.chain_ids(cams, c, model) for c in cams}
    group = xview.join(cams, ids, xview.vectors(cams))[0]
    out = {k: [] for k in ("reid", "group", "cam", "k", "clean", "team")}
    for n, (name, c) in enumerate(sorted(cams.items())):
        over = bridge.overlap(c)
        out["reid"].append(c.reid.astype(np.float32))
        out["group"].append(group[name])
        out["cam"].append(np.full(len(c.conf), n))
        out["k"].append(np.asarray(c.k))
        out["clean"].append((c.conf >= bridge.CLEAN[0]) & (c.h >= bridge.CLEAN[1]) & (over <= bridge.CLEAN[2]) & (np.abs(c.reid).sum(1) > 0))
        out["team"].append(np.array([{"A": 1, "B": 2}.get(t, 0) for t in c.team]))
    return {k: np.concatenate(v) for k, v in out.items()}


def moments(d: dict) -> list:
    """[(groups with a box of one camera in one frame)] with at least two groups that have MIN_CLEAN clean boxes."""
    ok = {g for g, n in zip(*np.unique(d["group"][d["clean"] & (d["group"] >= 0)], return_counts=True)) if n >= MIN_CLEAN}
    out = []
    for cam in (0, 1):
        use = np.flatnonzero((d["cam"] == cam) & (d["group"] >= 0))
        for k in np.unique(d["k"][use]):
            g = sorted(set(d["group"][use[d["k"][use] == k]].tolist()) & ok)
            if len(g) >= 2:
                out.append(g)
    return out


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if not len(pos) or not len(neg):
        return float("nan")
    rank = np.argsort(np.argsort(np.r_[pos, neg])) + 1
    return float((rank[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def tell_apart(d: dict, vec: np.ndarray, rng, n: int = 20000) -> tuple[float, float]:
    """AUC of the cosine: same group >= 2 s apart against two groups of one moment; (all, both of one team)."""
    rows = {g: np.flatnonzero(d["clean"] & (d["group"] == g)) for g in np.unique(d["group"][d["group"] >= 0])}
    ms = moments(d)
    if not ms:
        return float("nan"), float("nan")
    pos, neg, same = [], [], []
    for _ in range(n):
        g = ms[rng.integers(len(ms))]
        a, b = rng.choice(len(g), 2, replace=False)
        i, j = rng.choice(rows[g[a]]), rng.choice(rows[g[b]])
        neg.append(float(vec[i] @ vec[j]))
        same.append(d["team"][i] > 0 and d["team"][i] == d["team"][j])
        i, j = rng.choice(rows[g[a]], 2)
        if abs(int(d["k"][i]) - int(d["k"][j])) >= 20:
            pos.append(float(vec[i] @ vec[j]))
    pos, neg, same = np.array(pos), np.array(neg), np.array(same)
    return auc(pos, neg), auc(pos, neg[same])


def train(runs: list, seed: int = 0, log=print) -> dict:
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = torch.nn.Sequential(torch.nn.Linear(runs[0]["reid"].shape[1], HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, OUT))
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=1e-4)
    ms = [moments(d) for d in runs]
    rows = [{g: np.flatnonzero(d["clean"] & (d["group"] == g)) for g in np.unique(d["group"][d["group"] >= 0])} for d in runs]
    pick = [r for r in range(len(runs)) if ms[r]]
    for step in range(STEPS):
        r = pick[rng.integers(len(pick))]
        g = ms[r][rng.integers(len(ms[r]))]
        idx = np.concatenate([rng.choice(rows[r][x], PER, replace=False) for x in g])
        lab = torch.tensor(np.repeat(np.arange(len(g)), PER))
        z = torch.nn.functional.normalize(net(torch.from_numpy(runs[r]["reid"][idx])), dim=1)
        sim = z @ z.T / TEMP
        eye = torch.eye(len(lab), dtype=torch.bool)
        logp = sim - torch.logsumexp(sim.masked_fill(eye, -1e9), dim=1, keepdim=True)
        same = (lab[:, None] == lab[None]) & ~eye
        loss = -(logp * same).sum(1).div(same.sum(1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 1000 == 0 or step == STEPS - 1:
            log(f"   step {step}: loss {float(loss.detach()):.3f}")
    w = [p.detach().numpy() for p in net.parameters()]
    return {"w1": w[0].T.copy(), "b1": w[1], "w2": w[2].T.copy(), "b2": w[3]}


def main():
    a = sys.argv[1:]
    if "--head" in a:
        i = a.index("--head")
        bridge.HEAD = dict(np.load(a[i + 1]))
        a = a[:i] + a[i + 2:]
    hold = a[a.index("--hold") + 1:] if "--hold" in a else []
    runs = a[2:a.index("--hold")] if "--hold" in a else a[2:]
    model = json.loads(Path(a[1]).read_text(encoding="utf-8"))
    data = {r: people(Path(r), model) for r in runs + hold}
    head = train([data[r] for r in runs])
    np.savez(a[0], **head)
    rng = np.random.default_rng(1)
    print("AUC same group against two groups of one moment (all pairs; pairs of one team where the run has teams): "
          "the pipeline's vectors -> with the head")
    for name, rs in (("training runs", runs), ("held-out runs", hold)):
        for r in rs:
            before, after = tell_apart(data[r], data[r]["reid"], rng), tell_apart(data[r], apply(head, data[r]["reid"]), rng)
            team = "" if np.isnan(before[1]) else f"; one team {before[1]:.3f} -> {after[1]:.3f}"
            print(f"   {name} {Path(r).name}: {before[0]:.3f} -> {after[0]:.3f}{team}")


if __name__ == "__main__":
    main()
