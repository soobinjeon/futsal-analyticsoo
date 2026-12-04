"""BEV review (docs/bev-review.md), step 2: is the gap between the cameras the foot point (box bottom)?

    python research/bev_review/foot_fit.py OUT_DIR      (OUT_DIR of measure.py)

Each camera's foot point = the player's ground point moved towards that camera. Models of that move, fitted on the
pairs (gap d = cam2 - cam1), compared by the gap they leave:
  A  a fixed distance on the ground towards each camera (beta1, beta2 m)
  B  a fixed number of pixels down the image (delta1, delta2 px): move = delta * ground step of 1 px down
  C  a share of the box height down the image (kappa1, kappa2 x box height px)
A-C are scored leave-one-window-out (parameters from the other windows, of the same match); "cubic" is the
pipeline's alignment fitted on the window itself (20 numbers per window), for scale. With the cameras on opposite
corners, the two lines of sight are nearly one line, so only the sum of the two cameras' moves is well determined.
"""
import sys
from pathlib import Path

import numpy as np


def design(w, model):
    """Columns X with d ~ X @ params (each pair gives an x row and a y row)."""
    if model == "A":            # cam1 = true + b1 t1, cam2 = true + b2 t2  ->  d = b2 t2 - b1 t1
        cols = [-w["t1"], w["t2"]]
    elif model == "B":
        cols = [-w["g1"], w["g2"]]
    else:
        cols = [-w["g1"] * w["h1"][:, None], w["g2"] * w["h2"][:, None]]
    return np.stack([c.reshape(-1) for c in cols], 1)


def fit(ws, model):
    X = np.concatenate([design(w, model) for w in ws])
    y = np.concatenate([w["d"].reshape(-1) for w in ws])
    return np.linalg.lstsq(X, y, rcond=None)[0]


def left(w, model, p):
    return w["d"] - (design(w, model) @ p).reshape(-1, 2)


def med(r):
    return float(np.median(np.linalg.norm(r, axis=1)))


def main():
    W = list(np.load(Path(sys.argv[1]) / "pairs.npy", allow_pickle=True))
    matches = sorted({w["key"].split("/")[0] for w in W})
    for match in matches:
        ws = [w for w in W if w["key"].startswith(match + "/")]
        print(f"== {match}")
        print(f"{'window':>14} {'pairs':>6} {'raw':>6} {'A':>6} {'B':>6} {'C':>6} {'cubic':>6}   (median gap left, m)")
        for i, w in enumerate(ws):
            others = [x for j, x in enumerate(ws) if j != i] or ws
            row = [med(w["d"])] + [med(left(w, m, fit(others, m))) for m in "ABC"] + [med(w["da"])]
            print(f"{w['key']:>14} {len(w['d']):6d} " + " ".join(f"{v:6.3f}" for v in row))
        for m, unit in (("A", "m"), ("B", "px"), ("C", "x box height")):
            p = fit(ws, m)
            print(f"  model {m}: cam1 {p[0]:.3f} {unit}, cam2 {p[1]:.3f} {unit}, sum {p.sum():.3f}")
        p = fit(ws, "B")
        mid = np.concatenate([w["mid"] for w in ws])
        r = np.concatenate([left(w, "B", p) for w in ws])
        d = np.concatenate([w["d"] for w in ws])
        print("  by x band (m): pairs, raw median gap, left after B")
        for lo in range(0, 40, 8):
            m = (mid[:, 0] >= lo) & (mid[:, 0] < lo + 8)
            if m.sum() > 20:
                print(f"    x {lo:2d}-{lo + 8:2d}: {m.sum():5d} {med(d[m]):.3f} {med(r[m]):.3f}")


if __name__ == "__main__":
    main()
