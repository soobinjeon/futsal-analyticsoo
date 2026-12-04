"""BEV review (docs/bev-review.md), step 3: the pipeline's cubic alignment vs a per-camera pixel correction of the
foot point, on every in-court box, split by whether the other camera can see that spot at all.

    python research/bev_review/compare.py OUT_DIR RUN_DIR [...]     (OUT_DIR of measure.py, the same run folders)

Per box: the pipeline's move (half its window's cubic field, align.aligned) and the pixel model's move (foot_fit
model B: delta px up the image, delta per camera fitted on all windows of the match), and how far apart they land.
Then the clock per window (align.estimate_clock on two 30 s halves: the best shift of cam2 against cam1 from the
players) and the cubic move of cam1 at fixed court points in every window (a stable correction would barely change).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from foot_fit import fit  # noqa: E402
from measure import court, load_window, window_key  # noqa: E402
from futsal.track.align import aligned, estimate_clock  # noqa: E402


def stretches(cam):
    tl = cam.cal if isinstance(cam.cal, list) else [(0.0, cam.cal)]
    ends = [s for s, _ in tl[1:]] + [np.inf]
    return [(s0, s1, c) for (s0, c), s1 in zip(tl, ends)]


def step_down(cam, m):
    g = np.full((int(m.sum()), 2), np.nan)
    t, foot = cam.t[m], cam.foot[m]
    for s0, s1, c in stretches(cam):
        r = (t >= s0) & (t < s1)
        if r.any():
            g[r] = c.to_pitch(foot[r] + [0, 1.0]) - c.to_pitch(foot[r])
    return g


def sees(cam, xy, t):
    """Has camera `cam` these ground points in its picture at times t? (start-aligned copies: one clock)"""
    ok = np.zeros(len(xy), bool)
    for s0, s1, c in stretches(cam):
        r = (t >= s0) & (t < s1)
        if r.any():
            uv = c.to_image(xy[r])
            ok[r] = ((uv[:, 0] >= 0) & (uv[:, 0] < 1920) & (uv[:, 1] >= 0) & (uv[:, 1] < 1080)
                     & (np.linalg.norm(c.to_pitch(uv) - xy[r], axis=1) < 0.05))
    return ok


def half_move(W, xy):
    return aligned(xy, W, court) - xy


def main():
    out = Path(sys.argv[1])
    W = list(np.load(out / "pairs.npy", allow_pickle=True))
    rep = json.loads((out / "report.json").read_text())
    runs = list(map(Path, sys.argv[2:]))
    delta = {m: fit([w for w in W if w["key"].startswith(m + "/")], "B") for m in {r.parent.name for r in runs}}
    for m, d in sorted(delta.items()):
        print(f"pixel model {m}: cam1 {d[0]:.2f} px, cam2 {d[1]:.2f} px")
    print(f"\n{'window':>14} {'camera':>6} {'spot seen by':>14} {'boxes':>6} {'cubic move':>10} {'pixel move':>10} "
          f"{'apart med':>9} {'apart p90':>9}   (m)")
    fields = []
    for run in runs:
        key = window_key(run)
        s, start, cams = load_window(run)
        coef = rep[key]["coef"]
        fields.append((key, coef))
        for i, (n, other) in enumerate((("cam1", "cam2"), ("cam2", "cam1"))):
            c, o = cams[n], cams[other]
            m = court.contains(c.xy_raw, 0.0) & (c.conf >= 0.5)
            xy = c.xy_raw[m]
            cub = half_move(coef[n], xy)
            pix = -delta[run.parent.name][i] * step_down(c, m)
            both = sees(o, xy, c.t[m])
            for name, r in (("both", both), ("this one only", ~both)):
                if r.sum() < 10:
                    continue
                apart = np.linalg.norm(cub[r] - pix[r], axis=1)
                print(f"{key:>14} {n:>6} {name:>14} {r.sum():6d} {np.median(np.linalg.norm(cub[r], axis=1)):10.2f} "
                      f"{np.median(np.linalg.norm(pix[r], axis=1)):10.2f} {np.median(apart):9.2f} {np.percentile(apart, 90):9.2f}")
        clk = estimate_clock(cams["cam1"], cams["cam2"], 10.0, window_s=30.0, step=1)
        print(f"{'':>14} clock: best shift of cam2 per 30 s half (s): {clk and clk['shift_s']}")

    pts = {"(4, 10)": (4, 10), "(20, 10) centre": (20, 10), "(36, 10)": (36, 10), "(2, 2) corner": (2, 2),
           "(38, 18) corner": (38, 18), "(2, 18) corner": (2, 18), "(38, 2) corner": (38, 2)}
    for match in sorted({k.split("/")[0] for k, _ in fields}):
        fs = [(k, c) for k, c in fields if k.startswith(match + "/")]
        print(f"\n{match}: cubic move of cam1 at fixed court points, per window (m, x / y)")
        for label, p in pts.items():
            v = np.array([half_move(c["cam1"], np.array([p], float))[0] for _, c in fs])
            print(f"  {label:16} " + "  ".join(f"({x:+.2f},{y:+.2f})" for x, y in v)
                  + f"   spread {np.linalg.norm(v.std(0)):.2f}")


if __name__ == "__main__":
    main()
