"""Two ball models' candidates put together (docs/ball-3d.md section 18), without running a model again.

    python research/ball3d/ensemble.py score GT_DIR FRAMES.json A_CAM1.csv A_CAM2.csv B_CAM1.csv B_CAM2.csv
    python research/ball3d/ensemble.py join  A.csv B.csv OUT.csv [--rule both]

The CSVs are the candidates of a whole video (training.ball.seq.detect), of the same video by two models.
score  counts each model and each rule on the ground-truth pictures, as training.ball.seq.score counts (the picture's
       frame from FRAMES.json, research/ball3d/clip_frames.py's or training.ball.gt_new's).
join   writes the candidates of a rule as a CSV of the same form, for game.py, labels.py and path.py.
Rules (two boxes are one when IoU >= 0.3 or the centres are NEAR_PX apart):
  both   only the boxes both models have; the mean box and the mean conf
  mean   every box; a box of one model only gets (conf + FLOOR) / 2 (the other's heatmap is under the CSV's floor)
  union  every box; where both have it, the higher conf (what game.results does with two files)
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.ball import eval as score  # noqa: E402
from training.ball.seq.score import by_width, line, tally  # noqa: E402

FLOOR = 0.05                     # the most the other heatmap can be where its CSV has no box (the CSVs keep 0.05 up)
NEAR_PX = 6.0
RULES = ("both", "mean", "union")


def read(path: str) -> tuple:
    """(the t of every result, [result] -> [[x1, y1, x2, y2, conf]]): the i-th different t is result i."""
    ts, rows, last = [], [], None
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["t"] != last:
                ts.append(r["t"])
                rows.append([])
                last = r["t"]
            if r["x1"]:
                rows[-1].append([float(r[c]) for c in ("x1", "y1", "x2", "y2", "conf")])
    return ts, rows


def same(a, b) -> bool:
    return score.iou(a, b) >= 0.3 or np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2) <= NEAR_PX


def join(A: list, B: list, rule: str) -> list:
    out, used = [], set()
    for a in sorted(A, key=lambda b: -b[4]):
        js = [j for j, b in enumerate(B) if j not in used and same(a, b)]
        if js:
            j = max(js, key=lambda j: B[j][4])
            used.add(j)
            b = B[j]
            if rule == "union":
                out.append(list(a if a[4] >= b[4] else b))
            else:
                out.append([*((np.array(a[:4]) + np.array(b[:4])) / 2).tolist(), (a[4] + b[4]) / 2])
        elif rule == "mean":
            out.append([*a[:4], (a[4] + FLOOR) / 2])
        elif rule == "union":
            out.append(list(a))
    for j, b in enumerate(B):
        if j not in used and rule != "both":
            out.append([*b[:4], (b[4] + FLOOR) / 2] if rule == "mean" else list(b))
    return out


def score_all(gt_dir: Path, frames: Path, a: list, b: list) -> None:
    table = json.loads(frames.read_text())
    files, gt = score.load_gt(gt_dir)
    parked = score.load_parked(gt_dir)
    data = {}
    for cam, fa, fb in zip(("cam1", "cam2"), a, b):
        ta, ra = read(fa)
        tb, rb = read(fb)
        n = min(len(ra), len(rb))
        assert ta[:n] == tb[:n], f"{fa} and {fb} are not of the same frames"
        data[cam] = (ra[:n], rb[:n])
    for name in ("A", "B", *RULES):
        pred = {}
        for f in files:
            cam = f.split("_")[0]
            ra, rb = data[cam]
            i = table[cam][int(f.split("_")[1][1:])]
            if i >= len(ra):
                pred[f] = []
            else:
                pred[f] = [tuple(x) for x in (ra[i] if name == "A" else rb[i] if name == "B" else join(ra[i], rb[i], name))]
        print(f"== {name}")
        for t in (0.3, 0.4, 0.5):
            print(f"   conf >= {t}: {line(tally(pred, files, gt, parked, t))}")
        print("   by width (<10, 10-14, 14-20, 20+) at 0.4: " + ", ".join(f"{k}/{n}" for n, k in by_width(pred, gt, 0.4)))


def write(fa: str, fb: str, out: str, rule: str) -> None:
    ta, ra = read(fa)
    tb, rb = read(fb)
    n = min(len(ra), len(rb))
    assert ta[:n] == tb[:n], f"{fa} and {fb} are not of the same frames"
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "x1", "y1", "x2", "y2", "conf"])
        for t, A, B in zip(ta[:n], ra[:n], rb[:n]):
            m = sorted(join(A, B, rule), key=lambda b: -b[4])
            if not m:
                w.writerow([t, "", "", "", "", ""])
            for b in m:
                w.writerow([t, *(round(v, 1) for v in b[:4]), round(b[4], 3)])
    print("->", out, f"({rule})")


def main():
    a = sys.argv[1:]
    if a[:1] == ["score"] and len(a) == 7:
        score_all(Path(a[1]), Path(a[2]), a[3:5], a[5:7])
    elif a[:1] == ["join"] and len(a) >= 4:
        rule = a[a.index("--rule") + 1] if "--rule" in a else "both"
        assert rule in RULES, f"rule: one of {RULES}"
        write(a[1], a[2], a[3], rule)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
