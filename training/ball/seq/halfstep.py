"""Candidates of a multi-frame model whose labels were half a step off, put on the frames they belong to.

    python -m training.ball.seq.halfstep OLD.csv OUT.csv [--px 6]

Up to seq_v6 the labels of a 60 fps video sat one video frame before the frame the crop was cut round (docs/
ball-3d.md section 12), and train.py turns half of the crops round in time: the model learned to mark a moving
ball halfway between the middle frame and each of its neighbours. OLD.csv is detect.py's file of such a model as
detect.py was then: result i is the video's frame 2 i + 1 seen with the frames 2 i - 1 and 2 i + 3, and a moving ball
has two boxes in it, where it was in the frames 2 i and 2 i + 2. Frame 2 i is in the results i - 1 and i. OUT.csv's
result i is the video's frame 2 i, as detect.py writes now: the boxes that both results have within PX pixels of
each other, at their mean (nearest first, each box once). A slow ball has one box in each result, a step apart, and
their mean is its place in frame 2 i too. A box without a partner is dropped.
Only for a video read with stride 2: with stride 1 the labels were on the right frame.
"""
import csv
import sys

import numpy as np

PX, SIZE = 6.0, (0.6, 1.7)


def both(a: np.ndarray, b: np.ndarray, px: float = PX) -> np.ndarray:
    """The boxes (k, 5) that a and b (x1 y1 x2 y2 conf) have in common: centres within px, widths within SIZE."""
    if not len(a) or not len(b):
        return np.zeros((0, 5))
    ca, cb = (a[:, :2] + a[:, 2:4]) / 2, (b[:, :2] + b[:, 2:4]) / 2
    d = np.linalg.norm(ca[:, None] - cb[None], axis=2)
    ratio = (b[:, 2] - b[:, 0])[None] / (a[:, 2] - a[:, 0])[:, None]
    d[(ratio < SIZE[0]) | (ratio > SIZE[1])] = np.inf
    out, used_a, used_b = [], set(), set()
    for k in np.argsort(d, axis=None):
        i, j = divmod(int(k), len(b))
        if d[i, j] > px:
            break
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            out.append((a[i] + b[j]) / 2)
    return np.array(out).reshape(-1, 5)


def main():
    a = sys.argv[1:]
    px = PX
    if "--px" in a:
        i = a.index("--px")
        px, a = float(a[i + 1]), a[:i] + a[i + 2:]
    times, results = [], []
    with open(a[0], encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            if not times or r["t"] != times[-1]:
                times.append(r["t"])
                results.append([])
            if r["x1"]:
                results[-1].append([float(r[c]) for c in ("x1", "y1", "x2", "y2", "conf")])
    results = [np.array(r, float).reshape(-1, 5) for r in results]
    n_in, n_out = sum(len(r) for r in results), 0
    with open(a[1], "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "x1", "y1", "x2", "y2", "conf"])
        for i, t in enumerate(times):
            boxes = both(results[i - 1], results[i], px) if i else np.zeros((0, 5))
            n_out += len(boxes)
            if not len(boxes):
                w.writerow([t, "", "", "", "", ""])
            for b in boxes[np.argsort(-boxes[:, 4])] if len(boxes) else []:
                w.writerow([t, *(round(float(v), 1) for v in b[:4]), round(float(b[4]), 3)])
    print(f"{a[0]}: {len(times)} results, {n_in} boxes -> {n_out} boxes that two results in a row have within {px} px -> {a[1]}")


if __name__ == "__main__":
    main()
