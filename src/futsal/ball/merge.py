"""Two resolutions' ball candidates into one list per frame: boxes by confidence, a box overlapping a kept one at
IoU >= 0.3 is dropped (the 1280 and 1920 passes find different balls).

    python -m futsal.ball.merge raw_1280.csv raw_1920.csv merged.csv
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict

IOU_SAME = 0.3
CONF_SHOWN = 0.25        # only for the log line


def load(path: str) -> dict[str, list[tuple]]:
    d = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            d[r["t"]]
            if r["conf"] != "":
                d[r["t"]].append(tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2", "conf")))
    return d


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0


def merge(path_a: str, path_b: str, out_csv: str, log=print) -> dict:
    a, b = load(path_a), load(path_b)
    ts = sorted(set(a) | set(b), key=float)
    has = lambda d, t: any(x[4] >= CONF_SHOWN for x in d.get(t, []))
    only_a = sum(1 for t in ts if has(a, t) and not has(b, t))
    only_b = sum(1 for t in ts if has(b, t) and not has(a, t))
    both = sum(1 for t in ts if has(a, t) and has(b, t))
    log(f"후보(>={CONF_SHOWN})가 있는 프레임: 1280만 {only_a}, 1920만 {only_b}, 둘 다 {both}")
    merged, nboxes = {}, 0
    for t in ts:
        kept = []
        for bx in sorted(a.get(t, []) + b.get(t, []), key=lambda x: -x[4]):
            if all(iou(bx, k) < IOU_SAME for k in kept):
                kept.append(bx)
        merged[t] = kept
        nboxes += len(kept)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "x1", "y1", "x2", "y2", "conf"])
        for t in ts:
            if merged[t]:
                for x in merged[t]:
                    w.writerow([t] + [round(v, 3) for v in x])
            else:
                w.writerow([t, "", "", "", "", ""])
    with_cands = sum(1 for t in ts if any(x[4] >= CONF_SHOWN for x in merged[t]))
    log(f"합친 후보 박스 {nboxes}개 (1280 {sum(len(v) for v in a.values())}개 + 1920 {sum(len(v) for v in b.values())}개)")
    log(f"합친 후보가 있는 프레임(>={CONF_SHOWN}): {with_cands}")
    return {"boxes": nboxes, "frames_with_candidates": with_cands}


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if len(a) != 3:
        raise SystemExit(__doc__)
    merge(*a)


if __name__ == "__main__":
    main()
