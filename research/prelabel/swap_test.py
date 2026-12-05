"""Would the two-camera check of build.py notice a SAM 3 track that changes person? Made-up swaps, no ground truth.

    python research/prelabel/swap_test.py PRELABEL.npz [PRELABEL.npz ...]

In the files the check flags (almost) nothing, and passing is no proof. So mistakes are put in: for every two
tracks of a camera whose boxes overlap in some frame (where a tracker does swap), the ids are exchanged from the
frame of the largest overlap on, which makes two tracks that hold two people each, both parts at least MIN_PART
frames long. The check (build.two_people) runs again on the changed tracks. Printed per file: how many swaps, how
many the check flags (either track), and the same split by whether the other camera saw both players around the
swap, i.e. whether each of the four parts has >= MIN_LEN paired frames.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import CAMS, MIN_LEN, load, steps, together, two_people  # noqa: E402

from training.person.eval import iou_matrix  # noqa: E402

MIN_PART = 10


def swaps(d: dict):
    """(track a, track b, frame) of every made-up swap in one camera."""
    ok = d["court"] & (d["track"] >= 0)
    best = {}
    for f in np.unique(d["frame"][ok]):
        i = np.flatnonzero(ok & (d["frame"] == f))
        m = iou_matrix(d["box"][i].astype(float), d["box"][i].astype(float))
        for x in range(len(i)):
            for y in range(x + 1, len(i)):
                a, b = sorted((int(d["track"][i[x]]), int(d["track"][i[y]])))
                if a != b and m[x, y] > best.get((a, b), (0.0, 0))[0]:
                    best[a, b] = (float(m[x, y]), int(f))
    for (a, b), (_, f) in best.items():
        parts = [int((ok & (d["track"] == t) & side).sum()) for t in (a, b) for side in (d["frame"] < f, d["frame"] >= f)]
        if min(parts) >= MIN_PART:
            yield a, b, f


def main():
    total = np.zeros((2, 2), int)                                  # [other camera saw all four parts][caught]
    for path in map(Path, sys.argv[1:]):
        meta, cams = load(path)
        here = np.zeros((2, 2), int)
        for k, c in enumerate(CAMS):
            d, o = cams[c], cams[CAMS[1 - k]]
            p = np.flatnonzero(d["pair"] >= 0)
            o_track, apart = o["track"], together(o["track"], steps(o["t"]), o["box"], o["src"])
            for a, b, f in swaps(d):
                tr = d["track"].copy()
                later = d["frame"] >= f
                tr[later & (d["track"] == a)], tr[later & (d["track"] == b)] = b, a
                bad = two_people(tr[p], o_track[d["pair"][p]], apart)
                seen = min(int(((d["track"][p] == t) & side[p]).sum()) for t in (a, b) for side in (~later, later)) >= MIN_LEN
                here[int(seen), int(a in bad or b in bad)] += 1
        total += here
        n = here.sum()
        print(f"{meta['match']}/{meta['window']}: {n} swaps, flagged {here[:, 1].sum()} ({here[:, 1].sum() / max(n, 1):.2f}) | "
              f"other camera saw both players before and after: {here[1].sum()} swaps, flagged {here[1, 1]} | "
              f"it did not: {here[0].sum()} swaps, flagged {here[0, 1]}", flush=True)
    if len(sys.argv) > 2:
        n = total.sum()
        print(f"all: {n} swaps, flagged {total[:, 1].sum()} ({total[:, 1].sum() / max(n, 1):.2f}) | seen by the other camera: "
              f"{total[1].sum()}, flagged {total[1, 1]} ({total[1, 1] / max(total[1].sum(), 1):.2f}) | not: {total[0].sum()}, flagged {total[0, 1]}")


if __name__ == "__main__":
    main()
