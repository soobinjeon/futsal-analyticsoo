"""Score SAM 3 tracks (run.py) on the player-tracking ground truth: how much is left for a person to fix?

    python research/sam3_teacher/score.py GT_CLIP_DIR MOT_FILE [MOT_FILE ...]

GT_CLIP_DIR: FUTSAL_DATA/datasets/person_mot_1008/<clip> (gt/gt.txt: class 1 player, 2 nonplayer). Every row of a
MOT_FILE counts as a person, whatever its class column says. Prints per file
  TrackEval   HOTA, DetA, AssA, IDF1, MOTA, IDSW (training.person.eval.score_mot; nonplayers are distractors)
  found       share of the player boxes with a track box at IoU >= 0.5, all and by box height
  pieces      tracks per player (>= MIN_LEN matched frames each), the share of the player's found frames that its
              longest track holds, and how often the track on a player changes from one frame to the next (two
              tracks on one player take turns): what has to be joined by hand
  mixed       tracks that hold two players (each >= MIN_LEN frames) and the frames on the minority player: what has
              to be cut by hand, the costly kind
  extra       track boxes on no player and no nonplayer box
and the same again after two automatic clean-ups: a track that was away for more than GAP frames comes back under a
new id (SAM 3 can wake an old track up on another person), and training.eval.sam3_gt.dedup_rows takes out double
tracks (two tracks on one person: the short one inside a long one is dropped, two that coincide whenever both exist
are joined).
The ground truth was made by correcting SAM 3 output at 644 px, so its boxes are SAM 3's own where nobody changed
them: "found" and DetA flatter SAM 3, most of all at 644.
"""
import contextlib
import io
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.eval.sam3_gt import dedup_rows  # noqa: E402
from training.person.eval import iou_matrix, load_mot, score_mot  # noqa: E402

IOU, MIN_LEN, GAP = 0.5, 5, 30
for _n, _t in (("float", float), ("int", int)):            # TrackEval still uses the aliases numpy removed
    if _n not in np.__dict__:
        setattr(np, _n, _t)
HEIGHTS = ((0, 60), (60, 100), (100, 160), (160, 10000))


def match(gt: dict, tr: dict):
    """[(frame, gt id, track id, gt box height)] at IoU >= IOU, players only; and the number of extra track boxes."""
    hits, extra = [], 0
    for fr in sorted(set(gt) | set(tr)):
        g, t = gt.get(fr, []), tr.get(fr, [])
        pl = [x for x in g if x[5] == 1]
        other = np.array([x[:4] for x in g if x[5] != 1]).reshape(-1, 4)
        tb = np.array([x[:4] for x in t]).reshape(-1, 4)
        used = set()
        if pl and len(tb):
            m = iou_matrix(np.array([x[:4] for x in pl]), tb)
            for i, j in zip(*linear_sum_assignment(-m)):
                if m[i, j] >= IOU:
                    hits.append((fr, pl[i][4], t[j][4], pl[i][3] - pl[i][1]))
                    used.add(j)
        rest = [j for j in range(len(tb)) if j not in used]
        if rest:
            o = iou_matrix(tb[rest], other).max(1) if len(other) else np.zeros(len(rest))
            extra += int((o < IOU).sum())
    return hits, extra


def report(gt: dict, tr: dict) -> str:
    hits, extra = match(gt, tr)
    n_gt = sum(1 for f in gt.values() for x in f if x[5] == 1)
    hh = np.array([x[3] - x[1] for f in gt.values() for x in f if x[5] == 1])
    fh = np.array([h for *_, h in hits])
    by_h = "  ".join(f"{a}-{b if b < 10000 else ''}px {((fh >= a) & (fh < b)).sum() / max(((hh >= a) & (hh < b)).sum(), 1):.3f} "
                     f"(n {((hh >= a) & (hh < b)).sum()})" for a, b in HEIGHTS)
    per_gt, per_tr = defaultdict(Counter), defaultdict(Counter)
    for _, g, t, _ in hits:
        per_gt[g][t] += 1
        per_tr[t][g] += 1
    seq = defaultdict(list)
    for fr, g, t, _ in sorted(hits):
        seq[g].append(t)
    changes = sum(sum(a != b for a, b in zip(v, v[1:])) for v in seq.values())
    pieces = [sum(1 for v in c.values() if v >= MIN_LEN) for c in per_gt.values()]
    top = [max(c.values()) / sum(c.values()) for c in per_gt.values()]
    mixed = [(t, c) for t, c in per_tr.items() if sum(1 for v in c.values() if v >= MIN_LEN) >= 2]
    wrong = sum(sum(c.values()) - max(c.values()) for _, c in mixed)
    return (f"   found   {len(hits) / n_gt:.3f} of {n_gt} player boxes | {by_h}\n"
            f"   pieces  {sum(pieces)} tracks for {len(per_gt)} players (per player: {' '.join(map(str, sorted(pieces)))}), "
            f"longest track holds {np.median(top):.2f} (median), {min(top):.2f} (worst); the track on a player changes {changes} times\n"
            f"   mixed   {len(mixed)} tracks hold two players, {wrong} frames on the minority player"
            + "".join(f"\n           track {t}: " + ", ".join(f"player {g} x{v}" for g, v in c.most_common()) for t, c in mixed)
            + f"\n   extra   {extra} boxes on nobody ({extra / max(sum(len(f) for f in tr.values()), 1):.3f} of the track boxes)")


def score(clip: Path, gt: dict, tr: dict, tmp: Path) -> str:
    with open(tmp, "w") as o:                                     # TrackEval refuses tracker rows of another class
        for fr, boxes in sorted(tr.items()):
            for x1, y1, x2, y2, tid, _ in boxes:
                o.write(f"{fr},{tid},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},1,-1,-1,-1\n")
    with contextlib.redirect_stdout(io.StringIO()):               # TrackEval prints its settings
        s = score_mot(str(clip / "gt" / "gt.txt"), str(tmp), max(gt), str(tmp.parent / "_trackeval"))
    tmp.unlink()
    return (f"{sum(len(v) for v in tr.values())} boxes, {len({x[4] for v in tr.values() for x in v})} ids\n   TrackEval  "
            + "  ".join(f"{k} {v:.3f}" if k != "IDSW" else f"{k} {v:.0f}" for k, v in s.items()) + "\n" + report(gt, tr))


def split_gaps(rows: np.ndarray) -> tuple[np.ndarray, int]:
    """A track that is away for more than GAP frames comes back under a new id (rows: MOT)."""
    rows, nxt, cuts = rows[np.lexsort((rows[:, 0], rows[:, 1]))].copy(), int(rows[:, 1].max()) + 1, 0
    new = rows[:, 1].copy()
    for i in range(1, len(rows)):
        if rows[i, 1] == rows[i - 1, 1]:
            if rows[i, 0] - rows[i - 1, 0] > GAP:
                nxt, cuts = nxt + 1, cuts + 1
                new[i] = nxt - 1
            else:
                new[i] = new[i - 1]
    rows[:, 1] = new
    return rows[np.lexsort((rows[:, 1], rows[:, 0]))], cuts


def main():
    clip = Path(sys.argv[1])
    gt = load_mot(clip / "gt" / "gt.txt")
    for f in map(Path, sys.argv[2:]):
        tmp = f.with_suffix(".as_person.txt")
        print(f"{clip.name} <- {f.name}: {score(clip, gt, load_mot(f), tmp)}")
        rows = np.loadtxt(f, delimiter=",", ndmin=2)
        rows[:, 7] = 1
        rows, cuts = split_gaps(rows)
        with contextlib.redirect_stdout(io.StringIO()):
            rows, changes = dedup_rows(rows)
        tr = {}
        for r in rows:
            tr.setdefault(int(r[0]), []).append((r[2], r[3], r[2] + r[4], r[3] + r[5], int(r[1]), 1))
        print(f" cleaned ({cuts} cuts at gaps over {GAP} frames; doubles: {sum(c.startswith('drop') for c in changes)} tracks dropped, "
              f"{sum(c.startswith('merge') for c in changes)} joined): {score(clip, gt, tr, tmp)}", flush=True)


if __name__ == "__main__":
    main()
