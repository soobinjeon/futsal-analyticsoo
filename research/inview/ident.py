"""Who is who over a game: put together the groups of one person that are never seen at the same time
(docs/inview-linker.md).

    python research/inview/ident.py MODEL.json GT_CLIP_DIR CAM VIDEO_OFFSET_S RUN_DIR [RUN_DIR ...] --head HEAD.npz
                                    [--trackeval] [--save IDS.npz]

The linker (bridge.py) and the join through the other camera (xview.py) end a group where a person leaves both
views or is hidden for longer than the linker reaches, and where a link was refused because two candidates were
alike. The person then comes back as a new group. Two groups (each with at least MIN_N clean boxes) become one
person when
  - they are never seen as two: under CLASH frames in which both have a box in one camera, and under CLASH frames
    in which they stand more than APART metres from each other on the court;
  - the recording's appearance head (look.py) says one person: their mean looks are within LOOK_SAME (cosine
    distance of the mean head vectors of all their clean boxes);
  - the pipeline's own ReID vectors do not say two: their means are within REID_SAME. The head is taught to tell
    apart the people who are seen together, and it can put two people it never saw together on one spot (a
    spectator in a khaki shirt and one in a red jersey were 0.09 apart for the head and 0.45 for the ReID model);
    the ReID model cannot tell two team mates apart (0.07) but it does tell those;
  - and nobody who is surely another person is nearly as alike: every group that is seen as two with the one is at
    least MARGIN farther (head) from the other than the two are from each other. A short group that looks like a
    player it stands next to is somebody the head cannot tell from that player, so its look is not believed.
The most alike pair first; a merged group has the look of all its boxes and is another person than everybody
either part was seen with. Frames together are counted per pair of groups, not summed over the parts of a person:
where one tracklet hands over to the next the two overlap for a few frames, once per piece.
The runs are consecutive clips and are taken as one stretch.
Prints the merges, the pairs it refused, how many groups hold the people on the court before and after, and pieces
and mixed of CAM against the ground truth (research/sam3_teacher/score.py).
--trackeval  also HOTA, IDF1 and the rest (needs the TrackEval package)
--save       the ids of every box of both cameras (t, box, k, group before, person after) for looking at pictures
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("", "research/sam3_teacher", "research/bev_review", "research/inview"):
    sys.path.insert(0, str(ROOT / p))
import bridge  # noqa: E402
import xview  # noqa: E402

LOOK_SAME, REID_SAME, MARGIN, MIN_N = 0.1, 0.3, 0.2, 20   # most distance of one person's two groups: head, ReID; least lead over a rival; clean boxes
CLASH, APART, RATE = 5, 3.0, 10.0


def people(cams: dict, group: dict, vec: dict, log=None) -> tuple[dict, list]:
    """({camera: person of every box}, [(group kept, group merged into it, look distance, nearest rival's distance)]).
    cams: {camera: boxes with k, xy, in_court, reid}; group: {camera: group of every box, -1 none} (xview.join);
    vec: xview.vectors(). A person keeps the number of its first group; groups that are not merged keep theirs."""
    names = sorted(cams)
    top = int(max(g.max(initial=-1) for g in group.values())) + 1
    S, N = np.zeros((top, next(iter(vec.values())).shape[1])), np.zeros(top, int)
    Q = np.zeros((top, cams[names[0]].reid.shape[1]))               # the same sum over the pipeline's ReID vectors
    for cam in names:
        use = np.flatnonzero((group[cam] >= 0) & (np.abs(vec[cam]).sum(1) > 0))
        raw = cams[cam].reid[use].astype(float)
        np.add.at(S, group[cam][use], vec[cam][use])
        np.add.at(Q, group[cam][use], raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-9))
        np.add.at(N, group[cam][use], 1)
    keep = np.flatnonzero(N >= MIN_N)
    out = {cam: group[cam].copy() for cam in names}
    if len(keep) < 2:
        return out, []
    at = np.full(top, -1)
    at[keep] = np.arange(len(keep))
    S, Q, n, K = S[keep], Q[keep], len(keep), max(int(c.k.max(initial=-1)) for c in cams.values()) + 1
    on, xy, cnt = np.zeros((len(names), n, K), bool), np.zeros((n, K, 2)), np.zeros((n, K))
    for c_, cam in enumerate(names):
        c = cams[cam]
        r = np.flatnonzero((group[cam] >= 0) & (c.k >= 0))
        r = r[at[group[cam][r]] >= 0]
        g = at[group[cam][r]]
        on[c_, g, c.k[r]] = True
        r, g = r[c.in_court[r]], g[c.in_court[r]]
        np.add.at(xy, (g, c.k[r]), c.xy[r])
        np.add.at(cnt, (g, c.k[r]), 1)
    pos = np.where(cnt[..., None] > 0, xy / np.maximum(cnt, 1)[..., None], np.nan)   # place on the court per frame
    apart = np.zeros((n, n), bool)                                   # surely two people: seen in one camera together, or far apart at one time
    for x in range(n):
        same = sum((on[c_] & on[c_, x]).sum(1) for c_ in range(len(names)))
        with np.errstate(invalid="ignore"):
            apart[x] = (same >= CLASH) | ((np.linalg.norm(pos - pos[x], axis=2) > APART).sum(1) >= CLASH)
    np.fill_diagonal(apart, False)

    def far(V: np.ndarray) -> np.ndarray:
        M = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
        return 1 - M @ M.T

    alive, made, told = np.ones(n, bool), [], set()
    while True:
        D, raw = far(S), far(Q)
        ok = alive[:, None] & alive[None] & ~apart & (D <= LOOK_SAME) & np.triu(np.ones((n, n), bool), 1)
        best = None
        for x, y in sorted(zip(*np.nonzero(ok)), key=lambda xy_: D[xy_]):
            rival = min(D[x, apart[y] & alive].min(initial=np.inf), D[y, apart[x] & alive].min(initial=np.inf))
            why = "the ReID vectors differ" if raw[x, y] > REID_SAME else "a rival is as alike" if rival < D[x, y] + MARGIN else ""
            if not why:
                best = (int(x), int(y), float(D[x, y]), float(rival))
                break
            if log and (keep[x], keep[y], why) not in told:
                told.add((keep[x], keep[y], why))
                log(f"   not merged ({why}): groups {keep[x]} and {keep[y]}, look distance {D[x, y]:.2f}, ReID distance {raw[x, y]:.2f}, "
                    f"nearest rival {rival:.2f}")
        if best is None:
            break
        x, y, d, rival = best
        made.append((int(keep[x]), int(keep[y]), d, rival))
        S[x] += S[y]
        Q[x] += Q[y]
        alive[y] = False
        apart[x] = apart[:, x] = apart[x] | apart[y]                 # whoever either part was seen with
        for cam in names:
            out[cam][out[cam] == keep[y]] = keep[x]
    return out, made


def held(cams: dict, group: dict) -> str:
    """How many groups hold the people on the court: the share of the stretch the longest are seen in."""
    span, frames = max(int(c.k.max()) for c in cams.values()) + 1, {}
    for cam, c in cams.items():
        on = (group[cam] >= 0) & c.in_court & (c.conf >= 0.5)
        for g, k in zip(group[cam][on].tolist(), c.k[on].tolist()):
            frames.setdefault(g, set()).add(k)
    n = np.array(sorted((len(v) for v in frames.values()), reverse=True))
    return (f"seen in >= 80 % of the {span / RATE:.0f} s: {int((n >= 0.8 * span).sum())}, >= 50 %: {int((n >= 0.5 * span).sum())}; "
            f"the 10 longest hold {n[:10].sum() / n.sum():.3f} of the person-frames on the court ("
            + " ".join(f"{x / span:.2f}" for x in n[:12]) + ")")


def main():
    from measure import load_window
    from pieces import Truth
    from score import report, score
    a = sys.argv[1:]
    save = None
    for flag in ("--head", "--save"):
        if flag in a:
            i = a.index(flag)
            if flag == "--head":
                bridge.HEAD = dict(np.load(a[i + 1]))
            else:
                save = a[i + 1]
            a = a[:i] + a[i + 2:]
    if bridge.HEAD is None:
        sys.exit("ident.py needs the recording's appearance head: --head HEAD.npz (look.py)")
    full = "--trackeval" in a
    a = [x for x in a if x != "--trackeval"]
    model, clip, cam = json.loads(Path(a[0]).read_text(encoding="utf-8")), Path(a[1]), a[2]
    truth = Truth(clip, float(a[3]))
    cams = xview.joined([(start, c) for _, start, c in (load_window(Path(run)) for run in a[4:])])
    ids = {c: xview.chain_ids(cams, c, model) for c in cams}
    vec = xview.vectors(cams)
    group = xview.join(cams, ids, vec)[0]
    person, made = people(cams, group, vec, log=print)

    def life(ids_: dict, g: int) -> str:
        k = np.concatenate([cams[c].k[ids_[c] == g] for c in cams])
        return f"{k.min() / RATE:.0f}-{k.max() / RATE:.0f} s, {len(k)} boxes"
    print(f"{len(made)} merges")
    for x, y, d, rival in made:
        print(f"   group {y} ({life(group, y)}) into {x}: look distance {d:.2f}, nearest rival {rival:.2f}")
    print("groups: " + held(cams, group))
    print("people: " + held(cams, person))
    for g, low, bins in xview.impure(cams, person, vec):
        print(f"   person {g} changes its look (least cosine of two stretches of 10 s {low:.2f})")
    for name, x in (("with the other camera", group[cam]), ("people", person[cam])):
        tracks = truth.tracks([(cams[cam].t, cams[cam].xyxy, x)])[0]
        print(name)
        if full:
            print("\n".join(score(clip, truth.gt, tracks, Path(a[0]).with_suffix(".mot.tmp")).split("\n")[1:-1]))
        else:
            print("\n".join(report(truth.gt, tracks).split("\n")[1:-1]))
    if save:
        np.savez(save, **{f"{c}_{k}": v for c, b in cams.items() for k, v in (
            ("t", b.t), ("box", b.xyxy), ("k", b.k), ("court", b.in_court), ("conf", b.conf), ("group", group[c]), ("person", person[c]))})


if __name__ == "__main__":
    main()
