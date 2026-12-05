"""The pre-labels' SAM 3 tracklets against the in-view linker's people, over a game (docs/prelabel.md).

    python research/inview/suggest.py MODEL.json HEAD.npz LABEL_DIR RUNS_DIR MATCH OUT.json CLIP [CLIP ...]

The linker's people (bridge.py, xview.py, ident.py on the analysis runs RUNS_DIR/CLIP of consecutive clips, taken
as one stretch) and the SAM 3 tracklets of the clip files LABEL_DIR/<match>_<clip>.npz are put side by side, box
by box: the clip files hold the runs' detector boxes with the SAM 3 track each lies on. The two were made apart
(SAM 3 from the pictures; the linker from boxes, places on the court and ReID vectors), so where they disagree one
of them is wrong. People of under BIG boxes (scraps) count as nobody.
  check    a tracklet with two people in it (a second person on at least SECOND of its boxes, who has at least
           as many boxes elsewhere in that camera) is written to
           LABEL_DIR/<match>_<clip>_people.csv (also when there is none: the clip was checked), and
           research/prelabel/chains.py then leaves it a chain of its own, like the suspects of the other checks.
           It also prints the people that lie on two tracklets of one camera at the same time.
  suggest  a tracklet gets the person that at least SHARE of its boxes belong to (at least MIN_BOXES). OUT.json:
           {"tracklets": {"<clip>/<camera>/<track>": person}, "people": {person: seconds seen}}. The chains never
           say that somebody who left and came back is the same person; that is left to the person who names
           them (142 chains for a game of 21 minutes). The naming tool (service/label/names.py) reads OUT.json
           when it is CHAINS_suggest.json next to the chains file and offers the chains of one person together;
           the person still looks at the pictures.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("", "research/sam3_teacher", "research/bev_review", "research/inview", "research/prelabel"):
    sys.path.insert(0, str(ROOT / p))
import bridge  # noqa: E402
import ident  # noqa: E402
import xview  # noqa: E402

SHARE, MIN_BOXES, SECOND, ELSEWHERE, TOGETHER, BIG = 0.9, 5, 10, 0.5, 5, 20


def on_tracks(run_t: np.ndarray, run_box: np.ndarray, d: dict) -> np.ndarray:
    """SAM 3 track of every box of a run's camera (-1 none), from the clip file's camera d (its detector rows)."""
    def key(t, b):
        return round(float(t), 3), round(float(b[0]), 1), round(float(b[1]), 1)
    row = {key(d["t"][i], d["box"][i]): int(d["track"][i]) for i in np.flatnonzero(d["src"] == 0)}
    return np.array([row.get(key(t, b), -1) for t, b in zip(run_t, run_box)], int)


def tracklet_people(track: np.ndarray, person: np.ndarray) -> dict:
    """{track: Counter of the people of its boxes}; boxes in no person are left out."""
    out = defaultdict(Counter)
    for k, p in zip(track.tolist(), person.tolist()):
        if k >= 0 and p >= 0:
            out[k][p] += 1
    return out


def suggestion(n: Counter) -> int | None:
    (p, top), total = n.most_common(1)[0], sum(n.values())
    return int(p) if top >= MIN_BOXES and top >= SHARE * total else None


def second(n: Counter, total: Counter) -> list:
    """The other people of a tracklet that are too many to be a few wrong boxes, and that are somebody known from
    elsewhere: [(person, boxes)]. total: boxes of every person in this camera over the game. A person with most of
    its boxes on this one tracklet is a piece of the tracklet's own person that the linker left apart (the upper
    body behind another player, the goalkeeper bending down for the ball), not a second person."""
    return [(int(p), m) for p, m in n.most_common()[1:] if m >= SECOND and m <= ELSEWHERE * total[p]]


def big_people(person: dict) -> dict:
    """{camera: person of every box, -1 for nobody and for people of under BIG boxes in all}."""
    size = Counter()
    for ids in person.values():
        size.update(ids[ids >= 0].tolist())
    keep = np.array([p for p, n in size.items() if n >= BIG], int)
    return {cam: np.where(np.isin(ids, keep), ids, -1) for cam, ids in person.items()}


def main():
    from build import load
    from measure import load_window
    a = sys.argv[1:]
    model, labels, runs, match, out, clips = json.loads(Path(a[0]).read_text(encoding="utf-8")), Path(a[2]), Path(a[3]), a[4], Path(a[5]), a[6:]
    bridge.HEAD = dict(np.load(a[1]))
    loaded = [(start, c) for _, start, c in (load_window(runs / clip) for clip in clips)]
    cams = xview.joined(loaded)
    ids = {c: xview.chain_ids(cams, c, model) for c in cams}
    vec = xview.vectors(cams)
    person, made = ident.people(cams, xview.join(cams, ids, vec)[0], vec)
    person = big_people(person)
    tracklets, mixed, double, at = {}, [], [], {c: 0 for c in cams}
    boxes = agree = 0
    for clip, (_, one) in zip(clips, loaded):
        lab, rows = load(labels / f"{match}_{clip}.npz")[1], []
        for cam in sorted(one):
            n, total = len(one[cam].conf), Counter(person[cam][person[cam] >= 0].tolist())
            who = person[cam][at[cam]:at[cam] + n]
            track = on_tracks(one[cam].t, one[cam].xyxy, lab[cam])
            at[cam] += n
            span, given = {}, {}
            for k, c in sorted(tracklet_people(track, who).items()):
                t = one[cam].t[track == k]
                span[k] = (float(t.min()), float(t.max()), set(np.round(t * ident.RATE).astype(int).tolist()))
                boxes, agree = boxes + sum(c.values()), agree + c.most_common(1)[0][1]
                if suggestion(c) is not None:
                    tracklets[f"{clip}/{cam}/{k}"] = given[k] = suggestion(c)
                if second(c, total):
                    mixed.append((clip, cam, k, span[k][0], span[k][1], c.most_common(3)))
                    rows.append({"camera": cam, "from_s": round(span[k][0], 1), "to_s": round(span[k][1], 1),
                                 "people": "; ".join(f"{p} x{m}" for p, m in c.most_common(3)), "suspects": k})
            for k in given:                                              # one person on two tracks of one camera at once
                for j in given:
                    if k < j and given[k] == given[j] and len(span[k][2] & span[j][2]) >= TOGETHER:
                        both = sorted(span[k][2] & span[j][2])
                        double.append((clip, cam, k, j, given[k], both[0] / ident.RATE, both[-1] / ident.RATE, len(both)))
        with open(labels / f"{match}_{clip}_people.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, ["camera", "from_s", "to_s", "people", "suspects"])
            w.writeheader()
            w.writerows(rows)
    seen = {p: len(np.unique(np.concatenate([cams[c].k[person[c] == p] for c in cams]))) / ident.RATE for p in sorted(set(tracklets.values()))}
    out.write_text(json.dumps({"match": match, "clips": clips, "tracklets": tracklets,
                               "people": {str(p): round(n, 1) for p, n in seen.items()}}, indent=1), encoding="utf-8")
    print(f"{len(clips)} clips: {boxes} detector boxes lie on a SAM 3 track and in a person; {agree / max(boxes, 1):.4f} of them in their track's main person")
    print(f"{len(tracklets)} tracklets have a person, {len(set(tracklets.values()))} people; {len(made)} merges by the looks (ident.py)")
    print(f"tracklets with two people in them: {len(mixed)}")
    for clip, cam, k, t0, t1, c in mixed:
        print(f"   {clip} {cam} track {k} ({t0:.1f}-{t1:.1f} s): " + ", ".join(f"person {p} x{m}" for p, m in c))
    print(f"people with two tracklets of one camera at the same time: {len(double)}")
    for clip, cam, k, j, p, t0, t1, n in double:
        print(f"   {clip} {cam} tracks {k} and {j}: person {p}, {n} frames together ({t0:.1f}-{t1:.1f} s)")


if __name__ == "__main__":
    main()
