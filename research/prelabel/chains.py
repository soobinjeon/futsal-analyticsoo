"""Join the tracklets of a game's pre-labels into chains: what a person names instead of every tracklet.

    python research/prelabel/chains.py LABEL_DIR MATCH OUT.json [--gt GT_CLIP_DIR CAM VIDEO_OFFSET_S]

LABEL_DIR holds build.py's files of consecutive clips of MATCH (<match>_<start>-<length>.npz). A tracklet is a SAM 3
track of one clip and camera with at least MIN_LEN boxes on the court. Two kinds of links, both conservative:
  next clip   the same camera, the last frame of a clip and the first of the next (under 0.1 s apart): boxes with
              IoU >= NEXT_IOU, and NEXT_MARGIN above the IoU either has with any other box
  cameras     tracklets of the two cameras paired by build.py (same place on the court, same looks) in at least
              PAIR_LEN frames and in at least PAIR_SHARE of the frames either is paired at all while both exist
A tracklet that build.py's track check put on the list (it may hold two people) is not linked to anything: it stays
a chain of its own, and the person looks at it alone. The same goes for the suspects of the link check
(research/inview/bridge.py check: <match>_<clip>_links.csv next to the clip file, if it was run) and of the people
check (research/inview/suggest.py: <match>_<clip>_people.csv). Links are added strongest first. A link that would put two
tracklets of one camera that exist at the same time (>= MIN_LEN frames) into one chain is refused and listed: one
of the tracklets changes person, or a link is wrong.
Nothing is joined across a stretch where neither camera has the player, so a chain is never a guess about who came
back; saying that two chains are the same player is the person's job (the naming tool).

Writes OUT.json: chains (tracklets with clip, camera, track, first and last time, boxes) and the refused links.
--gt scores the chains of one camera against a tracking ground truth (MOT, frames.csv with pts in the original
video; VIDEO_OFFSET_S = original minus the synced video's time): chains per player and chains holding two players.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import CAMS, LOOK, MIN_LEN, load, steps  # noqa: E402

from training.person.eval import iou_matrix, load_mot  # noqa: E402

NEXT_IOU, NEXT_MARGIN, PAIR_LEN, PAIR_SHARE = 0.5, 0.4, 10, 0.8
TRACK_BIT = next(bit for bit, text in LOOK.items() if text.startswith("in a track"))


def clips_of(folder: Path, match: str) -> list[tuple[dict, dict]]:
    files = [p for p in folder.glob(f"{match}_*-*.npz")]
    out = sorted((load(p) for p in files), key=lambda mc: mc[0]["window_cam1_s"][0])
    for m, _ in out:
        m["suspects"] = suspects_of(folder / f"{match}_{m['window']}_links.csv") | suspects_of(folder / f"{match}_{m['window']}_people.csv")
    for (a, _), (b, _) in zip(out, out[1:]):
        assert abs(a["window_cam1_s"][1] - b["window_cam1_s"][0]) < 0.5, f"clips {a['window']} and {b['window']} are not consecutive"
    return out


def suspects_of(file: Path) -> set:
    """{(camera, track)} that the link check says hold two people; empty if the check was not run."""
    if not file.exists():
        return set()
    with open(file, encoding="utf-8") as f:
        return {(r["camera"], int(k)) for r in csv.DictReader(f) for k in r["suspects"].split()}


class Chains:
    def __init__(self, clips):
        self.clips = clips
        self.when = {}                                             # (clip, camera, track) -> its time steps
        self.flagged = set()                                       # tracklets on the list of the track or the link check
        for i, (meta, cams) in enumerate(clips):
            for c in CAMS:
                d = cams[c]
                k = steps(d["t"])
                for t in np.unique(d["track"][(d["track"] >= 0) & d["court"]]):
                    rows = d["track"] == t
                    if (rows & d["court"]).sum() >= MIN_LEN:
                        self.when[i, c, int(t)] = set(k[rows].tolist())
                        if ("look" in d and (d["look"][rows] & TRACK_BIT).any()) or (c, int(t)) in meta.get("suspects", ()):
                            self.flagged.add((i, c, int(t)))
        self.parent = {t: t for t in self.when}
        self.members = {t: [t] for t in self.when}
        self.refused = []

    def find(self, t):
        while self.parent[t] != t:
            self.parent[t] = self.parent[self.parent[t]]
            t = self.parent[t]
        return t

    def join(self, a, b, why: str, weight: float):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        for x in self.members[ra]:
            for y in self.members[rb]:
                if x[1] == y[1] and len(self.when[x] & self.when[y]) >= MIN_LEN:
                    self.refused.append({"a": a, "b": b, "why": why, "weight": weight, "clash": [x, y]})
                    return
        self.parent[rb] = ra
        self.members[ra] += self.members.pop(rb)

    def links(self):
        """(weight, a, b, kind) of every candidate link."""
        out = []
        for i, (_, cams) in enumerate(self.clips):
            # the two cameras
            d1, d2 = cams["cam1"], cams["cam2"]
            p = np.flatnonzero((d1["pair"] >= 0) & (d1["track"] >= 0))
            p = p[d2["track"][d1["pair"][p]] >= 0]
            n = Counter(zip(d1["track"][p].tolist(), d2["track"][d1["pair"][p]].tolist()))
            k1, k2 = steps(d1["t"]), steps(d2["t"])
            for (a, b), m in n.items():
                ta, tb = (i, "cam1", a), (i, "cam2", b)
                if m < PAIR_LEN or ta not in self.when or tb not in self.when:
                    continue
                # frames where either is paired with anybody, while the other tracklet exists
                span1, span2 = set(k1[d1["track"] == a].tolist()), set(k2[d2["track"] == b].tolist())
                any1 = sum(1 for r in p[d1["track"][p] == a] if k2[d1["pair"][r]] in span2)
                any2 = sum(1 for r in p[d2["track"][d1["pair"][p]] == b] if k1[r] in span1)
                if m >= PAIR_SHARE * max(any1, any2):
                    out.append((float(m), ta, tb, "cameras"))
            # the next clip
            if i + 1 < len(self.clips):
                nxt = self.clips[i + 1][1]
                for c in CAMS:
                    d, e = cams[c], nxt[c]
                    if not len(d["frame"]) or not len(e["frame"]):
                        continue
                    a = np.flatnonzero((d["frame"] == d["frame"].max()) & (d["track"] >= 0))
                    b = np.flatnonzero((e["frame"] == e["frame"].min()) & (e["track"] >= 0))
                    if not len(a) or not len(b) or abs(float(e["t"][b].min()) - float(d["t"][a].max())) > 0.25:
                        continue
                    m = iou_matrix(d["box"][a].astype(float), e["box"][b].astype(float))
                    for x in range(len(a)):
                        y = int(m[x].argmax())
                        others = np.delete(m[x], y).max(initial=0.0), np.delete(m[:, y], x).max(initial=0.0)
                        ta, tb = (i, c, int(d["track"][a[x]])), (i + 1, c, int(e["track"][b[y]]))
                        if m[x, y] >= NEXT_IOU and m[x, y] - max(others) >= NEXT_MARGIN and ta in self.when and tb in self.when:
                            out.append((1e6 + float(m[x, y]), ta, tb, "next clip"))
        return sorted((l for l in out if l[1] not in self.flagged and l[2] not in self.flagged), key=lambda l: -l[0])

    def build(self):
        made = Counter()
        for w, a, b, kind in self.links():
            before = len(self.refused)
            same = self.find(a) == self.find(b)
            self.join(a, b, kind, w)
            if not same and len(self.refused) == before:
                made[kind] += 1
        return made

    def chains(self) -> list[list]:
        return sorted(self.members.values(), key=lambda m: -sum(len(self.when[t]) for t in m))


def score(ch: Chains, gt_dir: Path, cam: str, offset: float) -> str:
    """Chains of one camera on a ground-truth clip: each GT player's box takes the chain of the row it overlaps most
    (IoU >= 0.5) in the nearest frame (<= 0.06 s)."""
    gt = load_mot(gt_dir / "gt" / "gt.txt")
    with open(gt_dir / "frames.csv") as f:
        rows = list(csv.DictReader(f))
    pts = {int(r.get("frame", i + 1)): float(r["pts"] if "pts" in r else r["t"]) - offset for i, r in enumerate(rows)}
    chain_of = {t: n for n, m in enumerate(ch.chains()) for t in m}
    hits, n_gt = defaultdict(Counter), 0
    for i, (_, cams) in enumerate(ch.clips):
        d = cams[cam]
        times = np.unique(d["t"])
        for fr, boxes in gt.items():
            t = pts[fr]
            if not len(times) or t < times[0] - 0.06 or t > times[-1] + 0.06:
                continue
            near = times[np.abs(times - t).argmin()]
            players = [b for b in boxes if b[5] == 1]
            n_gt += len(players)
            r = np.flatnonzero((d["t"] == near) & (d["track"] >= 0))
            if abs(near - t) > 0.06 or not len(r) or not players:
                continue
            m = iou_matrix(np.array([b[:4] for b in players], float), d["box"][r].astype(float))
            for x, b in enumerate(players):
                y = int(m[x].argmax())
                key = (i, cam, int(d["track"][r[y]]))
                if m[x, y] >= 0.5 and key in chain_of:
                    hits[chain_of[key]][int(b[4])] += 1
    per_player = Counter()
    mixed = []
    for c, v in hits.items():
        big = [(g, n) for g, n in v.most_common() if n >= MIN_LEN]
        for g, _ in big:
            per_player[g] += 1
        if len(big) > 1:
            mixed.append((c, big))
    found = sum(sum(v.values()) for v in hits.values())
    return (f"   ground truth {gt_dir.name} ({cam}): {found} of {n_gt} player boxes on a chain ({found / max(n_gt, 1):.3f}); "
            f"chains per player {sorted(per_player.values())} (sum {sum(per_player.values())} for {len(per_player)} players); "
            f"chains holding two players {len(mixed)}"
            + "".join(f"\n      chain {c}: " + ", ".join(f"player {g} x{n}" for g, n in big) for c, big in mixed))


def main():
    folder, match, dst = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    clips = clips_of(folder, match)
    ch = Chains(clips)
    made = ch.build()
    chains = ch.chains()
    span = (clips[0][0]["window_cam1_s"][0], clips[-1][0]["window_cam1_s"][1])
    out = {"match": match, "window_cam1_s": span, "clips": [m["window"] for m, _ in clips], "chains": [], "refused": ch.refused}
    for n, m in enumerate(chains):
        ts = sorted(m)
        out["chains"].append({"id": n, "tracklets": [{"clip": clips[i][0]["window"], "camera": c, "track": t,
                                                     "first_step": min(ch.when[i, c, t]), "last_step": max(ch.when[i, c, t]),
                                                     "boxes": len(ch.when[i, c, t]), "flagged": (i, c, t) in ch.flagged}
                                                    for i, c, t in ts]})
    dst.write_text(json.dumps(out, default=lambda o: list(o) if isinstance(o, tuple) else int(o)))
    length = np.array([len(set().union(*(ch.when[t] for t in m))) / 10 for m in chains])
    total = span[1] - span[0]
    print(f"{match} {span[0]:g}-{span[1]:g} s ({len(clips)} clips): {len(ch.when)} tracklets -> {len(chains)} chains "
          f"(links: next clip {made['next clip']}, cameras {made['cameras']}; refused {len(ch.refused)}; "
          f"{len(ch.flagged)} tracklets of the track, link or people check kept alone)\n"
          f"   chain length, s: " + "  ".join(f"{int(x)}" for x in length[:25]) + (" ..." if len(length) > 25 else "") + "\n"
          f"   chains longer than half the stretch {int((length > total / 2).sum())}, 10 s or longer {int((length >= 10).sum())}, "
          f"shorter {int((length < 10).sum())} (holding {length[length < 10].sum() / max(length.sum(), 1e-9):.3f} of the chain time)")
    a = sys.argv[4:]
    while "--gt" in a:
        i = a.index("--gt")
        print(score(ch, Path(a[i + 1]), a[i + 2], float(a[i + 3])))
        a = a[i + 4:]


if __name__ == "__main__":
    main()
