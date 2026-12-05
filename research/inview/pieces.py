"""How long and how pure are the tracklets of one camera, before any linker for phase 2 exists? (docs/inview-linker.md)

    python research/inview/pieces.py GT_CLIP_DIR CAM VIDEO_OFFSET_S --labels LABEL_DIR MATCH CLIP [CLIP ...]
    python research/inview/pieces.py GT_CLIP_DIR CAM VIDEO_OFFSET_S --runs RUN_DIR [RUN_DIR ...]

Scores tracklets on a tracking ground truth (MOT; frames.csv with pts in the original video; VIDEO_OFFSET_S =
original minus the synced video's time) with research/sam3_teacher/score.py's report: pieces (tracklets per
player), mixed (tracklets holding two players).
  --labels  from pre-label clip files (docs/prelabel.md) of consecutive clips: the SAM 3 tracklets, and two simple
            linkers on the detector boxes (conf >= 0.5) and joints, links between consecutive frames only:
              boxes   IoU >= 0.3 and MARGIN above every competing IoU of either box
              joints  the same, and where the boxes cannot tell, OKS of head and torso >= 0.5 with its own margin
  --runs    from runs of futsal.pipeline.analyze: the in-view tracklets of the current tracker
            (futsal.track.tracklets.conservative_tracklets), and where its pieces end: how many frames lie between
            two consecutive pieces of a player, whether the detector had the player there, and whether somebody
            else was near (IoU of the ground-truth boxes).
Tracklets are not joined across the clips or runs, so every border costs each player one piece, for all alike.
"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("", "research/prelabel", "research/sam3_teacher", "research/bev_review"):
    sys.path.insert(0, str(ROOT / p))
from score import MIN_LEN, match, report  # noqa: E402

from training.person.eval import iou_matrix, load_mot  # noqa: E402

MIN_IOU, MARGIN, OKS_K, OKS_MIN, OKS_MARGIN = 0.3, 0.15, 0.15, 0.5, 0.25
HEAD_TORSO = [0, 1, 2, 3, 4, 5, 6, 11, 12]


def oks(a: np.ndarray, b: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """[len(a), len(b)]: mean over the head and torso joints both have (score >= 0.3, at least 3) of
    exp(-d^2 / (2 (OKS_K scale)^2))."""
    a, b = a[:, HEAD_TORSO], b[:, HEAD_TORSO]
    d2 = ((a[:, None, :, :2] - b[None, :, :, :2]) ** 2).sum(-1)
    ok = (a[:, None, :, 2] >= 0.3) & (b[None, :, :, 2] >= 0.3)
    e = np.exp(-d2 / (2 * (OKS_K * scale[:, :, None]) ** 2)) * ok
    return np.where(ok.sum(-1) >= 3, e.sum(-1) / np.maximum(ok.sum(-1), 1), 0.0)


def frame_links(t: np.ndarray, box: np.ndarray, kp: np.ndarray | None) -> np.ndarray:
    """Tracklet id per box from links between consecutive frames (see the top). kp None: boxes only."""
    ids = np.full(len(t), -1)
    _, frame = np.unique(np.round(t, 3), return_inverse=True)
    size = np.sqrt(np.maximum((box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1]), 1.0))
    nxt, prev = 0, np.zeros(0, int)
    for f in range(frame.max() + 1):
        r = np.flatnonzero(frame == f)
        if len(prev) and len(r) and t[r[0]] - t[prev[0]] < 0.15:
            m = iou_matrix(box[prev].astype(float), box[r].astype(float))
            o = oks(kp[prev], kp[r], (size[prev][:, None] + size[r][None]) / 2) if kp is not None else None
            for i in range(len(prev)):
                for s, lo, mg in ((m, MIN_IOU, MARGIN), (o, OKS_MIN, OKS_MARGIN)):
                    if s is None:
                        continue
                    j = int(s[i].argmax())
                    other = max(np.delete(s[i], j).max(initial=0.0), np.delete(s[:, j], i).max(initial=0.0))
                    if s[i, j] >= lo and s[i, j] - other >= mg and m[i, j] >= MIN_IOU and ids[r[j]] < 0:
                        ids[r[j]] = ids[prev[i]]
                        break
        for j in r[ids[r] < 0]:
            ids[j] = nxt
            nxt += 1
        prev = r
    return ids


class Truth:
    def __init__(self, clip: Path, offset: float):
        self.gt = load_mot(clip / "gt" / "gt.txt")
        with open(clip / "frames.csv") as f:
            self.pts = {int(x.get("frame", i + 1)): float(x["pts"]) - offset for i, x in enumerate(csv.DictReader(f))}
        self.box = {(fr, x[4]): x[:4] for fr, v in self.gt.items() for x in v}

    def tracks(self, parts: list) -> tuple[dict, dict]:
        """({gt frame: [(x1, y1, x2, y2, id, 1)]}, {gt frame: part}) from parts of (t, box, ids), ids >= 0 kept."""
        tr, part = {}, {}
        for n, (t, box, ids) in enumerate(parts):
            times = np.unique(t)
            for fr, at in self.pts.items():
                near = times[np.abs(times - at).argmin()]
                if abs(near - at) > 0.06 or fr in part:
                    continue
                part[fr] = n
                tr[fr] = [(*map(float, box[i]), int(ids[i]) + n * 10_000_000, 1) for i in np.flatnonzero((t == near) & (ids >= 0))]
        return tr, part

    def crowd(self, fr: int, gid: int) -> float:
        o = [x[:4] for x in self.gt.get(fr, []) if x[4] != gid]
        return float(iou_matrix(np.array([self.box[fr, gid]], float), np.array(o, float)).max()) if o and (fr, gid) in self.box else 0.0

    def borders(self, tr: dict, part: dict, det: dict) -> str:
        """What lies between two consecutive pieces of a player. det: {gt frame: detector boxes (conf >= 0.5)}."""
        hits, _ = match(self.gt, tr)
        on = defaultdict(lambda: defaultdict(list))
        for fr, gid, tid, _ in hits:
            on[gid][tid].append(fr)

        def seen(fr, gid):
            b = det.get(fr, np.zeros((0, 4)))
            return len(b) > 0 and (fr, gid) in self.box and float(iou_matrix(np.array([self.box[fr, gid]], float), b).max()) >= 0.5
        tab, n = Counter(), 0
        for gid, v in on.items():
            pieces = sorted((min(f), max(f)) for f in v.values() if len(f) >= MIN_LEN)
            for (_, b1), (a2, _) in zip(pieces, pieces[1:]):
                n += 1
                mid = range(b1 + 1, a2)
                if part.get(b1) != part.get(a2):
                    tab["border of two clips"] += 1
                elif a2 <= b1:
                    tab["two tracklets take turns"] += 1
                else:
                    gap, got = len(mid), sum(seen(f, gid) for f in mid)
                    near = max(self.crowd(f, gid) for f in range(b1, a2 + 1))
                    tab[("no frame" if gap == 0 else "1-10 frames" if gap <= 10 else "11-30 frames" if gap <= 30 else "over 30 frames") + " between"
                        + ("" if gap == 0 else ", detector has the player in most" if got >= gap / 2 else ", detector lost the player")
                        + " | " + ("alone" if near < 0.05 else "somebody near (IoU under 0.3)" if near < 0.3 else "somebody overlapping")] += 1
        return f"   {n} borders between consecutive pieces of a player:\n" + "\n".join(f"   {v:5d}  {k}" for k, v in sorted(tab.items(), key=lambda kv: -kv[1]))


def main():
    truth, cam = Truth(Path(sys.argv[1]), float(sys.argv[3])), sys.argv[2]
    mode, a = sys.argv[4], sys.argv[5:]
    if mode == "--labels":
        from build import load
        sam, boxes, joints = [], [], []
        for clip in a[2:]:
            d = load(Path(a[0]) / f"{a[1]}_{clip}.npz")[1][cam]
            use = d["src"] == 0
            t, box, kp = d["t"][use], d["box"][use], d["kp"][use]
            sam.append((t, box, d["track"][use]))
            boxes.append((t, box, frame_links(t, box, None)))
            joints.append((t, box, frame_links(t, box, kp)))
        for name, parts in (("SAM 3 tracklets", sam), ("links by boxes", boxes), ("links by boxes and joints", joints)):
            tr, _ = truth.tracks(parts)
            print(f"{name}: {sum(len(set(ids[ids >= 0].tolist())) for _, _, ids in parts)} tracklets\n{report(truth.gt, tr)}", flush=True)
    elif mode == "--runs":
        from measure import load_window

        from futsal.track.tracklets import conservative_tracklets
        parts, dets = [], []
        for run in map(Path, a):
            cams = load_window(run)[2]
            c = cams[cam]
            ids = np.full(len(c.conf), -1)
            for n, track in enumerate(conservative_tracklets(cams, cam, 10.0)):
                for p in track.values():
                    for _, i in p.boxes:
                        ids[i] = n
            parts.append((c.t, c.xyxy, ids))
            dets.append((c.t, c.xyxy, np.where(c.conf >= 0.5, 0, -1)))
        tr, part = truth.tracks(parts)
        det = {fr: np.array([b[:4] for b in v], float).reshape(-1, 4) for fr, v in truth.tracks(dets)[0].items()}
        print(f"the current tracker's in-view tracklets: {sum(len(set(ids[ids >= 0].tolist())) for _, _, ids in parts)} tracklets\n"
              f"{report(truth.gt, tr)}\n{truth.borders(tr, part, det)}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
