"""The ball of a whole recording from two cameras: agree.py's pairs and chain on videos whose frames are not the
same moments (docs/ball-3d.md section 6).

    python research/ball3d/game.py VIDEO1 VIDEO2 CAM1.csv[,CAM1b.csv] CAM2.csv[,CAM2b.csv] PTS1.npy PTS2.npy OUT.npz
                                   [--from 0] [--to END] [--shift 0.0] [--meet 0.5] [--low 0.03]
                                   [--gt GT_DIR CLIP_START|FRAMES.json]

VIDEO1 / VIDEO2 are the match's videos (for the calibration). The CSVs are the ball model's candidates on the frames
of each video (futsal.ball.detect with a low conf; several files of one camera, e.g. two picture sizes, are merged),
PTS*.npy the time of every frame of the video (futsal.ball.run.frame_times).

What is different from the two-minute clips of agree.py:
  time     the two cameras do not take their pictures at the same moments (and one may run at 60 and the other at 30
           frames a second). The frames of cam2 are the clock. A candidate of cam1 is moved to the moment of the cam2
           frame (plus --shift, cam1's clock less cam2's): the frame before and the frame after that moment are
           taken, a box of the one and a box of the other that can be the same thing (within NEAR pixels, of like
           size) give the box in between, and a box with no partner is taken as it is from the nearer of the two.
  camera   the calibration is the one of the frame's time (the camera may have been moved during the recording).
  still    a candidate in a spot of the picture where candidates stay (STAY: a spare ball by the fence, a lamp, a mark
           on the floor) is not the ball of the game, and its ray crosses the other camera's rays somewhere over the
           court: with a still thing of the other camera always at the same place in the air, with the real ball
           wherever it passes that ray. A pair with such a box in either camera is left out.
           The spots are told from every candidate of STAY's conf or more, whatever --low is.
  hanging  nothing stays at one place in the air: a ball thrown straight up is within half a metre of its top for 0.6 s.
           Pairs at a place above HANG[0] m where pairs are found for a second (HANG) are two still things that the
           rule above did not know yet (a lamp that has just come on), and are left out for that time.
Then as agree.py: pairs whose rays meet, of a ball's size; places off the court where pairs stay are spare balls;
one chain through the recording (agree.follow).

OUT.npz, one row per cam2 frame on the chain: t (cam2's clock), frame (cam2 frame number), xyz, box1 / box2 (x1 y1
x2 y2 conf; box1 is cam1's box moved to that moment), miss (m between the rays), linked (follows the row before).
--low is the confidence from which a box is a candidate (0.03 suits the old model; the multi-frame model of
training/ball/seq gives many weak peaks and wants 0.2).
--gt scores it against the ball ground truth as agree.py does. GT_DIR's N-th picture is the frame at CLIP_START +
N / 30 s if the videos are the clip itself; for the whole videos give clip_frames.py's file (see there).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "ball3d"))
import agree  # noqa: E402

from training.ball import eval as score  # noqa: E402

CAMS = agree.CAMS
NEAR = 90.0                      # px a ball can move between two frames of one camera (30 m/s at 15 m is about 70)
LIKE = (0.6, 1.7)                # size of the box after against the box before, to be the same thing
STEP_S = 0.1                     # two frames of a camera further apart than this are not joined
STAY = (12, 60.0, 0.5, 0.1)      # cells of (px) with a candidate of conf >= [3] in at least [2] of the frames of [1] s
                                 # ([3] and not --low: results_and_still)
HANG = (0.5, 1.0, 2.0)           # pairs above (m) in one cell of agree.STILL[0] m in at least (s) of the frames of (s)


def results(files: list, pts: np.ndarray, low: float = agree.LOW) -> tuple[np.ndarray, list]:
    """(time of every result (n,), [result] -> (k, 5) boxes) of the candidate CSVs of one video. futsal.ball.detect
    writes its results in order, a row without a box for a frame with none: the i-th different t is result i, and
    it is the video's frame i * stride (futsal.ball.run.retime; training.ball.seq.detect writes the same)."""
    per_file = []
    for f in files:
        rows, last = [], None
        with open(f, encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                if r["t"] != last:
                    rows.append([])
                    last = r["t"]
                if r["x1"] and float(r["conf"]) >= low:
                    rows[-1].append([float(r[c]) for c in ("x1", "y1", "x2", "y2", "conf")])
        per_file.append(rows)
    n = min(len(r) for r in per_file)
    stride = max(int(round(len(pts) / n)), 1)
    times = pts[np.clip(np.arange(n) * stride, 0, len(pts) - 1)]
    out = []
    for i in range(n):
        keep = []
        for b in sorted((b for rows in per_file for b in rows[i]), key=lambda b: -b[4]):
            if all(score.iou(b, o) < 0.3 for o in keep):
                keep.append(b)
        out.append(np.array(keep, float).reshape(-1, 5))
    return times, out


def results_and_still(files: list, pts: np.ndarray, low: float = agree.LOW) -> tuple[np.ndarray, list, set]:
    """(results()'s times and boxes of conf >= low, staying()'s cells). The cells are told from every candidate of
    STAY[3] or more, whatever `low` is: a lamp whose conf goes up and down around `low` is over it in fewer than half
    of the frames, and its pairs came through (12/3, cam2: a headlamp behind the fence at 0.3, 250 rows of the chain
    of 20 minutes at one pixel, each with whatever of cam1 passed its ray)."""
    times, every = results(files, pts, min(low, STAY[3]))
    return times, [B[B[:, 4] >= low] for B in every], staying(every, times)


def at_moment(times: np.ndarray, boxes: list, t: float) -> np.ndarray:
    """(k, 5) the camera's candidates at the moment t: see the module docstring."""
    b = int(np.searchsorted(times, t))
    a = b - 1
    if a < 0 or b >= len(times) or times[b] - times[a] > STEP_S:
        k = min(max(a if b >= len(times) or (a >= 0 and t - times[a] <= times[b] - t) else b, 0), len(times) - 1)
        return boxes[k] if abs(times[k] - t) <= STEP_S / 2 else np.zeros((0, 5))
    w = (t - times[a]) / (times[b] - times[a])
    A, B = boxes[a], boxes[b]
    if not len(A) or not len(B):
        return A if w < 0.5 else B
    ca, cb = agree.centre(A), agree.centre(B)
    sa, sb = (A[:, 2] - A[:, 0] + A[:, 3] - A[:, 1]) / 2, (B[:, 2] - B[:, 0] + B[:, 3] - B[:, 1]) / 2
    near = np.linalg.norm(ca[:, None] - cb[None], axis=-1) <= NEAR
    near &= (sb[None] / sa[:, None] > LIKE[0]) & (sb[None] / sa[:, None] < LIKE[1])
    out = []
    for i, j in zip(*np.nonzero(near)):
        box = A[i, :4] * (1 - w) + B[j, :4] * w
        out.append([*box, float(np.sqrt(A[i, 4] * B[j, 4]))])
    alone = A[~near.any(1)] if w < 0.5 else B[~near.any(0)]
    return np.concatenate([np.array(out, float).reshape(-1, 5), alone])


class Camera(agree.Camera):
    """agree.Camera with the calibration of a time looked up fast (a whole recording asks for every frame)."""
    def __init__(self, n: int, video: str):
        super().__init__(n, video)
        timeline = self.cal if isinstance(self.cal, list) else [(0.0, self.cal)]
        self.starts, self.cals = np.array([s for s, _ in timeline]), [c for _, c in timeline]
        self.C, self.f = agree.rays.centre_from_calibration(self.cals[len(self.cals) // 2])

    def at(self, t: float):
        return self.cals[max(int(np.searchsorted(self.starts, t, side="right")) - 1, 0)]


def found_pairs(cams: dict, t1: np.ndarray, b1: list, t2: np.ndarray, b2: list, k0: int, k1: int, shift: float, meet: float) -> list:
    """[cam2 frame k0..k1) -> [(X, score, (box1, box2, miss))]: agree.py's step 3 on cam2's frames."""
    C1, C2 = cams["cam1"].C, cams["cam2"].C
    out = []
    for k in range(k0, k1):
        t = float(t2[k])
        B2, B1 = b2[k], at_moment(t1, b1, t + shift)
        items = []
        if len(B1) and len(B2):
            p1, p2 = cams["cam1"].floor(agree.centre(B1), t + shift), cams["cam2"].floor(agree.centre(B2), t)
            i, j, X, m = agree.pairs(p1, p2, C1, C2, meet)
            if len(i):
                r1 = (B1[i, 2] - B1[i, 0] + B1[i, 3] - B1[i, 1]) / 2 / agree.ball_px(C1, cams["cam1"].f, X)
                r2 = (B2[j, 2] - B2[j, 0] + B2[j, 3] - B2[j, 1]) / 2 / agree.ball_px(C2, cams["cam2"].f, X)
                ok = (r1 > agree.SIZE[0]) & (r1 < agree.SIZE[1]) & (r2 > agree.SIZE[0]) & (r2 < agree.SIZE[1])
                items = [(X[n], float(B1[i[n], 4] * B2[j[n], 4]) ** 0.5 * (1 - 0.5 * m[n] / meet), (B1[i[n]], B2[j[n]], float(m[n])))
                         for n in np.flatnonzero(ok)]
        out.append(items)
    return out


def staying(boxes: list, times: np.ndarray) -> set:
    """{(block, cell x, cell y)} of the picture where candidates stay: see STAY."""
    px, block_s, share, conf = STAY
    seen, frames = {}, {}
    for i, B in enumerate(boxes):
        blk = int(times[i] // block_s)
        frames[blk] = frames.get(blk, 0) + 1
        c = agree.centre(B[B[:, 4] >= conf]) if len(B) else np.zeros((0, 2))
        for cell in {(int(x // px), int(y // px)) for x, y in c}:
            seen[(blk, *cell)] = seen.get((blk, *cell), 0) + 1
    return {k for k, n in seen.items() if n >= share * frames[k[0]]}


def stays(cells: set, t: float, uv: np.ndarray) -> bool:
    """Is the picture point uv at time t in a cell where candidates stay, or next to one."""
    px, block_s = STAY[0], STAY[1]
    cx, cy, blk = int(uv[0] // px), int(uv[1] // px), int(t // block_s)
    return any((blk, cx + dx, cy + dy) in cells for dx in (-1, 0, 1) for dy in (-1, 0, 1))


def moving_pairs(found: list, times: np.ndarray, shift: float, stay1: set, stay2: set) -> list:
    """found without the pairs that have a box where candidates stay. times: cam2's clock of every frame of found."""
    return [[it for it in f if not (stays(stay1, float(times[k] + shift), agree.centre(it[2][0][None])[0])
                                    or stays(stay2, float(times[k]), agree.centre(it[2][1][None])[0]))]
            for k, f in enumerate(found)]


def hanging(found: list, fps: float) -> list:
    """[(place (3,), first frame, last frame)] where pairs stay in the air: see HANG."""
    high, stay_s, of_s = HANG
    cells = {}
    for k, items in enumerate(found):
        for cell in {tuple(np.floor(X / agree.STILL[0]).astype(int)) for X, _, _ in items if X[2] > high}:
            cells.setdefault(cell, []).append(k)
    n, out = max(int(stay_s * fps), 2), []
    for cell, ks in cells.items():
        ks = np.array(ks)
        if len(ks) < n:
            continue
        first = np.flatnonzero(ks[n - 1:] - ks[:len(ks) - n + 1] <= of_s * fps)       # n frames within of_s start here
        if not len(first):
            continue
        place = (np.array(cell) + 0.5) * agree.STILL[0]
        k0, k1 = ks[first[0]], ks[first[0] + n - 1]
        for i in first[1:]:
            if ks[i] > k1:
                out.append((place, int(k0), int(k1)))
                k0 = ks[i]
            k1 = ks[i + n - 1]
        out.append((place, int(k0), int(k1)))
    return out


def chain_of(found: list, fps: float) -> tuple[list, np.ndarray, list, list]:
    """(the chain as agree.follow gives it, the spare balls' places, the pairs it was taken from, hanging())."""
    spare = agree.lying_places(found, fps)
    kept = [[it for it in f if not len(spare) or np.linalg.norm(spare - it[0][:2], axis=1).min() > agree.STILL[0]] for f in found]
    hang = hanging(kept, fps)
    for place, k0, k1 in hang:
        for k in range(max(k0 - int(fps), 0), min(k1 + int(fps) + 1, len(kept))):
            kept[k] = [it for it in kept[k] if np.linalg.norm(place - it[0]) > agree.STILL[0]]
    return agree.follow(kept, fps), spare, kept, hang


def picture_results(files: list, where, times: dict) -> dict:
    """{ground-truth picture: the result number of its camera's video}. where is the clip's start in seconds (the
    N-th picture frame is the video's frame at start + N / 30: true of a clip that is the video itself) or the
    file of clip_frames.py (the frame it really is)."""
    table = json.loads(Path(where).read_text()) if not isinstance(where, float) else None
    out = {}
    for f in files:
        cam, n = f.split("_")[0], int(f.split("_")[1][1:])
        out[f] = table[cam][n] if table else int(np.argmin(np.abs(times[cam] - (where + n / 30.0))))
    return out


def gt_where(a: str):
    return float(a) if a.replace(".", "", 1).isdigit() else a


def gt_score(gt_dir: Path, where, t1: np.ndarray, t2: np.ndarray, shift: float, rows: dict) -> str:
    """The chain against the ball ground truth, as agree.py counts: rows {cam2 frame: (box1, box2)}. A cam1 picture
    is scored with the row of the cam2 frame of its moment (cam1's boxes in the rows are at cam2's moments)."""
    files, gt = score.load_gt(gt_dir)
    parked = score.load_parked(gt_dir)
    at = picture_results(files, where, {"cam1": t1, "cam2": t2})
    pred = {}
    for f in files:
        cam = f.split("_")[0]
        t = t2[at[f]] if cam == "cam2" else t1[at[f]] - shift
        k = int(np.argmin(np.abs(t2 - t)))
        if k in rows and abs(t2[k] - t) < 0.02:
            pred[f] = [tuple(rows[k][CAMS.index(cam)])]
    return agree.line("the chain", agree.tally(pred, files, gt, parked))


def main():
    a = sys.argv[1:]
    opt = {"--from": 0.0, "--to": None, "--shift": 0.0, "--meet": 0.5, "--low": agree.LOW}
    gt = None
    if "--gt" in a:
        i = a.index("--gt")
        gt, a = (Path(a[i + 1]), gt_where(a[i + 2])), a[:i] + a[i + 3:]
    for k in list(opt):
        if k in a:
            i = a.index(k)
            opt[k], a = float(a[i + 1]), a[:i] + a[i + 2:]
    videos, lists, pts, out = a[0:2], [x.split(",") for x in a[2:4]], [np.load(p) for p in a[4:6]], a[6]
    (t1, b1, stay1), (t2, b2, stay2) = (results_and_still(lists[i], pts[i], opt["--low"]) for i in range(2))
    fps = (len(t2) - 1) / (t2[-1] - t2[0])
    k0 = int(np.searchsorted(t2, opt["--from"]))
    k1 = int(np.searchsorted(t2, opt["--to"])) if opt["--to"] is not None else len(t2)
    cams = {c: Camera(i + 1, videos[i]) for i, c in enumerate(CAMS)}
    print(f"cam1 {len(t1)} results at {(len(t1) - 1) / (t1[-1] - t1[0]):.2f} a second, cam2 {len(t2)} at {fps:.2f}; "
          f"cam2 frames {k0}..{k1} ({t2[k0]:.1f}..{t2[k1 - 1]:.1f} s), cam1 = cam2 + {opt['--shift']} s")
    print(f"candidates at conf >= {opt['--low']}: {np.mean([len(b) for b in b1]):.1f} a frame in cam1, {np.mean([len(b) for b in b2[k0:k1]]):.1f} in cam2")
    found = found_pairs(cams, t1, b1, t2, b2, k0, k1, opt["--shift"], opt["--meet"])
    n_pairs = np.array([len(f) for f in found])
    print(f"pairs whose rays pass within {opt['--meet']} m: in {(n_pairs > 0).mean():.0%} of the frames, {n_pairs[n_pairs > 0].mean():.1f} a frame where there is one")
    found = moving_pairs(found, t2[k0:k1], opt["--shift"], stay1, stay2)
    n_moving = np.array([len(f) for f in found])
    print(f"spots of the picture where candidates stay: {len({c[1:] for c in stay1})} in cam1, {len({c[1:] for c in stay2})} in cam2; "
          f"{n_pairs.sum() - n_moving.sum()} pairs with a box there left out, {((n_pairs > 0) & (n_moving == 0)).sum()} frames lose every pair")
    chain, spare, kept, hang = chain_of(found, fps)
    starts = sum(not link for _, _, link in chain)
    known = np.zeros(len(found), bool)
    known[[k for k, _, _ in chain]] = True
    edge = np.flatnonzero(np.diff(np.concatenate([[0], (~known).astype(int), [0]])))
    gaps = (edge[1::2] - edge[::2]) / fps if len(edge) else np.zeros(1)
    print(f"spare balls off the court: {len(spare)} place(s) {np.round(spare, 1).tolist()}")
    print(f"places in the air where pairs stay: {len(hang)} time(s), {sum(k1 - k0 + 1 for _, k0, k1 in hang) / fps:.0f} s in all, "
          f"at {sorted({tuple(np.round(p, 1).tolist()) for p, _, _ in hang})[:8]}")
    print(f"the chain: {len(chain)} pairs in {starts} stretches, a 3D place in {known.mean():.0%} of the frames; without one: "
          f"{len(gaps)} stretches, longest {gaps.max():.1f} s, {gaps[gaps > 1].sum() / (len(found) / fps):.0%} of the time in stretches over 1 s")
    rows = [(k0 + k, *kept[k][i], link) for k, i, link in chain]
    z = np.array([r[1][2] for r in rows])
    miss = np.array([r[3][2] for r in rows])
    print(f"height on the chain: median {np.median(z):.2f} m, {(z > 0.5).mean():.0%} above 0.5 m, highest {z.max():.1f} m; "
          f"rays pass at {np.median(miss):.2f} m (median)")
    if gt:
        print(gt_score(gt[0], gt[1], t1, t2, opt["--shift"], {r[0]: r[3][:2] for r in rows}))
    np.savez_compressed(out, t=t2[[r[0] for r in rows]], frame=np.array([r[0] for r in rows]), xyz=np.array([r[1] for r in rows]),
                        box1=np.array([r[3][0] for r in rows]), box2=np.array([r[3][1] for r in rows]), miss=miss,
                        linked=np.array([r[4] for r in rows]), shift=opt["--shift"])
    print("->", out)


if __name__ == "__main__":
    main()
