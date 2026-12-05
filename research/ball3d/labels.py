"""Ball pre-labels of a recording from the two-camera chain (docs/ball-3d.md section 6): for every frame of each
camera in which the ball's 3D place is known, which candidate is the ball and which are certainly not.

    python research/ball3d/labels.py VIDEO1 VIDEO2 CAM1.csv[,CAM1b.csv] CAM2.csv[,CAM2b.csv] PTS1.npy PTS2.npy
                                     CHAIN.npz OUT.npz [--low 0.03] [--gt GT_DIR CLIP_START|FRAMES.json]

CHAIN.npz is game.py's output; the other arguments are game.py's. The ball's place at a camera's own frame is the
chain's place at that moment: the row of the chain, or the straight line between two rows that follow each other
within FILL_S (agree.py: longer gaps are not filled, the ball changes direction at a foot). It is put into the
picture, and of the frame's candidates
  ball      the nearest one within NEAR ball sizes of that point;
  placed    no candidate there: a box of a ball's size at the point (the model did not find the ball, or it is
            behind somebody: not to be learned from without a look);
  not ball  every candidate further than FAR ball sizes from the point: there is one ball in play;
  ignored   candidates in between, and those of a spot of the picture where candidates stay (a spare ball, a mark
            on the floor: STILL) - they are balls to the eye and not the ball in play.
Frames without a known place give nothing: a candidate there may be the ball that only this camera sees.

OUT.npz, per camera c: c_frame (the video's frame number), c_t, c_box (x1 y1 x2 y2 conf; conf 0 for placed),
c_kind (1 ball, 2 placed, 0 not ball, -1 ignored), c_known (frame numbers with a known place).
--gt counts the labels against the ball ground truth (game.py: CLIP_START for a clip, clip_frames.py's file for the
whole videos).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "ball3d"))
import agree  # noqa: E402
import game  # noqa: E402

from training.ball import eval as score  # noqa: E402

CAMS = agree.CAMS
NEAR, FAR = 1.5, 4.0             # ball sizes from the ball's point: the ball within NEAR, not the ball beyond FAR
MIN_PX = 4.0                     # and at least this many pixels more, for the far end where a ball is 6 px
STILL = (12, 60.0, 0.5, 0.1)     # cells of (px) with a candidate of conf >= [3] in at least [2] of the frames of [1] s


def place_at(chain: dict, ts: np.ndarray, fill_s: float = agree.FILL_S) -> np.ndarray:
    """(n, 3) the chain's place at the times ts (cam2's clock), NaN where it has none."""
    tc, X, linked = chain["t"], chain["xyz"], chain["linked"]
    out = np.full((len(ts), 3), np.nan)
    b = np.searchsorted(tc, ts)
    exact = (b < len(tc)) & (np.abs(tc[np.minimum(b, len(tc) - 1)] - ts) < 1e-4)
    out[exact] = X[b[exact]]
    a = b - 1
    mid = ~exact & (a >= 0) & (b < len(tc))
    mid[mid] &= linked[b[mid]] & (tc[b[mid]] - tc[a[mid]] <= fill_s + 0.04)
    w = ((ts[mid] - tc[a[mid]]) / (tc[b[mid]] - tc[a[mid]]))[:, None]
    out[mid] = X[a[mid]] * (1 - w) + X[b[mid]] * w
    return out


def still_cells(boxes: list, times: np.ndarray) -> set:
    """{(block, cell x, cell y)} of the picture where candidates stay: see STILL."""
    px, block_s, share, conf = STILL
    seen, frames = {}, {}
    for i, B in enumerate(boxes):
        blk = int(times[i] // block_s)
        frames[blk] = frames.get(blk, 0) + 1
        c = agree.centre(B[B[:, 4] >= conf]) if len(B) else np.zeros((0, 2))
        for cell in {(int(x // px), int(y // px)) for x, y in c}:
            seen[(blk, *cell)] = seen.get((blk, *cell), 0) + 1
    return {k for k, n in seen.items() if n >= share * frames[k[0]]}


def is_still(still: set, t: float, uv: np.ndarray) -> bool:
    px, block_s = STILL[0], STILL[1]
    cx, cy, blk = int(uv[0] // px), int(uv[1] // px), int(t // block_s)
    return any((blk, cx + dx, cy + dy) in still for dx in (-1, 0, 1) for dy in (-1, 0, 1))


def camera_labels(cam, times: np.ndarray, boxes: list, places: np.ndarray, wh=(1920, 1080)) -> dict:
    """The labels of one camera: times are the camera's own, places (n, 3) the ball at each result (NaN: unknown)."""
    still = still_cells(boxes, times)
    rows, known = [], []
    for i in np.flatnonzero(np.isfinite(places[:, 0])):
        t, X, B = float(times[i]), places[i], boxes[i]
        uv = cam.pixel(X, t)[0]
        size = float(agree.ball_px(cam.C, cam.f, X))
        if not (0 <= uv[0] < wh[0] and 0 <= uv[1] < wh[1]):
            continue                                                     # the ball is outside this picture
        known.append(i)
        d = np.linalg.norm(agree.centre(B) - uv, axis=1) if len(B) else np.zeros(0)
        ball = int(np.argmin(d)) if len(B) and d.min() <= NEAR * size + MIN_PX else -1
        if ball < 0:
            rows.append((i, *agree.box_at(uv, size * 1.2), 0.0, 2))
        for j, b in enumerate(B):
            kind = 1 if j == ball else -1 if d[j] <= FAR * size + MIN_PX or is_still(still, t, agree.centre(b)) else 0
            rows.append((i, *b, kind))
    r = np.array(rows, float).reshape(-1, 7)
    return {"result": r[:, 0].astype(int), "box": r[:, 1:6], "kind": r[:, 6].astype(int), "known": np.array(known, int)}


def gt_count(gt_dir: Path, where, times: dict, lab: dict) -> None:
    files, gt = score.load_gt(gt_dir)
    parked = score.load_parked(gt_dir)
    at = {(f.split("_")[0], k): f for f, k in game.picture_results(files, where, times).items()}
    for name, kinds in (("ball", (1,)), ("ball + placed", (1, 2))):
        pred = {}
        for cam in CAMS:
            L = lab[cam]
            for i, b, k in zip(L["result"], L["box"], L["kind"]):
                if k in kinds and (cam, int(i)) in at:
                    pred.setdefault(at[(cam, int(i))], []).append(tuple(b))
        print(agree.line(f"labels: {name}", agree.tally(pred, files, gt, parked)))
    n = wrong = known = known_gt = 0
    for cam in CAMS:
        L = lab[cam]
        for i, b, k in zip(L["result"], L["box"], L["kind"]):
            f = at.get((cam, int(i)))
            if k == 0 and f is not None:
                n += 1
                wrong += f in gt and score.iou(tuple(b), gt[f]) >= score.IOU
        for i in L["known"]:
            f = at.get((cam, int(i)))
            if f is not None:
                known += 1
                known_gt += f in gt
    print(f"   labels: not ball: {n} boxes on ground-truth pictures, {wrong} of them on the true ball; "
          f"the place is known in {known} of {len(files)} pictures, the true ball is visible in {known_gt} of those")


def main():
    a = sys.argv[1:]
    gt = None
    if "--gt" in a:
        i = a.index("--gt")
        gt, a = (Path(a[i + 1]), game.gt_where(a[i + 2])), a[:i] + a[i + 3:]
    low = agree.LOW
    if "--low" in a:                                                 # as game.py's
        i = a.index("--low")
        low, a = float(a[i + 1]), a[:i] + a[i + 2:]
    videos, lists, pts, chain, out = a[0:2], [x.split(",") for x in a[2:4]], [np.load(p) for p in a[4:6]], dict(np.load(a[6])), a[7]
    shift = float(chain["shift"])
    res = [game.results(lists[i], pts[i], low) for i in range(2)]
    cams = {c: game.Camera(i + 1, videos[i]) for i, c in enumerate(CAMS)}
    lab, save = {}, {}
    for n, c in enumerate(CAMS):
        times, boxes = res[n]
        stride = max(int(round(len(pts[n]) / len(times))), 1)
        lab[c] = L = camera_labels(cams[c], times, boxes, place_at(chain, times - (shift if n == 0 else 0.0)))
        kinds = {k: int((L["kind"] == k).sum()) for k in (1, 2, 0, -1)}
        print(f"{c}: the ball's place is known in {len(L['known'])} of {len(times)} frames ({len(L['known']) / len(times):.0%}): "
              f"ball {kinds[1]}, placed {kinds[2]}, not ball {kinds[0]}, ignored {kinds[-1]}")
        save |= {f"{c}_frame": L["result"] * stride + stride - 1, f"{c}_t": times[L["result"]], f"{c}_box": L["box"], f"{c}_kind": L["kind"],
                 f"{c}_known": L["known"] * stride + stride - 1}
    if gt:
        gt_count(gt[0], gt[1], {c: res[n][0] for n, c in enumerate(CAMS)}, lab)
    np.savez_compressed(out, **save)
    print("->", out)


if __name__ == "__main__":
    main()
