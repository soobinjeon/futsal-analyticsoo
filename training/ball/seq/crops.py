"""Training crops for the multi-frame ball model from the pre-labels of a recording (docs/ball-3d.md section 8).

    python -m training.ball.seq.crops VIDEO LABELS.npz CAM OUT_DIR [--every 2] [--val-from 2800] [--seed 0] [--followed]

LABELS.npz is research/ball3d/labels.py's file, CAM cam1 or cam2. Only frames in which the ball's 3D place is known
are used: there every candidate has a label, and the rest of the picture has no ball in play. With --followed also
the frames in which the ball was followed in this camera alone (labels.py: kind 3; the frame's other candidates are
ignored there). Of every EVERY-th such frame
  - one crop around the ball (or around the placed box where the old model found none), put at a random offset;
  - with NEG_SHARE one crop around a "not ball" candidate (what the old model takes for a ball);
  - with ANY_SHARE one crop anywhere in the picture.
A crop is SIZE x SIZE pixels of three frames: the frame and the ones a detection step (about 1/30 s) before and after.
Frames from --val-from seconds on go to the validation files.

OUT_DIR/<cam>_<train|val>_x.npy   (n, 3, SIZE, SIZE, 3) uint8, BGR, frames in time order
OUT_DIR/<cam>_<train|val>_y.npy   (n, ROWS, 5) the frame's labels inside the crop: x1 y1 x2 y2 in crop pixels, kind
                                  (1 ball, 2 placed, 3 followed, 0 not ball, -1 ignored); NaN rows fill up
OUT_DIR/<cam>_<train|val>_at.npy  (n, 3) the video's frame number and the crop's corner x0 y0
The crops are pictures of people: OUT_DIR belongs outside the repository. The ball ground truth's recording (11/03)
must not be given here.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

SIZE, ROWS = 224, 12
NEG_SHARE, ANY_SHARE = 0.5, 0.1
EDGE = 48                                # the labelled thing is at least this far inside the crop


def corner(rng, c: np.ndarray, wh: tuple) -> tuple[int, int]:
    j = SIZE / 2 - EDGE
    x0, y0 = (c - SIZE / 2 + rng.uniform(-j, j, 2)).round().astype(int)
    return int(np.clip(x0, 0, wh[0] - SIZE)), int(np.clip(y0, 0, wh[1] - SIZE))


def plan(lab: dict, cam: str, every: int, rng, wh: tuple, followed: bool = False) -> list:
    """[(frame, x0, y0, labels (ROWS, 5))] of the crops to cut."""
    frame, box, kind = lab[cam + "_frame"], lab[cam + "_box"][:, :4], lab[cam + "_kind"]
    order = np.argsort(frame, kind="stable")
    frame, box, kind = frame[order], box[order], kind[order]
    frames = np.union1d(lab[cam + "_known"], lab[cam + "_followed"]) if followed else lab[cam + "_known"]
    first, last = np.searchsorted(frame, frames), np.searchsorted(frame, frames, side="right")
    out = []
    for f, a, b in zip(frames[::every].tolist(), first[::every], last[::every]):
        B, K = box[a:b], kind[a:b]
        centre = (B[:, :2] + B[:, 2:]) / 2
        corners = []
        main = np.flatnonzero((K == 1) | (K == 2) | (K == 3))
        if len(main):
            corners.append(corner(rng, centre[main[0]], wh))
        other = np.flatnonzero(K == 0)
        if len(other) and rng.random() < NEG_SHARE:
            corners.append(corner(rng, centre[rng.choice(other)], wh))
        if rng.random() < ANY_SHARE:
            corners.append((int(rng.integers(0, wh[0] - SIZE + 1)), int(rng.integers(0, wh[1] - SIZE + 1))))
        for x0, y0 in corners:
            inside = (B[:, 2] > x0) & (B[:, 0] < x0 + SIZE) & (B[:, 3] > y0) & (B[:, 1] < y0 + SIZE)
            y = np.full((ROWS, 5), np.nan, np.float32)
            rows = np.flatnonzero(inside)[:ROWS]
            y[:len(rows), :4] = B[rows] - [x0, y0, x0, y0]
            y[:len(rows), 4] = K[rows]
            out.append((f, x0, y0, y))
    return out


def main():
    a = sys.argv[1:]
    followed = "--followed" in a
    a = [x for x in a if x != "--followed"]
    opt = {"--every": 2, "--val-from": 2800.0, "--seed": 0}
    for k in list(opt):
        if k in a:
            i = a.index(k)
            opt[k], a = type(opt[k])(a[i + 1]), a[:i] + a[i + 2:]
    video, lab, cam, out = a[0], dict(np.load(a[1])), a[2], Path(a[3])
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video)
    wh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    known = lab[cam + "_known"]
    step = int(np.diff(known).min())                                 # video frames per detection step
    crops = plan(lab, cam, int(opt["--every"]), np.random.default_rng(int(opt["--seed"])), wh, followed)
    crops = [c for c in crops if c[0] - step >= 0]
    t_of = dict(zip(lab[cam + "_frame"].tolist(), lab[cam + "_t"].tolist()))
    val = np.array([t_of.get(c[0], 0.0) >= opt["--val-from"] for c in crops])
    files, n = {}, {"train": int((~val).sum()), "val": int(val.sum())}
    for part in n:
        files[part] = (np.lib.format.open_memmap(out / f"{cam}_{part}_x.npy", "w+", np.uint8, (n[part], 3, SIZE, SIZE, 3)),
                       np.zeros((n[part], ROWS, 5), np.float32), np.zeros((n[part], 3), np.int32), [0])
    print(f"{cam}: {wh[0]}x{wh[1]}, a detection step is {step} frame(s); {len(known)} frames with a known place, "
          f"{n['train']} training crops, {n['val']} validation crops", flush=True)
    by_last = {}
    for i, c in enumerate(crops):
        by_last.setdefault(c[0] + step, []).append(i)
    need = {f + d for f, *_ in crops for d in (-step, 0, step)}
    end, held, idx = max(by_last), {}, 0
    while idx <= end and cap.grab():
        if idx in need:
            ok, img = cap.retrieve()
            if ok:
                held[idx] = img
        for i in by_last.get(idx, []):
            f, x0, y0, y = crops[i]
            three = [held.get(f + d) for d in (-step, 0, step)]
            x, ys, at, k = files["val" if val[i] else "train"]
            if all(im is not None for im in three):
                x[k[0]] = np.stack([im[y0:y0 + SIZE, x0:x0 + SIZE] for im in three])
                ys[k[0]], at[k[0]] = y, (f, x0, y0)
                k[0] += 1
        for old in [q for q in held if q < idx - 2 * step]:
            del held[old]
        idx += 1
        if idx % 20000 == 0:
            print(f"   frame {idx} of {end}", flush=True)
    for part, (x, ys, at, k) in files.items():
        x.flush()
        np.save(out / f"{cam}_{part}_y.npy", ys[:k[0]])
        np.save(out / f"{cam}_{part}_at.npy", at[:k[0]])
        kinds = ys[:k[0], :, 4]
        print(f"   {part}: {k[0]} crops written (of {n[part]}), with a ball {int((kinds == 1).any(1).sum())}, with a followed ball {int((kinds == 3).any(1).sum())}, with a placed box "
              f"{int((kinds == 2).any(1).sum())}, not-ball candidates {int((kinds == 0).sum())}", flush=True)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
