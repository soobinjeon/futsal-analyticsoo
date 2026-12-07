"""A scoring set of the balls a model did not find where the two cameras say the ball is, and a model's score on it.

    python -m training.ball.seq.hidden cut VIDEO LABELS.npz CAM OUT_DIR [--reach 4] [--step 1]
    python -m training.ball.seq.hidden MODEL.pt OUT_DIR [--out metrics.json]

The ball ground truth (training.ball.eval) has the balls somebody saw in a picture. A ball behind a leg for three
frames is in no such list, and it is what a model with more frames of time could find. research/ball3d/labels.py
knows where it is: the chain of both cameras has the ball's place before and after a gap of at most agree.FILL_S,
the place in the gap is on the straight line between them (measured: docs/ball-3d.md section 10), and a camera
that has no candidate there gets a "placed" box (kind 2). Some of them are hidden balls, some are plain misses
(blurred, small), and a few are at a wrong place: look at a sample before reading the numbers.

cut    for every placed box of the camera in LABELS.npz a crop of SIZE around it, of the frame and the REACH frames
       before and after (STEP video frames apart):
       OUT_DIR/<cam>_x.npy   (n or more, 2 REACH + 1, SIZE, SIZE, 3) uint8, BGR, in time order
       OUT_DIR/<cam>_y.npy   (n, 6) the box in crop pixels x1 y1 x2 y2, how many frames in a row this camera has
                             no candidate there (the gap this frame is in), the frame's place in that gap (from 0)
       OUT_DIR/<cam>_at.npy  (n, 3) the video's frame number and the crop's corner
       OUT_DIR/<cam>.json    {"reach", "step", "labels"}
score  the model on every crop, with the frames at its own offsets (model.py). A ball counts as found when a peak
       of the threshold or more is within NEAR ball sizes + MIN_PX of the box's centre, the distance at which
       labels.py takes a candidate for the ball. By threshold and by the length of the gap; and the peaks further
       than FAR ball sizes away, per crop (other things in the crop: spare balls, shoes).

The labels come from one model's candidates (--low of labels.py): that model scores next to nothing here by the
way the set is made. The set compares models that are both new to it. It is made of the scoring recording (11/03):
OUT_DIR is not a folder of training crops, and train.py does not read its files (no <cam>_train_y.npy).
"""
import json
import sys
from pathlib import Path

import numpy as np

from .crops import SIZE

NEAR, FAR, MIN_PX = 1.5, 4.0, 4.0        # research/ball3d/labels.py's
THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
GAPS = ((1, 1, "1 frame"), (2, 2, "2"), (3, 4, "3-4"), (5, 99, "5 or more"))
CAMS = ("cam1", "cam2")


def placed(lab: dict, cam: str, wh: tuple, step: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(frame, corner x0 y0 (n, 2), y (n, 6)) of the camera's placed boxes, in the order of the frames: see the module
    docstring."""
    k = np.flatnonzero(lab[cam + "_kind"] == 2)
    k = k[np.argsort(lab[cam + "_frame"][k], kind="stable")]
    frame, box = lab[cam + "_frame"][k].astype(int), lab[cam + "_box"][k, :4]
    centre = (box[:, :2] + box[:, 2:]) / 2
    corner = np.clip((centre - SIZE / 2).round().astype(int), 0, [wh[0] - SIZE, wh[1] - SIZE])
    first = np.r_[True, np.diff(frame) > step] if len(frame) else np.zeros(0, bool)
    run = np.cumsum(first) - 1
    length = np.bincount(run)[run] if len(frame) else np.zeros(0, int)
    place = np.arange(len(frame)) - np.flatnonzero(first)[run] if len(frame) else np.zeros(0, int)
    return frame, corner, np.c_[box - np.tile(corner, 2), length, place].astype(np.float32)


def cut(video: str, lab: dict, cam: str, out: Path, reach: int, step: int, source: str) -> None:
    import cv2
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video)
    wh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame, corner, y = placed(lab, cam, wh, step)
    late = frame - reach * step >= 0                                 # before the video's first frame: left out
    frame, corner, y = frame[late], corner[late], y[late]
    x = np.lib.format.open_memmap(out / f"{cam}_x.npy", "w+", np.uint8, (len(frame), 2 * reach + 1, SIZE, SIZE, 3))
    want = {}
    for i, f in enumerate(frame.tolist()):
        for d in range(-reach, reach + 1):
            want.setdefault(f + d * step, []).append((i, d + reach))
    idx, end, got = 0, max(want) if want else -1, np.zeros((len(frame), 2 * reach + 1), bool)
    while idx <= end and cap.grab():
        if idx in want:
            ok, img = cap.retrieve()
            if ok:
                for i, j in want[idx]:
                    x0, y0 = corner[i]
                    x[i, j], got[i, j] = img[y0:y0 + SIZE, x0:x0 + SIZE], True
        idx += 1
    x.flush()
    whole = got.all(1)
    n = len(frame) if whole.all() else int(np.argmin(whole))         # the video ends: the crops after it lack frames
    np.save(out / f"{cam}_y.npy", y[:n])                             # (their rows of _x.npy stay, unused)
    np.save(out / f"{cam}_at.npy", np.c_[frame, corner][:n].astype(np.int32))
    (out / f"{cam}.json").write_text(json.dumps({"reach": reach, "step": step, "labels": source}))
    gaps = y[:n][y[:n, 5] == 0, 4]
    print(f"{cam}: {n} placed boxes in {len(gaps)} gaps (" + ", ".join(
        f"{name}: {int(((gaps >= a) & (gaps <= b)).sum())}" for a, b, name in GAPS) + f") -> {out}", flush=True)


def found(peaks_of: np.ndarray, box: np.ndarray) -> tuple[float, np.ndarray]:
    """(the conf of the strongest peak that is the box's ball, or 0; the confs of the peaks that are far from it)."""
    if not len(peaks_of):
        return 0.0, np.zeros(0)
    size = max(float(np.sqrt((box[2] - box[0]) * (box[3] - box[1]))) / 1.2, 2.0)       # labels.py's box is 1.2 ball sizes
    d = np.linalg.norm((peaks_of[:, :2] + peaks_of[:, 2:4]) / 2 - (box[:2] + box[2:4]) / 2, axis=1)
    on = d <= NEAR * size + MIN_PX
    return float(peaks_of[on, 4].max()) if on.any() else 0.0, peaks_of[d > FAR * size + MIN_PX, 4]


def tally(conf: np.ndarray, gap: np.ndarray, away: list) -> dict:
    """{threshold: {"found", "of", "by_gap": {name: [found, of]}, "elsewhere": peaks far from the box, a crop}}."""
    out = {}
    for t in THRESHOLDS:
        out[str(t)] = {"found": int((conf >= t).sum()), "of": len(conf),
                       "by_gap": {name: [int(((conf >= t) & (gap >= a) & (gap <= b)).sum()), int(((gap >= a) & (gap <= b)).sum())] for a, b, name in GAPS},
                       "elsewhere": round(sum(int((c >= t).sum()) for c in away) / max(len(conf), 1), 4)}
    return out


def score(model_file: str, root: Path, batch: int = 32) -> dict:
    import torch

    from .model import load, peaks
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = load(model_file, dev)
    conf, gap, away = [], [], []
    for cam in CAMS:
        if not (root / f"{cam}.json").exists():
            continue
        reach = int(json.loads((root / f"{cam}.json").read_text())["reach"])
        assert max(abs(d) for d in net.offsets) <= reach, f"the model sees frames at {net.offsets}: cut the set again with --reach"
        x, y = np.load(root / f"{cam}_x.npy", mmap_mode="r"), np.load(root / f"{cam}_y.npy")
        pick = [reach + d for d in net.offsets]
        for a in range(0, len(y), batch):
            pic = torch.from_numpy(np.ascontiguousarray(x[a:min(a + batch, len(y))][:, pick])).to(dev)
            n, f, h, w, _ = pic.shape
            pic = pic.permute(0, 1, 4, 2, 3).reshape(n, f * 3, h, w).float() / 255.0 - 0.5
            with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                res = peaks(net(pic.contiguous(memory_format=torch.channels_last)), low=THRESHOLDS[0])
            for p, row in zip(res, y[a:a + batch]):
                c, far = found(p, row[:4])
                conf.append(c)
                away.append(far)
            gap += y[a:a + batch, 4].tolist()
    return {"offsets": list(net.offsets), "by_threshold": tally(np.array(conf), np.array(gap), away)}


def main():
    a = sys.argv[1:]
    opt = {"--reach": 4, "--step": 1, "--out": ""}
    for k in list(opt):
        if k in a:
            i = a.index(k)
            opt[k], a = type(opt[k])(a[i + 1]), a[:i] + a[i + 2:]
    if a[0] == "cut":
        cut(a[1], dict(np.load(a[2])), a[3], Path(a[4]), opt["--reach"], opt["--step"], Path(a[2]).name)
        return
    res = score(a[0], Path(a[1]))
    print(f"{a[0]}: frames at {res['offsets']}")
    for t, r in res["by_threshold"].items():
        print(f"   conf >= {t:<4}: found {r['found']} of {r['of']} ({r['found'] / max(r['of'], 1):.1%}); by the gap's length: "
              + ", ".join(f"{name} {v[0]}/{v[1]}" for name, v in r["by_gap"].items()) + f"; peaks elsewhere {r['elsewhere']:.3f} a crop", flush=True)
    if opt["--out"]:
        Path(opt["--out"]).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
