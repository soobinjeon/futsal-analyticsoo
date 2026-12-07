"""Score the multi-frame ball model on the 11/03 ball ground truth, on the videos' own frames.

    python -m training.ball.seq.score frames GT_DIR FRAMES.json VIDEO1 VIDEO2 CACHE_DIR [--reach 1]
    python -m training.ball.seq.score MODEL.pt GT_DIR CACHE_DIR [--out metrics.json] [--boxes BOXES.csv]

frames  cuts, for every ground-truth picture, the video's frame it is (research/ball3d/clip_frames.py's FRAMES.json)
        and the REACH frames before and after it: CACHE_DIR/<cam>.npy (pictures, 2 REACH + 1, h, w, 3) and <cam>.json
        (the files). A model with frames further away than one step (model.py: offsets) needs a larger REACH.
The second form runs the model on those and counts as training.ball.eval does (a box at IoU >= 0.3 with the
picture's ball is a hit, any other box is false, boxes on the parked spare balls are left out), for a row of
thresholds and for the threshold stored with the model (chosen on the 10/8 validation crops, not here).
--boxes writes the model's boxes on every picture (file,x1,y1,x2,y2,conf; for training.ball.gt_more).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from .. import eval as score

THRESHOLDS = (0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6)
CAMS = ("cam1", "cam2")


def cut_frames(gt_dir: Path, table: dict, videos: list, cache: Path, reach: int = 1) -> None:
    import cv2
    files, _ = score.load_gt(gt_dir)
    cache.mkdir(parents=True, exist_ok=True)
    for cam, video in zip(CAMS, videos):
        mine = [f for f in files if f.startswith(cam)]
        at = [table[cam][int(f.split("_")[1][1:])] for f in mine]        # 11/03: a result is a frame
        cap = cv2.VideoCapture(video)
        h, w = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        out = np.lib.format.open_memmap(cache / f"{cam}.npy", "w+", np.uint8, (len(mine), 2 * reach + 1, h, w, 3))
        need = {}                                                    # a frame can be a neighbour of several pictures
        for i, k in enumerate(at):
            for d in range(-reach, reach + 1):
                need.setdefault(k + d, []).append((i, d + reach))
        idx, got = 0, 0
        while idx <= max(need) and cap.grab():
            if idx in need:
                ok, img = cap.retrieve()
                if ok:
                    for i, j in need[idx]:
                        out[i, j] = img
                    got += 1
            idx += 1
        out.flush()
        (cache / f"{cam}.json").write_text(json.dumps({"files": mine, "frames": at, "reach": reach}))
        print(f"{cam}: {len(mine)} pictures, {got} of {len(need)} frames read", flush=True)


def tally(pred: dict, files: list, gt: dict, parked: dict, low: float) -> dict:
    pred = score.drop_parked({f: [b for b in pred.get(f, []) if b[4] >= low] for f in files}, parked)
    out = {}
    for cam in (*CAMS, "all"):
        hit = false = n_gt = 0
        for f in files:
            if cam != "all" and not f.startswith(cam):
                continue
            n_gt += f in gt
            found = False
            for b in sorted(pred[f], key=lambda b: -b[4]):
                if f in gt and not found and score.iou(b, gt[f]) >= score.IOU:
                    found = True
                else:
                    false += 1
            hit += found
        out[cam] = {"gt": n_gt, "hit": hit, "false": false, "p": round(hit / max(hit + false, 1), 4), "r": round(hit / max(n_gt, 1), 4)}
    return out


WIDTHS = ((0, 10), (10, 14), (14, 20), (20, 1e9))


def by_width(pred: dict, gt: dict, low: float) -> list:
    """[(balls, found)] for the balls under 10, 10-14, 14-20 and 20 or more pixels wide: the far ball is the small one."""
    out = []
    for lo, hi in WIDTHS:
        mine = [f for f, g in gt.items() if lo <= g[2] - g[0] < hi]
        out.append((len(mine), sum(any(b[4] >= low and score.iou(b, gt[f]) >= score.IOU for b in pred.get(f, [])) for f in mine)))
    return out


def line(t: dict) -> str:
    return "  ".join(f"{c}: P {t[c]['p']:.3f} R {t[c]['r']:.3f} ({t[c]['hit']}/{t[c]['gt']}, false {t[c]['false']})" for c in ("all", *CAMS))


def main():
    a = sys.argv[1:]
    if a[0] == "frames":
        reach = 1
        if "--reach" in a:
            i = a.index("--reach")
            reach, a = int(a[i + 1]), a[:i] + a[i + 2:]
        cut_frames(Path(a[1]), json.loads(Path(a[2]).read_text()), a[3:5], Path(a[5]), reach)
        return
    import torch

    from .model import load, peaks
    out_file = box_file = None
    if "--out" in a:
        i = a.index("--out")
        out_file, a = a[i + 1], a[:i] + a[i + 2:]
    if "--boxes" in a:
        i = a.index("--boxes")
        box_file, a = a[i + 1], a[:i] + a[i + 2:]
    net, gt_dir, cache = load(a[0]), Path(a[1]), Path(a[2])
    files, gt = score.load_gt(gt_dir)
    parked = score.load_parked(gt_dir)
    pred = {}
    for cam in CAMS:
        meta = json.loads((cache / f"{cam}.json").read_text())
        names, reach = meta["files"], int(meta.get("reach", 1))
        assert max(abs(d) for d in net.offsets) <= reach, f"the model sees frames at {net.offsets}: cut the frames again with --reach"
        x = np.load(cache / f"{cam}.npy", mmap_mode="r")
        for i, f in enumerate(names):
            pic = torch.from_numpy(np.stack([x[i, reach + d] for d in net.offsets])).cuda()
            n, h, w, _ = pic.shape
            pic = pic.permute(0, 3, 1, 2).reshape(1, n * 3, h, w).float() / 255.0 - 0.5
            pad = (-h) % 8, (-w) % 8
            pic = torch.nn.functional.pad(pic, (0, pad[1], 0, pad[0]), mode="replicate")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(pic.contiguous(memory_format=torch.channels_last))
            pred[f] = [tuple(b) for b in peaks(o[:, :, :h, :w], low=THRESHOLDS[0])[0].tolist()]
    if box_file:
        with open(box_file, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "x1", "y1", "x2", "y2", "conf"])
            w.writerows([f, *(round(v, 2) for v in b[:4]), round(b[4], 4)] for f in files for b in pred.get(f, []))
    stored = float(torch.load(a[0], map_location="cpu", weights_only=True).get("threshold", 0.3))
    res = {}
    for t in THRESHOLDS:
        res[str(t)] = tally(pred, files, gt, parked, t)
        print(f"   conf >= {t:<4}: {line(res[str(t)])}" + ("   <- the model's threshold" if t == stored else ""), flush=True)
    sizes = {str(t): by_width(pred, gt, t) for t in (0.3, 0.5)}
    for t, rows in sizes.items():
        print(f"   conf >= {t:<4}: by the ball's width: " + ", ".join(f"{name} {found}/{n}" for name, (n, found) in zip(
            ("under 10 px", "10-14 px", "14-20 px", "20 px or more"), rows)), flush=True)
    if out_file:
        Path(out_file).write_text(json.dumps({"threshold": stored, "by_threshold": res, "by_width": sizes, "pictures": len(files)}, indent=1))


if __name__ == "__main__":
    main()
