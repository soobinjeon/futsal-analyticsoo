"""Does the ball model find far (small) balls when the far band of the picture is enlarged? 11/03 ground truth.

    python research/ball3d/far_band.py MODEL.pt GT_DIR CACHE_DIR [--band 100-380] [--scales 1.5,2]

The model runs on the whole frame as score.py does, and again on the band of rows enlarged by each scale; the band's
boxes are put back into the picture and joined with the whole frame's (a box near one of the whole frame's is the
same box: the higher conf is kept). Counted as score.py counts.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.ball import eval as score  # noqa: E402
from training.ball.seq.model import load, peaks  # noqa: E402

THRESHOLDS = (0.3, 0.4, 0.5)
WIDTHS = ((0, 10), (10, 14), (14, 20), (20, 1e9))
CAMS = ("cam1", "cam2")


def tally(pred, files, gt, parked, low):
    pred = score.drop_parked({f: [b for b in pred.get(f, []) if b[4] >= low] for f in files}, parked)
    hit = false = 0
    for f in files:
        found = False
        for b in sorted(pred[f], key=lambda b: -b[4]):
            if f in gt and not found and score.iou(b, gt[f]) >= score.IOU:
                found = True
            else:
                false += 1
        hit += found
    return hit, false


def by_width(pred, gt, low):
    out = []
    for lo, hi in WIDTHS:
        mine = [f for f, g in gt.items() if lo <= g[2] - g[0] < hi]
        out.append((len(mine), sum(any(b[4] >= low and score.iou(b, gt[f]) >= score.IOU for b in pred.get(f, [])) for f in mine)))
    return out


def run(net, x):
    n3, h, w = x.shape[1:]
    pad = (-h) % 8, (-w) % 8
    x = F.pad(x, (0, pad[1], 0, pad[0]), mode="replicate")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        o = net(x.contiguous(memory_format=torch.channels_last))
    return [tuple(b) for b in peaks(o[:, :, :h, :w], low=0.1)[0].tolist()]


def join(a, b):
    out = list(a)
    for q in b:
        c = ((q[0] + q[2]) / 2, (q[1] + q[3]) / 2)
        j = next((k for k, p in enumerate(out) if score.iou(p, q) >= 0.3 or np.hypot((p[0] + p[2]) / 2 - c[0], (p[1] + p[3]) / 2 - c[1]) <= 6), None)
        if j is None:
            out.append(q)
        elif q[4] > out[j][4]:
            out[j] = q
    return out


def main():
    a = sys.argv[1:]
    band, scales = (100, 380), (1.5, 2.0)
    if "--band" in a:
        i = a.index("--band")
        band, a = tuple(int(v) for v in a[i + 1].split("-")), a[:i] + a[i + 2:]
    if "--scales" in a:
        i = a.index("--scales")
        scales, a = tuple(float(v) for v in a[i + 1].split(",")), a[:i] + a[i + 2:]
    net, gt_dir, cache = load(a[0]), Path(a[1]), Path(a[2])
    files, gt = score.load_gt(gt_dir)
    parked = score.load_parked(gt_dir)
    whole, enlarged = {}, {s: {} for s in scales}
    for cam in CAMS:
        meta = json.loads((cache / f"{cam}.json").read_text())
        names, reach = meta["files"], int(meta.get("reach", 1))
        xs = np.load(cache / f"{cam}.npy", mmap_mode="r")
        for i, f in enumerate(names):
            pic = torch.from_numpy(np.stack([xs[i, reach + d] for d in net.offsets])).cuda()
            n, h, w, _ = pic.shape
            x = pic.permute(0, 3, 1, 2).reshape(1, n * 3, h, w).float() / 255.0 - 0.5
            whole[f] = run(net, x)
            for s in scales:
                part = F.interpolate(x[:, :, band[0]:band[1]], scale_factor=s, mode="bilinear", align_corners=False)
                got = run(net, part)
                enlarged[s][f] = [(b[0] / s, b[1] / s + band[0], b[2] / s, b[3] / s + band[0], b[4]) for b in got]
    print(f"band rows {band[0]}-{band[1]}, scales {scales}; {len(files)} pictures, {len(gt)} balls")
    rows = [("whole frame", whole)]
    for s in scales:
        rows.append((f"band x{s:g} alone (inside the band)", enlarged[s]))
        rows.append((f"whole + band x{s:g}", {f: join(whole[f], enlarged[s][f]) for f in files}))
    for name, pred in rows:
        print(f"== {name}")
        for t in THRESHOLDS:
            hit, false = tally(pred, files, gt, parked, t)
            w = by_width(pred, gt, t)
            print(f"   conf >= {t}: found {hit} / false {false}; by width (<10, 10-14, 14-20, 20+): " + ", ".join(f"{k}/{n}" for n, k in w))


if __name__ == "__main__":
    main()
