"""Hard negatives for the multi-frame ball model: what a trained model takes for a ball on whole frames.

    python -m training.ball.seq.mine MODEL.pt VIDEO LABELS.npz CAM OUT_DIR [--every 6] [--low 0.15] [--val-from 2800]

crops.py cuts crops around the ball and around the old model's candidates, so the model has never seen most of the
picture (the stands, the fence, people far from the ball). Here the model runs on the whole picture of every
EVERY-th frame with a known ball place (LABELS.npz, research/ball3d/labels.py). There is one ball in play and the
labels say where: a peak of at least LOW anywhere else, not on an ignored or placed box, is a mistake, and a crop is
cut around each of the PER_FRAME strongest (same format as crops.py; the files are <cam>m_<train|val>_*.npy, so a
folder with both is read as one set by train.py).
A place of the picture where peaks stay (labels.py's rule: a 12 px cell with a peak in half of the frames of a
minute) is a ball lying there, a spare one: its peaks become "ignored" boxes instead of background.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from .crops import ROWS, SIZE, corner
from .model import load, peaks

PER_FRAME = 2
CELL, BLOCK_S, SHARE = 12, 60.0, 0.5


def main():
    a = sys.argv[1:]
    opt = {"--every": 6, "--low": 0.15, "--val-from": 2800.0, "--seed": 1}
    for k in list(opt):
        if k in a:
            i = a.index(k)
            opt[k], a = type(opt[k])(a[i + 1]), a[:i] + a[i + 2:]
    net, video, lab, cam, out = load(a[0]), a[1], dict(np.load(a[2])), a[3], Path(a[4])
    assert net.offsets == (-1, 0, 1), "mine.py runs a model of three neighbouring frames (the crops it writes are those)"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(opt["--seed"]))
    cap = cv2.VideoCapture(video)
    wh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame, box, kind = lab[cam + "_frame"], lab[cam + "_box"][:, :4], lab[cam + "_kind"]
    order = np.argsort(frame, kind="stable")
    frame, box, kind = frame[order], box[order], kind[order]
    known = lab[cam + "_known"]
    step = int(np.diff(known).min())
    t_of = dict(zip(lab[cam + "_frame"].tolist(), lab[cam + "_t"].tolist()))
    want = [f for f in known[::int(opt["--every"])].tolist() if f - step >= 0]
    need = {f + d for f in want for d in (-step, 0, step)}
    last = {f + step: f for f in want}
    xs, ys, ats, spots, seen, held, idx = [], [], [], [], [], {}, 0
    while idx <= max(last) and cap.grab():
        if idx in need:
            ok, img = cap.retrieve()
            if ok:
                held[idx] = img
        f = last.get(idx)
        three = [held.get(f + d) for d in (-step, 0, step)] if f is not None else [None]
        if all(im is not None for im in three):
            pic = torch.from_numpy(np.stack(three)).cuda()
            n, h, w, _ = pic.shape
            pic = pic.permute(0, 3, 1, 2).reshape(1, n * 3, h, w).float() / 255.0 - 0.5
            pic = torch.nn.functional.pad(pic, (0, (-w) % 8, 0, (-h) % 8), mode="replicate")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                found = peaks(net(pic.contiguous(memory_format=torch.channels_last))[:, :, :h, :w], low=opt["--low"])[0]
            lo, hi = np.searchsorted(frame, f), np.searchsorted(frame, f, side="right")
            B, K = box[lo:hi], kind[lo:hi]
            c = (found[:, :2] + found[:, 2:4]) / 2
            ok = np.ones(len(found), bool)
            for b, k in zip(B, K):
                if k == 0:
                    continue
                s = max(np.sqrt((b[2] - b[0]) * (b[3] - b[1])), 4.0)
                if k == 1:
                    ok &= np.linalg.norm(c - (b[:2] + b[2:]) / 2, axis=1) > 1.5 * s + 4
                else:
                    ok &= ~((c[:, 0] >= b[0] - 3) & (c[:, 0] <= b[2] + 3) & (c[:, 1] >= b[1] - 3) & (c[:, 1] <= b[3] + 3))
            t = t_of.get(f, 0.0)
            seen.append((t, [tuple(p) for p in (c[ok] // CELL).astype(int).tolist()]))
            for j in np.flatnonzero(ok)[:PER_FRAME]:                 # peaks come strongest first
                x0, y0 = corner(rng, c[j], wh)
                inside = (B[:, 2] > x0) & (B[:, 0] < x0 + SIZE) & (B[:, 3] > y0) & (B[:, 1] < y0 + SIZE)
                y = np.full((ROWS, 5), np.nan, np.float32)
                rows = np.flatnonzero(inside)[:ROWS - 4]
                y[:len(rows), :4] = B[rows] - [x0, y0, x0, y0]
                y[:len(rows), 4] = K[rows]
                xs.append(np.stack([im[y0:y0 + SIZE, x0:x0 + SIZE] for im in three]))
                ys.append(y)
                ats.append((f, x0, y0))
                spots.append((t, [(p, s) for p, s in zip(c[ok].tolist(), (found[ok, 2] - found[ok, 0]).tolist())
                                  if x0 <= p[0] < x0 + SIZE and y0 <= p[1] < y0 + SIZE]))
        for old in [q for q in held if q < idx - 2 * step]:
            del held[old]
        idx += 1
        if idx % 20000 == 0:
            print(f"   frame {idx} of {max(last)}: {len(xs)} crops", flush=True)
    frames_in, count = {}, {}
    for t, cells in seen:                                            # the places where peaks stay
        blk = int(t // BLOCK_S)
        frames_in[blk] = frames_in.get(blk, 0) + 1
        for cell in set(cells):
            count[(blk, *cell)] = count.get((blk, *cell), 0) + 1
    still = {k for k, n in count.items() if n >= SHARE * frames_in[k[0]] and frames_in[k[0]] >= 10}
    n_still = 0
    for i, (t, ps) in enumerate(spots):
        blk, free = int(t // BLOCK_S), int(np.flatnonzero(~np.isfinite(ys[i][:, 0]))[0])
        for (px, py), s in ps:
            cx, cy = int(px // CELL), int(py // CELL)
            if free < ROWS and any((blk, cx + dx, cy + dy) in still for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
                x0, y0, half = ats[i][1], ats[i][2], max(s, 8.0)
                ys[i][free] = (px - x0 - half, py - y0 - half, px - x0 + half, py - y0 + half, -1)
                free += 1
                n_still += 1
    val = np.array([t >= opt["--val-from"] for t, _ in spots], bool)
    for part, use in (("train", ~val), ("val", val)):
        j = np.flatnonzero(use)
        np.save(out / f"{cam}m_{part}_x.npy", np.stack([xs[i] for i in j]) if len(j) else np.zeros((0, 3, SIZE, SIZE, 3), np.uint8))
        np.save(out / f"{cam}m_{part}_y.npy", np.stack([ys[i] for i in j]) if len(j) else np.zeros((0, ROWS, 5), np.float32))
        np.save(out / f"{cam}m_{part}_at.npy", np.array([ats[i] for i in j], np.int32).reshape(-1, 3))
        print(f"   {part}: {len(j)} crops", flush=True)
    n_peaks = sum(len(c) for _, c in seen)
    print(f"{cam}: {len(seen)} frames, {n_peaks} peaks of {opt['--low']} or more away from the ball ({n_peaks / max(len(seen), 1):.2f} a frame), "
          f"{len(still)} still cells, {n_still} peaks marked as lying balls", flush=True)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
