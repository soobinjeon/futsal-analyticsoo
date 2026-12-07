"""The multi-frame ball model on a video: candidates in the file format of futsal.ball.detect.

    python -m training.ball.seq.detect MODEL.pt VIDEO OUT.csv [--stride 0] [--low 0.05] [--from S --to S --pts PTS.npy]

One result for every STRIDE-th frame (0: about 30 a second, as futsal.ball.run.stride_for), result i being the
video's frame i * STRIDE as there; the model sees that frame with the ones at its offsets (model.py: STRIDE before
and after, unless it was trained with others; the first and the last results lack a neighbour and are empty). Columns t, x1, y1, x2, y2, conf; a frame without
a peak of LOW or more is one row without a box, so research/ball3d/game.py reads the file as it reads the old
model's. With --from / --to (seconds on the video's clock, PTS.npy from futsal.ball.run.frame_times) the frames
outside are written empty without being looked at.
"""
import csv
import sys

import cv2
import numpy as np
import torch

from .model import load, peaks


def main():
    a = sys.argv[1:]
    opt = {"--stride": 0, "--low": 0.05, "--from": None, "--to": None, "--pts": None}
    for k in list(opt):
        if k in a:
            i = a.index(k)
            opt[k], a = a[i + 1], a[:i] + a[i + 2:]
    net, video, out = load(a[0]), a[1], a[2]
    cap = cv2.VideoCapture(video)
    fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = int(opt["--stride"]) or max(int(round(fps / 30.0)), 1)
    low = float(opt["--low"])
    reach = max(abs(d) for d in net.offsets) * stride                # video frames to the furthest frame the model sees
    first, last = 0, total
    if opt["--from"] is not None:
        pts = np.load(opt["--pts"])
        first, last = int(np.searchsorted(pts, float(opt["--from"]))), int(np.searchsorted(pts, float(opt["--to"])))
    held, idx, n_res, n_box = {}, 0, 0, 0
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "x1", "y1", "x2", "y2", "conf"])

        def write(i: int, boxes) -> None:
            t = round(i * stride / fps, 4)
            if not len(boxes):
                w.writerow([t, "", "", "", "", ""])
            for b in boxes:
                w.writerow([t, *(round(float(v), 1) for v in b[:4]), round(float(b[4]), 3)])
        while cap.grab():
            if first - reach <= idx <= last + reach and idx % stride == 0:
                ok, img = cap.retrieve()
                if ok:
                    held[idx] = img
            mid = idx - reach                                        # the result whose last frame this one is
            if mid >= 0 and mid % stride == 0:
                boxes = []
                three = [held.get(mid + d * stride) for d in net.offsets]
                if first <= mid < last and all(im is not None for im in three):
                    pic = torch.from_numpy(np.stack(three)).cuda()
                    n, h, wd, _ = pic.shape
                    pic = pic.permute(0, 3, 1, 2).reshape(1, n * 3, h, wd).float() / 255.0 - 0.5
                    pic = torch.nn.functional.pad(pic, (0, (-wd) % 8, 0, (-h) % 8), mode="replicate")
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        boxes = peaks(net(pic.contiguous(memory_format=torch.channels_last))[:, :, :h, :wd], low=low)[0]
                    n_box += len(boxes)
                write(mid // stride, boxes)
                n_res += 1
                held.pop(mid - reach, None)
                if n_res % 5000 == 0:
                    print(f"   {n_res} results, {n_box} boxes", flush=True)
            idx += 1
        for mid in range(max(idx - reach, 0), idx):                  # the last results have no later frame
            if mid >= 0 and mid % stride == 0:
                write(mid // stride, [])
                n_res += 1
    print(f"{video}: {idx} frames, stride {stride}, {n_res} results, {n_box} boxes of {low} or more -> {out}", flush=True)


if __name__ == "__main__":
    main()
