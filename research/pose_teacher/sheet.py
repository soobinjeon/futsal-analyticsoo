"""Look at the pose candidates: the same players' cut-outs with each model's skeleton.

    python research/pose_teacher/sheet.py OUT_JPG POSE_DIR RUN_DIR CAM T [N]

CAM: cam1 | cam2, T: seconds from the start of the window, N: players (default 8, spread from the smallest box to
the largest). One row per model (name on the left tile), one column per player (box height in px on top).
Points scored under 0.3 are hollow. Contains people: keep the picture out of the repo.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from futsal.detect import person as detect
from infer import MIN_CONF, video_of

BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
         (15, 19), (15, 17), (15, 18), (16, 22), (16, 20), (16, 21), (0, 5), (0, 6)]
LEFT = {1, 3, 5, 7, 9, 11, 13, 15, 17, 18, 19}
TW, TH = 256, 384


def tile(frame, box, kp):
    x1, y1, x2, y2 = box
    cx, cy, h = (x1 + x2) / 2, (y1 + y2) / 2, (y2 - y1) * 1.25
    s = TH / h
    M = np.array([[s, 0, TW / 2 - s * cx], [0, s, TH / 2 - s * cy]])
    im = cv2.warpAffine(frame, M, (TW, TH), flags=cv2.INTER_CUBIC)
    P = kp[:, :2] * s + M[:, 2]
    ok = np.isfinite(P).all(1)
    for i, j in BONES:
        if ok[i] and ok[j]:
            cv2.line(im, tuple(map(int, P[i])), tuple(map(int, P[j])), (0, 200, 255) if i in LEFT else (255, 160, 0), 1, cv2.LINE_AA)
    for i in range(len(P)):
        if ok[i]:
            c = (0, 255, 0) if i >= 17 else ((0, 200, 255) if i in LEFT else (255, 160, 0))
            cv2.circle(im, tuple(map(int, P[i])), 3, c, -1 if kp[i, 2] >= 0.3 else 1, cv2.LINE_AA)
    return im


def main():
    out, pose, run, cam, t = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], float(sys.argv[5])
    n = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    dets, meta = detect.load(str(run / f"det_{cam}.json"))
    files = sorted(pose.glob(f"{run.parent.name}_{run.name}_*_{cam}.npy"))
    frames = sorted({d.frame for d in dets})
    fi = min(frames, key=lambda f: abs(next(d.t for d in dets if d.frame == f) - meta["start"] - t))
    idx = [i for i, d in enumerate(dets) if d.frame == fi and d.conf >= MIN_CONF]
    idx = sorted(idx, key=lambda i: dets[i].h_px)
    idx = [idx[int(round(k))] for k in np.linspace(0, len(idx) - 1, min(n, len(idx)))]
    cap = cv2.VideoCapture(video_of(run, cam))
    if meta["start"] > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, meta["start"] * 1000)
    for _ in range(fi + 1):
        cap.grab()
    _, frame = cap.retrieve()
    rows = []
    for f in files:
        kp = np.load(f)
        tiles = [tile(frame, dets[i].box, kp[i]) for i in idx]
        cv2.putText(tiles[0], f.stem.split("_")[2], (4, TH - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        for im, i in zip(tiles, idx):
            cv2.putText(im, f"{dets[i].h_px:.0f}px", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        rows.append(np.hstack(tiles))
    cv2.imwrite(out, np.vstack(rows))
    print(out, f"{cam} frame {fi}, {len(idx)} players, models {[f.stem.split('_')[2] for f in files]}")


if __name__ == "__main__":
    main()
