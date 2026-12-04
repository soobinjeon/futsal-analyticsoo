"""Ball candidates on a whole video: every `stride`-th frame through the ball model, every box at conf >= 0.1.

    python -m futsal.ball.detect video.mp4 out.csv [offset_s] [stride] [imgsz] [model]

CSV columns t, x1, y1, x2, y2, conf; a frame without boxes is one row with empty box fields (keeps the time axis).
t = offset_s + i * stride / fps for result i (futsal.ball.run re-times it with each frame's own timestamp).
"""
from __future__ import annotations

import csv
import sys

import cv2


def detect_video(video: str, out_csv: str, offset_s: float = 0.0, stride: int = 1, imgsz: int = 1280,
                 weights: str = "ball", device=0, conf: float = 0.1, log=print) -> dict:
    from ultralytics import YOLO

    from futsal import models
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    model = YOLO(models.resolve(weights))
    n_frames = n_det = 0
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "x1", "y1", "x2", "y2", "conf"])
        for i, r in enumerate(model.predict(source=video, stream=True, imgsz=imgsz, device=device, conf=conf,
                                            vid_stride=stride, verbose=False)):
            t = round(offset_s + i * stride / fps, 4)
            n_frames += 1
            if len(r.boxes) == 0:
                w.writerow([t, "", "", "", "", ""])
                continue
            for b in r.boxes:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                w.writerow([t, round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1), round(float(b.conf[0]), 3)])
                n_det += 1
            if n_frames % 300 == 0:
                f.flush()
    log(f"frames={n_frames}, boxes={n_det}, fps={fps:.3f}, stride={stride}")
    return {"frames": n_frames, "boxes": n_det, "fps": fps, "stride": stride}


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if len(a) < 2:
        raise SystemExit(__doc__)
    detect_video(a[0], a[1], float(a[2]) if len(a) > 2 else 0.0, int(a[3]) if len(a) > 3 else 1,
                 int(a[4]) if len(a) > 4 else 1280, a[5] if len(a) > 5 else "ball")


if __name__ == "__main__":
    main()
