"""Frames of a match's videos by camera and time, for the label pages (one decoder per camera, one reader at a time)."""
from __future__ import annotations

import threading

import cv2
import numpy as np

from futsal import paths


class Videos:
    def __init__(self, match: str, files: dict[str, str]):
        self.files = {c: str(paths.videos() / match / f) for c, f in files.items()}
        self.lock, self.caps = threading.Lock(), {}

    def read(self, cam: str, t: float) -> np.ndarray | None:
        with self.lock:
            cap = self.caps.get(cam) or self.caps.setdefault(cam, cv2.VideoCapture(self.files[cam]))
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, img = cap.read()
        return img if ok else None


def window(box, shape, wide: float, tall: tuple[float, float], min_half: float = 0.0) -> tuple[int, int, int, int]:
    """(x1, y1, x2, y2) of the picture around a box: `wide` box widths (at least min_half box heights) to each side
    of its centre, tall[0] / tall[1] box heights above / below it, kept inside the frame."""
    x1, y1, x2, y2 = map(float, box)
    h, w = y2 - y1, x2 - x1
    half, cx = max(wide * w, min_half * h), (x1 + x2) / 2
    return (int(max(cx - half, 0)), int(max(y1 - tall[0] * h, 0)), int(min(cx + half, shape[1])), int(min(y2 + tall[1] * h, shape[0])))
