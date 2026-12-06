"""The chain's rows that are the game's ball by its colour, for a recording whose ball has a clear one.

    python research/ball3d/colour.py VIDEO1 VIDEO2 PTS1.npy PTS2.npy CHAIN.npz OUT.npz --hue LO HI

CHAIN.npz is game.py's; OUT.npz is the same file with fewer rows, for labels.py. --hue is the ball's hue range in
OpenCV's HSV (0 - 180: a yellow ball is 20 - 36).

Why: two cameras agree on anything that both see at one place. A white shoe on the floor is at one place and 0.1 m
up, as a ball is. Where the model knows the ball well it does not matter (11/3: the chain's boxes are the ball in
99 %). On 12/1 (a yellow ball at night, a model taught on white ones) the ball has 0.1 - 0.4 and white shoes have as
much: of the chain's rows during the game 56 % had a yellow box, and of the others four in five were shoes (by eye,
48 rows of each). Labels made of that teach shoes.

A row is of the ball's colour when in either camera's box COLOURED of the pixels or more have a hue in the range, a
saturation of SAT and a value of VAL or more (the other camera then has the same thing at the same place). Only
those rows are kept. Row by row and not stretch by stretch: at a low threshold (game.py --low 0.1, which this
filter makes usable: five times the rows of the ball) the chain's stretches are long and go from the ball to a foot
and back. A kept row still "follows the row before" when both were in one stretch, so labels.py fills the short
gaps that a blurred ball leaves. OUT.npz has "colour" besides: the larger of the two cameras' shares, per row.

What it lets through (12/1, the chain at 0.1, 48 rows by eye): two or three rows where one camera's box is the ball
and the other's a shoe beside it. With COLOURED at 0.15 the rows between 0.15 and 0.25 (a tenth of all) had a
yellow-green bib or a shoe in one row of five; that is why it is 0.25. Asking for the colour in both cameras would
leave a third of the rows: cam1's picture is so bright that its ball is pale.

Frames are read in order from the start of each video (seeking is not exact on these recordings), so a whole
recording takes as long as reading it once (the two videos side by side: about 20 minutes for 2 h 20 min).
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

COLOURED, SAT, VAL = 0.25, 90, 110


def coloured(crop: np.ndarray, hue: tuple) -> float:
    """The share of a BGR crop's pixels that have the ball's colour."""
    if crop.size == 0:
        return 0.0
    h = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return float(((h[..., 0] >= hue[0]) & (h[..., 0] <= hue[1]) & (h[..., 1] >= SAT) & (h[..., 2] >= VAL)).mean())


def shares(video: str, frames: np.ndarray, boxes: np.ndarray, hue: tuple) -> np.ndarray:
    """coloured() of the box of every row in its frame of the video (frame numbers as the video is read)."""
    out = np.zeros(len(frames))
    want = {}
    for i, f in enumerate(frames):
        want.setdefault(int(f), []).append(i)
    cap, idx, last = cv2.VideoCapture(video), 0, int(frames.max()) if len(frames) else -1
    while idx <= last and cap.grab():
        if idx in want:
            frame = cap.retrieve()[1]
            for i in want[idx]:
                x1, y1, x2, y2 = (int(round(v)) for v in boxes[i][:4])
                out[i] = coloured(frame[max(y1, 0):y2 + 1, max(x1, 0):x2 + 1], hue)
        idx += 1
    cap.release()
    return out


def keep(is_ball: np.ndarray, linked: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the rows kept (n,) bool, "follows the row before" for the kept rows). linked[i]: row i follows row i - 1."""
    stretch = np.cumsum(~np.asarray(linked, bool))
    k = np.asarray(is_ball, bool)
    s = stretch[k]
    return k, np.r_[False, s[1:] == s[:-1]] if len(s) else np.zeros(0, bool)


def main():
    a = sys.argv[1:]
    i = a.index("--hue")
    hue, a = (float(a[i + 1]), float(a[i + 2])), a[:i] + a[i + 3:]
    videos, pts, c, out = a[0:2], [np.load(p) for p in a[2:4]], dict(np.load(a[4])), a[5]
    t, shift = c["t"], float(c["shift"])
    f1 = np.array([int(np.argmin(np.abs(pts[0] - x))) for x in t + shift], int)
    with ThreadPoolExecutor(2) as pool:                                   # the two videos are read side by side
        one = pool.submit(shares, videos[0], f1, c["box1"], hue)
        two = pool.submit(shares, videos[1], c["frame"].astype(int), c["box2"], hue)
        got = np.maximum(one.result(), two.result())
    k, linked = keep(got >= COLOURED, c["linked"])
    print(f"{len(t)} rows in {int((~c['linked'].astype(bool)).sum())} stretches; a box of the ball's colour (hue {hue[0]:.0f} - {hue[1]:.0f}) "
          f"in {k.sum()} rows ({k.mean() if len(k) else 0:.0%}), kept; {int(linked.sum())} of them follow the row before")
    for name in ("t", "frame", "xyz", "box1", "box2", "miss"):
        c[name] = c[name][k]
    c["linked"], c["colour"] = linked, got[k]
    np.savez_compressed(out, **c)
    print("->", out)


if __name__ == "__main__":
    main()
