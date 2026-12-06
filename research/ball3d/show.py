"""A video to look at the ball's path: both cameras' pictures with the ball marked, and the path on the court.

    python research/ball3d/show.py VIDEO1 VIDEO2 PTS1.npy PTS2.npy PATH.npz OUT.mp4 FROM_S TO_S [--tracks TRACKS.json]
                                   [--states STATES.npz]

PATH.npz is path.py's, PTS the time of every frame of each video (futsal.ball.run), FROM_S..TO_S seconds on
cam2's clock. One output frame per frame of cam2.
  top      cam1 and cam2. A ring round each camera's own box of the ball, in the colour of where the frame's place
           comes from (MARKS), white where the camera has a box that the path does not use in this frame.
  bottom   the court from above: the ball (white, ringed in that colour; a second ring that grows with its height),
           its last TRAIL_S seconds, a grey ring at the last place while it has none, and with --tracks the players
           of research/inview/game.py (their clock is cam1's). To the right the ball of each camera ZOOM times as
           large. With --states (states.py's file) the frame's state is written under the place, and a touch
           stays TOUCH_S seconds on the map as a white ring with the player's number.
The video shows people: OUT.mp4 belongs outside the repository. It is written with ffmpeg (H.264) where the
imageio_ffmpeg package is there, by OpenCV (mp4v, several times the size) where not.
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from futsal.geometry.court import Court  # noqa: E402
from futsal.viz.trackview import color_of, court_canvas  # noqa: E402

PANEL = (960, 540)
MAP_W, MAP_H, TRAIL_S, ZOOM, CUT, TOUCH_S = 1180, 600, 1.5, 4, 30, 0.7
MARKS = {"both": ("both cameras", (0, 220, 0)), "followed": ("one camera, followed from the chain", (0, 220, 255)),
         "tracklet": ("one camera, joined on its own", (0, 140, 255)), "arc": ("on the arc of a flight", (255, 220, 0)),
         "between": ("not seen for 0.3 s or less: straight between", (200, 200, 120)),
         "flying": ("seen, in the air: no place", (255, 0, 255)), "island": ("seen, taken out (no ball gets there)", (0, 0, 255)),
         "unused": ("a box the path does not use", (255, 255, 255))}
KIND = {0: "both", 1: "followed", 2: "followed", 3: "flying", 4: "flying", 5: "tracklet", 6: "tracklet", 7: "arc", 8: "arc", 9: "island", 10: "between"}


def mark(how: int, cam: int) -> str:
    """The name in MARKS of camera cam's (0, 1) box in a frame whose place comes from `how` (path.py's)."""
    if how in (0, 7, 8, 9):
        return KIND[how]
    if how == 10:                                                        # the place is not from a box
        return "unused"
    return KIND[how] if (how - 1) % 2 == cam else "unused"


def frame_of(pts: np.ndarray, t: float, within: float = np.inf) -> int | None:
    """The index of the time in pts (rising) nearest to t, None if it is further than `within` from t."""
    k = int(np.clip(np.searchsorted(pts, t), 1, len(pts) - 1))
    k = k - 1 if abs(pts[k - 1] - t) < abs(pts[k] - t) else k
    return k if abs(pts[k] - t) <= within else None


class Reader:
    """A video's frames by number, in order (seeking is not exact on these recordings)."""

    def __init__(self, path: str):
        self.cap, self.at, self.img = cv2.VideoCapture(path), -1, None

    def frame(self, k: int):
        while self.at < k - 1 and self.cap.grab():
            self.at += 1
        while self.at < k:
            ok, img = self.cap.read()
            if not ok:
                break
            self.at, self.img = self.at + 1, img
        return self.img


class Writer:
    """An mp4 of BGR pictures: H.264 through imageio_ffmpeg's ffmpeg if the package is there, else OpenCV's mp4v."""

    def __init__(self, path: str, fps: float, size: tuple[int, int]):
        self.pipe = self.cv = None
        try:
            import imageio_ffmpeg
            cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
                   "-r", f"{fps:.4f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", path]
            self.pipe = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        except ImportError:
            self.cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, img: np.ndarray):
        self.pipe.stdin.write(img.tobytes()) if self.pipe else self.cv.write(img)

    def close(self):
        if self.pipe:
            self.pipe.stdin.close()
            if self.pipe.wait():
                raise RuntimeError("ffmpeg failed")
        else:
            self.cv.release()


def text(img: np.ndarray, s: str, at: tuple[int, int], size: float = 0.6, colour=(255, 255, 255), bold: int = 1):
    cv2.putText(img, s, at, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), bold + 3, cv2.LINE_AA)
    cv2.putText(img, s, at, cv2.FONT_HERSHEY_SIMPLEX, size, colour, bold, cv2.LINE_AA)


def panel(img: np.ndarray, box: np.ndarray, name: str | None, title: str) -> tuple[np.ndarray, np.ndarray]:
    """The camera's picture with a ring round the box, and the box's surroundings ZOOM times as large (black
    without a box)."""
    s = PANEL[0] / img.shape[1]
    out = cv2.resize(img, PANEL, interpolation=cv2.INTER_AREA)
    big = np.zeros((2 * CUT * ZOOM, 2 * CUT * ZOOM, 3), np.uint8)
    if name:
        colour = MARKS[name][1]
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        cv2.circle(out, (int(cx * s), int(cy * s)), 16, colour, 2, cv2.LINE_AA)
        x0, y0 = int(np.clip(cx - CUT, 0, img.shape[1] - 2 * CUT)), int(np.clip(cy - CUT, 0, img.shape[0] - 2 * CUT))
        big = cv2.resize(img[y0:y0 + 2 * CUT, x0:x0 + 2 * CUT], None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(big, (int((box[0] - x0) * ZOOM) - 2, int((box[1] - y0) * ZOOM) - 2), (int((box[2] - x0) * ZOOM) + 2, int((box[3] - y0) * ZOOM) + 2), colour, 1)
        cv2.rectangle(big, (0, 0), (big.shape[1] - 1, big.shape[0] - 1), colour, 2)
    text(out, title, (10, 26), 0.7)
    text(big, title, (8, 22))
    return out, big


def main():
    a = sys.argv[1:]
    tracks = st = None
    if "--tracks" in a:
        i = a.index("--tracks")
        tracks, a = json.loads(Path(a[i + 1]).read_text(encoding="utf-8")), a[:i] + a[i + 2:]
    if "--states" in a:
        i = a.index("--states")
        st, a = dict(np.load(a[i + 1])), a[:i] + a[i + 2:]
        st_row, st_names = {int(f): n for n, f in enumerate(st["frame"])}, [str(x) for x in st["names"]]
    videos, pts, path, out, t0, t1 = a[0:2], [np.load(p) for p in a[2:4]], dict(np.load(a[4])), a[5], float(a[6]), float(a[7])
    shift = float(path["shift"])
    court = Court(40.0, 20.0)
    base, P = court_canvas(court, MAP_W, MAP_H)
    people = None
    if tracks:
        people = np.array([[[np.nan if v is None else v for v in p[k]] for k in ("x", "y")] for p in tracks["players"]], float).transpose(2, 0, 1)
        ids = [p["id"] for p in tracks["players"]]
    k0, k1 = frame_of(pts[1], t0), frame_of(pts[1], t1)
    readers = [Reader(v) for v in videos]
    fps = (k1 - k0) / (pts[1][k1] - pts[1][k0])
    vw = Writer(out, fps, (PANEL[0] * 2, PANEL[1] + MAP_H))
    trail, last = [], None                                                      # (t, xy, name); the last place and its time
    for k in range(k0, k1):
        t = float(pts[1][k])
        i = frame_of(path["t"], t, 0.005)
        how = int(path["how"][i]) if i is not None else -1
        tops, bigs = [], []
        for cam, k_cam in ((0, frame_of(pts[0], t + shift)), (1, k)):
            img = readers[cam].frame(k_cam)
            if img is None:
                img = np.zeros((1080, 1920, 3), np.uint8)
            box = path["box1" if cam == 0 else "box2"][i] if i is not None else np.full(5, np.nan)
            top, big = panel(img, box, mark(how, cam) if np.isfinite(box[0]) else None, f"cam{cam + 1}")
            tops.append(top)
            bigs.append(big)
        low = np.zeros((MAP_H, PANEL[0] * 2, 3), np.uint8)
        m = base.copy()
        if people is not None:
            j = int(round((t + shift - tracks.get("start", 0.0)) * tracks["fps"]))
            if 0 <= j < len(people):
                for q, xy in zip(ids, people[j]):
                    if np.isfinite(xy[0]):
                        (x, y), = P(xy)
                        cv2.circle(m, (int(x), int(y)), 9, color_of(q), -1, cv2.LINE_AA)
                        cv2.putText(m, str(q), (int(x) + 10, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        X = path["xyz"][i] if i is not None else np.full(3, np.nan)
        if np.isfinite(X[0]):
            trail.append((t, X[:2].copy(), KIND[how]))
        trail = [p for p in trail if t - p[0] <= TRAIL_S]
        for (ta, a_, _), (tb, b_, name) in zip(trail[:-1], trail[1:]):
            if tb - ta < 0.2:
                (xa, ya), (xb, yb) = P(a_)[0], P(b_)[0]
                cv2.line(m, (int(xa), int(ya)), (int(xb), int(yb)), MARKS[name][1], 2, cv2.LINE_AA)
        if np.isfinite(X[0]):
            (x, y), last = P(X[:2])[0], (t, X[:2].copy())
            colour = MARKS[KIND[how]][1]
            if X[2] >= 0.3:
                cv2.circle(m, (int(x), int(y)), int(12 + 12 * X[2]), colour, 1, cv2.LINE_AA)
            cv2.circle(m, (int(x), int(y)), 8, colour, -1, cv2.LINE_AA)
            cv2.circle(m, (int(x), int(y)), 5, (255, 255, 255), -1, cv2.LINE_AA)
        elif last is not None:
            (x, y), = P(last[1])
            cv2.circle(m, (int(x), int(y)), 8, (170, 170, 170), 2, cv2.LINE_AA)
            text(m, f"{t - last[0]:.1f} s", (int(x) + 12, int(y) + 5), 0.5, (200, 200, 200))
        if st is not None:
            for j in np.flatnonzero((st["touch_t"] <= t) & (st["touch_t"] > t - TOUCH_S)):
                (x, y), = P(st["touch_xy"][j])
                cv2.circle(m, (int(x), int(y)), 16, (255, 255, 255), 2, cv2.LINE_AA)
                text(m, f"touch {int(st['touch_who'][j])}" if st["touch_who"][j] >= 0 else "kink", (int(x) + 20, int(y) + 22), 0.5)
        low[:, :MAP_W] = m
        x0 = MAP_W + 20
        text(low, f"t {t:7.2f} s", (x0, 40), 0.9, bold=2)
        state = "the ball is not seen" if how < 0 else MARKS[KIND[how]][0]
        text(low, state, (x0, 80), 0.7, MARKS[KIND[how]][1] if how >= 0 else (160, 160, 160), 2)
        if np.isfinite(X[0]):
            text(low, f"place ({X[0]:.1f}, {X[1]:.1f}) m, height {X[2]:.2f} m", (x0, 115))
        if st is not None and k in st_row:
            n = st_row[k]
            text(low, st_names[st["state"][n]] + (f" {int(st['who'][n])}" if st["who"][n] >= 0 else ""), (x0, 150), 0.7, (255, 255, 255), 2)
        for n, (words, colour) in enumerate(MARKS.values()):
            cv2.circle(low, (x0 + 8, 190 + 34 * n), 8, colour, -1, cv2.LINE_AA)
            text(low, words, (x0 + 28, 196 + 34 * n), 0.55, (220, 220, 220))
        text(low, "second ring round the ball on the map: off the floor", (x0, 190 + 34 * len(MARKS) + 10), 0.5, (160, 160, 160))
        text(low, "grey ring: the last place, and how long ago", (x0, 190 + 34 * len(MARKS) + 34), 0.5, (160, 160, 160))
        for n, big in enumerate(bigs):
            y0, x1 = 30 + n * (big.shape[0] + 30), low.shape[1] - 20
            low[y0:y0 + big.shape[0], x1 - big.shape[1]:x1] = big
        vw.write(np.vstack([np.hstack(tops), low]))
        if (k - k0) % 600 == 0:
            print(f"{k - k0} of {k1 - k0} frames", flush=True)
    vw.close()
    print("->", out)


if __name__ == "__main__":
    main()
