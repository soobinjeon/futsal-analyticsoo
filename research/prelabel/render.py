"""Watch a pre-label: the clip's video with everything of the clip file drawn on it (docs/prelabel.md).

    python research/prelabel/render.py LABEL.npz OUT.mp4 [--cam cam1|cam2|both] [--start S] [--seconds N] [--no-masks]

Per person: the SAM 3 mask as a tint and the box in the tracklet's colour with the tracklet number (SAM 3 id, and
".n" after the n-th return from an absence of more than 3 s), the 23 joints (yellow dot: seen, red ring: hidden). A person
on the review list has a thick red box and letters for the reasons: M no SAM 3 person, D no detector box, R the two
cameras' foot rays apart, T in a track that goes with two people of the other camera. People off the court are
grey. --cam both puts camera 1 over camera 2 (each 1280 px wide). --start counts from the clip's start. The video
plays at the clip's own speed (10 frames a second). It shows people: keep it out of the repository.
"""
import argparse
import colorsys
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import CAMS, load  # noqa: E402

from futsal import paths  # noqa: E402

EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
         (12, 14), (14, 16), (15, 17), (15, 18), (15, 19), (16, 20), (16, 21), (16, 22)]
WHY = {1: "M", 2: "R", 4: "T", 8: "D"}
GREY, RED, BAR = (150, 150, 150), (40, 40, 255), 44


def colour(track: int) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb((track // 1000 * 0.618 + track % 1000 * 0.13) % 1.0, 0.75, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def draw(img: np.ndarray, d: dict, rows: np.ndarray, masks: bool) -> np.ndarray:
    if masks:
        tint = img.copy()
        for i in rows:
            m = d["mask"](i)
            if m is not None and d["court"][i]:
                x1, y1, x2, y2 = d["mbox"][i]
                tint[y1:y2, x1:x2][m] = colour(int(d["track"][i]))
        img = cv2.addWeighted(tint, 0.35, img, 0.65, 0)
    for i in rows:
        x1, y1, x2, y2 = map(int, d["box"][i])
        on, track, look = bool(d["court"][i]), int(d["track"][i]), int(d["look"][i])
        c = GREY if not on else colour(track) if track >= 0 else (255, 255, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), RED if look else c, 3 if look else 1)
        if not on:
            continue
        name = (f"{track // 1000}" + (f".{track % 1000}" if track % 1000 else "")) if track >= 0 else "-"
        name += " " + "".join(t for bit, t in WHY.items() if look & bit) if look else ""
        cv2.putText(img, name, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, name, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED if look else (255, 255, 255), 1, cv2.LINE_AA)
        kp, vis = d["kp"][i], d["vis"][i]
        if not np.isfinite(kp[:, 0]).all():
            continue
        p = kp[:, :2].astype(int)
        for a, b in EDGES:
            cv2.line(img, tuple(p[a]), tuple(p[b]), (255, 255, 255), 1, cv2.LINE_AA)
        for j in range(23):
            if vis[j] == 0:
                cv2.circle(img, tuple(p[j]), 4, RED, 1, cv2.LINE_AA)
            else:
                cv2.circle(img, tuple(p[j]), 2, (0, 255, 255), -1, cv2.LINE_AA)
    return img


def frames(meta: dict, d: dict, cam: str, t_from: float, t_to: float, masks: bool):
    """(time, picture) of every labelled frame of one camera in [t_from, t_to]."""
    by = {}
    for i in np.argsort(d["frame"], kind="stable"):
        by.setdefault(int(d["frame"][i]), []).append(i)
    first = min(by)
    cap = cv2.VideoCapture(str(paths.videos() / meta["match"] / meta["videos"][cam]))
    cap.set(cv2.CAP_PROP_POS_MSEC, float(d["t"][by[first][0]]) * 1000)      # frame numbers count from here
    n, last = first, max(by)
    while n <= last and cap.grab():
        if n in by:
            t = float(d["t"][by[n][0]])
            if t > t_to:
                break
            if t >= t_from:
                ok, img = cap.retrieve()
                if not ok:
                    break
                img = draw(img, d, np.array(by[n]), masks)
                rows = np.array(by[n])
                text = (f"{meta['match']} {cam}  {int(t // 60)}:{t % 60:04.1f}   on the court {int(d['court'][rows].sum())}   "
                        f"to look at {int((d['look'][rows] > 0).sum())}   red = to look at: M no SAM 3, D no detector box, R rays, T track")
                img = cv2.copyMakeBorder(img, BAR, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))     # a bar above the picture
                cv2.putText(img, text, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
                yield t, img
        n += 1
    cap.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("label")
    ap.add_argument("out")
    ap.add_argument("--cam", default="cam1", choices=[*CAMS, "both"])
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=1e9)
    ap.add_argument("--no-masks", action="store_true")
    a = ap.parse_args()
    import imageio_ffmpeg
    meta, cams = load(Path(a.label))
    t0 = meta["window_cam1_s"][0] + a.start
    use = CAMS if a.cam == "both" else (a.cam,)
    gens = [frames(meta, cams[c], c, t0, t0 + a.seconds, not a.no_masks) for c in use]
    enc, n = None, 0
    for parts in zip(*gens):
        pics = [p for _, p in parts]
        if len(pics) == 2:
            pics = [cv2.resize(p, (1280, 750), interpolation=cv2.INTER_AREA) for p in pics]
        img = np.vstack(pics)
        if enc is None:
            enc = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                    "-s", f"{img.shape[1]}x{img.shape[0]}", "-r", str(meta["rate_hz"]), "-i", "-", "-c:v", "libx264",
                                    "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
        enc.stdin.write(img.tobytes())
        n += 1
    if enc is None:
        raise SystemExit("no frames in that stretch")
    enc.stdin.close()
    assert enc.wait() == 0, "ffmpeg failed"
    print(f"{a.out}: {n} frames, {n / meta['rate_hz']:.0f} s ({a.cam})")


if __name__ == "__main__":
    main()
