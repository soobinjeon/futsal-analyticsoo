"""BEV review (docs/bev-review.md): both cameras warped onto the court plane at one moment, court lines on top.

    python research/bev_review/topdown.py OUT_JPG T_SECONDS [MATCH [RUN_DIR]]   (the picture shows people: keep it local)

Uses the start-aligned copies (<name>_sync.mp4: the same t in both videos). With RUN_DIR, that moment's foot points
(conf >= 0.5) are drawn on the blend and a 2x copy is written as OUT_JPG with _zoom.

Panels: cam1 alone, cam2 alone, both blended (cam1 red-ish, cam2 cyan-ish), each with the model court lines in
white, cam1 foot points red / cam2's cyan (raw, before alignment). Pixels a camera does not see stay black.
"""
import sys

import cv2
import numpy as np

from futsal import paths
from futsal.detect import person as detect
from futsal.geometry.court import Court
from futsal.geometry.homography import calibration_at
from futsal.pipeline.match import load_team_calibration

court = Court()
PPM = 25                       # canvas pixels per metre
M = 3.0                        # margin around the court, m
out_path, T = sys.argv[1], float(sys.argv[2])
match = sys.argv[3] if len(sys.argv) > 3 else "1103"
vids = sorted(str(p) for p in (paths.videos() / match).glob("*_sync.mp4"))
W, H = int((court.length + 2 * M) * PPM), int((court.width + 2 * M) * PPM)
xs = (np.arange(W) + 0.5) / PPM - M
ys = court.width + M - (np.arange(H) + 0.5) / PPM          # y up
gx, gy = np.meshgrid(xs, ys)
grid = np.stack([gx.ravel(), gy.ravel()], 1)


def to_canvas(xy):
    return np.stack([(xy[:, 0] + M) * PPM, (court.width + M - xy[:, 1]) * PPM], 1)


def frame(path, t):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, img = cap.read()
    if not ok:
        raise SystemExit(f"no frame at {t} s in {path}")
    return img


warps, masks = [], []
for i, v in enumerate(vids):
    cal = calibration_at(load_team_calibration(i + 1, v, log=lambda m: None), T)
    img = frame(v, T)
    uv = cal.to_image(grid).reshape(H, W, 2).astype(np.float32)
    # the far half's inverse can wrap behind the camera: keep only grid points that map back onto themselves
    back = cal.to_pitch(uv.reshape(-1, 2)).reshape(H, W, 2)
    ok = (np.linalg.norm(back - grid.reshape(H, W, 2), axis=2) < 0.05)
    ok &= (uv[..., 0] >= 0) & (uv[..., 0] < img.shape[1]) & (uv[..., 1] >= 0) & (uv[..., 1] < img.shape[0])
    wimg = cv2.remap(img, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    wimg[~ok] = 0
    warps.append(wimg)
    masks.append(ok)


def lines(img):
    for poly in court.markings():
        pts = to_canvas(np.asarray(poly, float)).round().astype(np.int32)
        cv2.polylines(img, [pts], False, (255, 255, 255), 1, cv2.LINE_AA)
    return img


a, b = warps
blend = np.zeros_like(a)
both = masks[0] & masks[1]
blend[masks[0] & ~both] = a[masks[0] & ~both]
blend[masks[1] & ~both] = b[masks[1] & ~both]
ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
blend[both] = np.stack([gb, gb, ga], 2)[both]               # B,G from cam2 (cyan), R from cam1 (red)
panels = [lines(a.copy()), lines(b.copy()), lines(blend)]
if len(sys.argv) > 4:                                       # a run folder: draw that moment's foot points
    run = sys.argv[4]
    feet = {}
    for i, n in enumerate(("cam1", "cam2")):
        dets, _ = detect.load(f"{run}/det_{n}.json")
        cal = calibration_at(load_team_calibration(i + 1, vids[i], log=lambda m: None), T)
        uv = np.array([[d.u, d.v] for d in dets if abs(d.t - T) < 0.051 and d.conf >= 0.5])
        feet[n] = cal.to_pitch(uv)
    for p_ in panels[2:]:
        for n, col in (("cam1", (0, 0, 255)), ("cam2", (255, 255, 0))):
            for x, y in to_canvas(feet[n]).round().astype(int):
                cv2.circle(p_, (int(x), int(y)), 5, col, 2, cv2.LINE_AA)
    big = cv2.resize(panels[2], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(out_path.replace(".jpg", "_zoom.jpg"), big, [cv2.IMWRITE_JPEG_QUALITY, 90])
for p, name in zip(panels, ("cam1", "cam2", "cam1 red / cam2 cyan")):
    cv2.putText(p, f"{name}  t={T:.0f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
cv2.imwrite(out_path, np.concatenate(panels, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
print(out_path, f"{W}x{3 * H}")
