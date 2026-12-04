"""BEV review (docs/bev-review.md): crops of players seen by both cameras at one moment, each camera's picture zoomed around the feet:
  box (green), box bottom centre = the pipeline's foot point (red),
  the other camera's foot point projected into this picture (cyan), the midpoint of the two (yellow).

    python research/bev_review/foot_crops.py OUT_JPG RUN_DIR T_SECONDS [N]    (the picture shows people: keep it local)
"""
import sys

import cv2
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from measure import load_window, pairs  # noqa: E402
from futsal.geometry.homography import calibration_at  # noqa: E402

out, run, T = sys.argv[1], sys.argv[2], float(sys.argv[3])
N = int(sys.argv[4]) if len(sys.argv) > 4 else 4
s, start, cams = load_window(__import__("pathlib").Path(run))
a, b = cams["cam1"], cams["cam2"]
pr = pairs(a, b)
k = int(round((T - start) * 10))
pr = pr[a.k[pr[:, 0]] == k]
vids = list(s["inputs"]["videos"].values())


def frame(path, t):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    return cap.read()[1]


imgs = {n: frame(v, float(c.t[pr[0, i]])) for i, (n, v, c) in enumerate(zip(("cam1", "cam2"), vids, (a, b)))}
rows = []
order = np.argsort(-np.minimum(a.h[pr[:, 0]], b.h[pr[:, 1]]))[:N]          # the biggest players first
for ia, ib in pr[order]:
    tiles = []
    for me, other, i, j, n in ((a, b, ia, ib, "cam1"), (b, a, ib, ia, "cam2")):
        cal = calibration_at(me.cal, float(me.t[i]))
        mine = me.foot[i]
        theirs = cal.to_image(other.xy_raw[j:j + 1])[0]
        mid = cal.to_image(((me.xy_raw[i] + other.xy_raw[j]) / 2)[None])[0]
        x1, y1, x2, y2 = me.xyxy[i]
        h = y2 - y1
        cx, cy = (x1 + x2) / 2, y2
        half = max(12, 0.35 * h)
        X0, Y0 = int(cx - half), int(cy - 1.4 * half)
        X1, Y1 = int(cx + half), int(cy + 0.6 * half)
        crop = imgs[n][max(Y0, 0):Y1, max(X0, 0):X1].copy()
        z = 240 / crop.shape[0]
        crop = cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
        P = lambda p: (int(round((p[0] - max(X0, 0)) * z)), int(round((p[1] - max(Y0, 0)) * z)))
        cv2.rectangle(crop, P((x1, y1)), P((x2, y2)), (0, 255, 0), 1)
        for p, col in ((theirs, (255, 255, 0)), (mid, (0, 255, 255)), (mine, (0, 0, 255))):
            cv2.circle(crop, P(p), 5, col, -1)
        dv = theirs[1] - mine[1]
        cv2.putText(crop, f"{n} h={h:.0f}px  other {dv:+.1f}px", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(cv2.copyMakeBorder(crop, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(40, 40, 40)))
    hmax = max(t.shape[0] for t in tiles)
    rows.append(np.concatenate([cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles], 1))
wmax = max(r.shape[1] for r in rows)
cv2.imwrite(out, np.concatenate([cv2.copyMakeBorder(r, 0, 0, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT) for r in rows], 0))
print(out)
