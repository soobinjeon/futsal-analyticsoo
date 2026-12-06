"""Pose teacher candidates compared without ground truth: do the two cameras agree on where a joint is in 3D?

    python research/pose_teacher/compare.py POSE_DIR RUN_DIR [RUN_DIR ...]      (POSE_DIR of infer.py)

A pixel of a fixed camera is a ray from the camera centre C through the floor point the calibration gives for it
(to_pitch). For a player both cameras see (research/bev_review/measure.pairs), the two rays of one joint should meet:
their closest distance is the error of the keypoints (and of the calibration, the same for every model), and the
meeting point's height says whether it is the joint at all (an ankle near 0.1 m, a hip near 0.9 m).

C is not in the calibration files (two homographies per camera): it is taken from the near-half homography (square
pixels, principal point at the frame centre) and not fitted to the rays: such a fit has a wrong best answer (cameras
on the floor, or far away, make every pair of rays meet). Whether C is right shows in the heights. Per window and
model it prints
  rays   median closest distance of the two rays, per joint group (cm) and the share of joints scored >= MIN_SCORE
  z      median height of the meeting point (m)
  limbs  median and spread (IQR / median) of the 3D shin and thigh lengths
  ground median gap between the cameras' ground points of the player (m): the box bottom on the floor (today),
         the ankles' rays cut at ankle height, the six foot points' rays cut at foot height (what a single camera
         can do), next to each other on the same pairs.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bev_review"))
from measure import court, load_window, pairs, window_key  # noqa: E402

from futsal.geometry.homography import calibration_at  # noqa: E402

MIN_SCORE = 0.3
H_ANKLE, H_FOOT = 0.12, 0.05                       # height of the ankle joint and of the shoe points, m (the medians the
                                                   # two-camera meeting points gave on 11/03 600-630 s)
GROUPS = {"hip": [11, 12], "knee": [13, 14], "ankle": [15, 16], "heel": [19, 22], "toe": [17, 18, 20, 21],
          "shoulder": [5, 6], "nose": [0]}
LIMBS = {"shin": [(13, 15), (14, 16)], "thigh": [(11, 13), (12, 14)]}


def centre_from_calibration(cal, wh=(1920, 1080), measured: bool = True) -> tuple[np.ndarray, float]:
    """Camera centre (x, y, z in pitch metres) and focal length (px) from the near-half floor homography.
    The decomposition takes the lens as free of distortion and the court's size as right; where that fails (12/1:
    2.5 m for a phone 1.4 m up) the calibration file carries a measured centre ("camera", written by
    research/ball3d/centres.py from the balls on the floor), which is returned instead unless measured=False."""
    own = (getattr(cal, "team", None) or {}).get("camera") if measured else None
    if own:
        _, f = centre_from_calibration(cal, wh, measured=False)
        cx, cy = getattr(cal, "centre", (0.0, 0.0))
        return np.array([own["centre"][0] + cx, own["centre"][1] + cy, own["centre"][2]], float), f
    g = np.array([[x, y] for x in np.arange(0, court.length + 1, 4.0) for y in np.arange(0, court.width + 1, 4.0)])
    g = g[~cal.beyond(g)] if hasattr(cal, "beyond") else g
    G, _ = cv2.findHomography(g, cal.to_image(g))
    P = np.array([[1, 0, -wh[0] / 2], [0, 1, -wh[1] / 2], [0, 0, 1.0]]) @ G
    h1, h2, h3 = P.T
    f2 = [-(h1[0] * h2[0] + h1[1] * h2[1]) / (h1[2] * h2[2]),
          (h2[0] ** 2 + h2[1] ** 2 - h1[0] ** 2 - h1[1] ** 2) / (h1[2] ** 2 - h2[2] ** 2)]
    f = float(np.sqrt(np.median([v for v in f2 if v > 0])))
    a1, a2, a3 = (np.diag([1 / f, 1 / f, 1.0]) @ h for h in (h1, h2, h3))
    lam = 2 / (np.linalg.norm(a1) + np.linalg.norm(a2))
    R = np.column_stack([a1 * lam, a2 * lam, np.cross(a1 * lam, a2 * lam)])
    U, _, Vt = np.linalg.svd(R)
    C = -(U @ Vt).T @ (a3 * lam)
    return np.array([C[0], C[1], abs(C[2])]), f


def floor_points(cam, idx, kp) -> np.ndarray:
    """(len(idx), 23, 2) floor points of the keypoints of boxes idx (NaN where the keypoint is missing)."""
    out = np.full((len(idx), 23, 2), np.nan)
    for n, i in enumerate(idx):
        ok = np.isfinite(kp[i, :, 0])
        if ok.any():
            out[n, ok] = calibration_at(cam.cal, float(cam.t[i])).to_pitch(kp[i, ok, :2].astype(float))
    return out


def meet(C1, p1, C2, p2):
    """Closest points of the rays C1 -> (p1, 0) and C2 -> (p2, 0): midpoint (.., 3) and distance (..,)."""
    d1 = np.concatenate([p1, np.zeros(p1.shape[:-1] + (1,))], -1) - C1
    d2 = np.concatenate([p2, np.zeros(p2.shape[:-1] + (1,))], -1) - C2
    w = C1 - C2
    a, b, c = (d1 * d1).sum(-1), (d1 * d2).sum(-1), (d2 * d2).sum(-1)
    d, e = (d1 * w).sum(-1), (d2 * w).sum(-1)
    den = a * c - b * b
    s, t = (b * e - c * d) / den, (a * e - b * d) / den
    X1, X2 = C1 + s[..., None] * d1, C2 + t[..., None] * d2
    return (X1 + X2) / 2, X1 - X2


def cut(C, p, h):
    """Where the ray C -> (p, 0) is h metres above the floor (x, y)."""
    return C[:2] + (1 - h / C[2]) * (p - C[:2])


def med(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else float("nan")


def main():
    pose, runs = Path(sys.argv[1]), [Path(r) for r in sys.argv[2:]]
    models = sorted({f.stem.split("_")[2] for f in pose.glob("*_cam1.npy")})
    wins = {}
    for run in runs:
        _, _, cams = load_window(run)
        wins[run] = (cams["cam1"], cams["cam2"], pairs(cams["cam1"], cams["cam2"]))
    for match in sorted({r.parent.name for r in runs}):
        mruns = [r for r in runs if r.parent.name == match]
        a0, b0, _ = wins[mruns[0]]
        (C1, f1), (C2, f2) = (centre_from_calibration(calibration_at(c.cal, float(np.median(c.t)))) for c in (a0, b0))
        print(f"== {match}: camera centres from the calibration  cam1 {np.round(C1, 2)} (f {f1:.0f} px)  "
              f"cam2 {np.round(C2, 2)} (f {f2:.0f} px)")
        for model in models:
            data = []
            for run in mruns:
                a, b, pr = wins[run]
                f = [pose / f"{match}_{run.name}_{model}_{c}.npy" for c in ("cam1", "cam2")]
                if not all(x.exists() for x in f):
                    continue
                k1, k2 = np.load(f[0]), np.load(f[1])
                assert len(k1) == len(a) and len(k2) == len(b), "pose file and detection file differ"
                p1, p2 = floor_points(a, pr[:, 0], k1), floor_points(b, pr[:, 1], k2)
                s1, s2 = k1[pr[:, 0], :, 2], k2[pr[:, 1], :, 2]
                ran = np.isfinite(s1) & np.isfinite(s2)                      # the model gave the joint in both
                ok = ran & (s1 >= MIN_SCORE) & (s2 >= MIN_SCORE) & np.isfinite(p1).all(-1) & np.isfinite(p2).all(-1)
                # a ray that points above the horizon lands behind the camera: drop it
                ok &= (((p1 - C1[:2]) * (a.xy_raw[pr[:, 0]] - C1[:2])[:, None]).sum(-1) > 0)
                ok &= (((p2 - C2[:2]) * (b.xy_raw[pr[:, 1]] - C2[:2])[:, None]).sum(-1) > 0)
                data.append({"run": run, "p1": p1, "p2": p2, "ok": ok, "ran": ran,
                             "box1": a.xy_raw[pr[:, 0]], "box2": b.xy_raw[pr[:, 1]]})
            if not data:
                continue
            R1, R2 = C1, C2
            print(f"-- {model}")
            for w in data:
                X, D = meet(R1, w["p1"], R2, w["p2"])
                dist = np.where(w["ok"], np.linalg.norm(D, axis=-1), np.nan)
                X = np.where(w["ok"][..., None], X, np.nan)
                rays = "  ".join(f"{g} {100 * med(dist[:, j]):.0f} ({w['ok'][:, j].sum() / max(w['ran'][:, j].sum(), 1):.0%})"
                                 for g, j in GROUPS.items())
                z = "  ".join(f"{g} {med(X[:, j, 2]):.2f}" for g, j in GROUPS.items())
                limbs = []
                for name, ends in LIMBS.items():
                    L = np.concatenate([np.linalg.norm(X[:, i] - X[:, j], axis=-1) for i, j in ends])
                    L = L[np.isfinite(L)]
                    q1, q2, q3 = np.percentile(L, [25, 50, 75]) if len(L) else (np.nan,) * 3
                    limbs.append(f"{name} {q2:.2f} m (IQR/median {(q3 - q1) / q2:.2f}, n {len(L)})")
                gb = np.linalg.norm(w["box2"] - w["box1"], axis=1)
                A, F = GROUPS["ankle"], GROUPS["heel"] + GROUPS["toe"]
                both = lambda J: w["ok"][:, J].all(1)
                ga = np.linalg.norm(np.nanmean(cut(R2, w["p2"][:, A], H_ANKLE), 1) - np.nanmean(cut(R1, w["p1"][:, A], H_ANKLE), 1), axis=1)
                gf = np.linalg.norm(np.nanmean(cut(R2, w["p2"][:, F], H_FOOT), 1) - np.nanmean(cut(R1, w["p1"][:, F], H_FOOT), 1), axis=1)
                ma, mf = both(A), both(F)
                print(f"   {window_key(w['run'])}: {len(gb)} pairs\n"
                      f"     rays cm (kept)  {rays}\n     z m             {z}\n     limbs           {'  '.join(limbs)}\n"
                      f"     ground gap m    box bottom {med(gb):.2f} | ankles {med(ga[ma]):.2f} (same pairs, box {med(gb[ma]):.2f}, "
                      f"n {ma.sum()}) | foot points {med(gf[mf]):.2f} (box {med(gb[mf]):.2f}, n {mf.sum()})")


if __name__ == "__main__":
    main()
