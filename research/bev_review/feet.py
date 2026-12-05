"""Where a person stands on the court, measured with the people known (docs/bev-review.md, section 6).

    python research/bev_review/feet.py MODEL.json HEAD.npz LABEL_DIR RUNS_DIR MATCH CLIP [CLIP ...] [--save TABLE.npz]
                                       [--pose POSE_DIR NAME]
    python research/bev_review/feet.py --load TABLE.npz

The in-view linker's people (research/inview: bridge.py, xview.py, ident.py on the analysis runs RUNS_DIR/CLIP of
consecutive clips) say which boxes of the two cameras are one person. Two chains of the two cameras become one
person when they are matched by place in enough frames (xview.py), and then all their frames are that person's,
however far apart the cameras put them: the gap between the cameras is seen whole (measure.pairs keeps only the
pairs under 2.5 m). The pre-label clip files
LABEL_DIR/<match>_<clip>.npz give the leg joints of the boxes and which of them are hidden. The ten people with the
most boxes are used. --save keeps the table of boxes (no pictures, but people's places: outside the repository),
--load measures again from it without the runs.
--pose takes the joints from POSE_DIR/<match>_<clip>_<NAME>_<camera>.npy (research/pose_teacher/infer.py, e.g. the
student of training/pose) instead of the clip files, and a joint counts when the model scores it MIN_SCORE or more:
what a run without SAM 3 masks has. LABEL_DIR is then not read.

A pixel is a ray from the camera centre (pose_teacher/compare.py). It prints
  1  the gap between the cameras' box bottoms, per person and along the court
  2  the meeting point of the two cameras' rays to the feet (the standing point: midway between the feet), how
     often there is one and how much it moves from frame to frame
  3  one camera against the meeting point, along its view and across it: the box bottom, the box bottom moved
     away from the camera (by px only, and by m metres + n px), the foot joints cut at a height, by how coarse a
     pixel is on the ground; fitted on the first half of the clips and scored on the rest
  4  the gap between the cameras after each camera's own correction, and by zone how far each camera's point is
     from the meeting point and from the other camera's
  5  one path per person from both cameras: the steps where the cameras that see the person change
  6  one camera's path filtered over time (noise large along the view, small across), against the meeting point
     that it never saw
  7  each camera's far side moved towards the other camera's points where that camera is clearly nearer (a
     linear field, zero where the camera's own pixel is fine): fitted on the first half, the gap on the second
  8  one filtered path per person from both cameras (far sides moved, a camera with hidden feet left out when the
     other sees the feet): distance and speed, next to the box bottoms frame by frame
The meeting point is not the truth: it leans on both calibrations, and where one camera is far its error moves the
point (section 6 of the document).
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("", "research/sam3_teacher", "research/bev_review", "research/inview", "research/prelabel"):
    sys.path.insert(0, str(ROOT / p))
_spec = importlib.util.spec_from_file_location("pose_compare", ROOT / "research/pose_teacher/compare.py")   # bev_review has a compare.py too
rays = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rays)

CAMS = ("cam1", "cam2")
LEGS = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]    # hips, knees, ankles, six foot points (of the 23 joints)
LEFT, RIGHT = [6, 7, 8], [9, 10, 11]                        # the foot points' places in LEGS
FEET = LEFT + RIGHT
MIN_SCORE, MEET = 0.3, 0.3                                  # a joint counts from this score; rays meet within this, m
SD_ALONG, SD_PX, SD_ACROSS, SD_ACROSS_BOX = 0.12, 1.0, 0.04, 0.08   # one camera's noise, m: along = SD_ALONG + SD_PX * ground pixel
ACC, DT = 3.0, 0.1                                          # the filter's acceleration noise, m/s2; grid step, s
BANDS = ((0, 0.06), (0.06, 0.15), (0.15, 0.25), (0.25, 1.0))    # ground pixel, m
FAR, FINER = (0.06, 0.20), 0.7                              # far side: the ground pixel from which the correction grows, and is whole; "clearly nearer"
HEIGHTS = (0.03, 0.045, 0.06, 0.08, 0.10)                   # heights to cut the foot joints' rays at, m: the one that fits is taken
OTHER = {"cam1": "cam2", "cam2": "cam1"}
MIN_FAR = 200                                               # person-frames with both cameras' feet below which no far side is moved


def seen(vis: np.ndarray, kp: np.ndarray, floor: np.ndarray, C: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Joints that count: in the mask, scored, and with a ray that comes down in front of the camera."""
    ahead = ((floor - C[:2]) * (box - C[:2])[..., None, :]).sum(-1) > 0
    return (vis == 1) & (kp[..., 2] >= MIN_SCORE) & np.isfinite(floor).all(-1) & ahead


def mean_of(p: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Mean over the joints (axis -2) that count; NaN where none does."""
    n = ok.sum(-1)
    return np.where(n[..., None] > 0, np.where(ok[..., None], p, 0).sum(-2) / np.maximum(n, 1)[..., None], np.nan)


def standing(C1, floor1, ok1, C2, floor2, ok2) -> np.ndarray:
    """(.., 3) the point midway between the two feet, each foot where the two cameras' rays to its points meet
    within MEET; NaN unless both feet have such a point. floor: (.., 12, 2) floor points of LEGS."""
    X, D = rays.meet(C1, floor1, C2, floor2)
    good = ok1 & ok2 & (np.linalg.norm(D, axis=-1) < MEET)
    return (mean_of(X[..., LEFT, :], good[..., LEFT]) + mean_of(X[..., RIGHT, :], good[..., RIGHT])) / 2


def foot_point(C, floor, ok, h: float) -> np.ndarray:
    """One camera's ground point from its foot joints: their rays cut h above the floor, averaged."""
    return mean_of(rays.cut(C, floor[..., FEET, :], h), ok[..., FEET])


def along_across(C, along: np.ndarray, across: np.ndarray) -> np.ndarray:
    """The point on the camera's line of sight to `across` that is as far from the camera as `along`; `along` where
    `across` is missing."""
    u = across - C[:2]
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    p = C[:2] + u * ((along - C[:2]) * u).sum(-1, keepdims=True)
    return np.where(np.isfinite(p), p, along)


def split(C, p: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """p - ref along the camera's view of ref (positive: farther from the camera) and across it."""
    u = ref - C[:2]
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    e = p - ref
    return (e * u).sum(-1), e[..., 0] * -u[..., 1] + e[..., 1] * u[..., 0]


def away(C, p: np.ndarray, m: float, n: float, step: np.ndarray) -> np.ndarray:
    """p moved away from the camera: m metres along the view and n px up the picture (step: ground move per px)."""
    u = p - C[:2]
    return p + m * u / np.linalg.norm(u, axis=-1, keepdims=True) + n * step


def fit_shift(C, box: np.ndarray, step: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    """(m metres, n px) to move the box bottom away from the camera so that it has no error along the view against
    ref, neither in the half of the points where a pixel is fine on the ground nor in the half where it is coarse.
    A shift in px alone is too much far away, one in metres alone too little: the lowest pixel of a person is the
    nearer foot (metres), and the far side of a calibration is off by more the farther (px)."""
    e0, _ = split(C, box, ref)
    px = np.linalg.norm(step, axis=-1)
    ok = np.isfinite(e0) & np.isfinite(px)
    e0, px = e0[ok], px[ok]
    fine = px < np.median(px)
    best = (np.inf, 0.0, 0.0)
    for m in np.arange(0, 1.201, 0.05):
        for n in np.arange(0, 8.01, 0.25):
            r = e0 + m + n * px
            best = min(best, (abs(np.median(r[fine])) + abs(np.median(r[~fine])), float(m), float(n)))
    return best[1], best[2]


def fit_px_only(C, box: np.ndarray, step: np.ndarray, ref: np.ndarray) -> float:
    """The px alone that leave no median error along the view (what fit_shift replaced; kept to compare)."""
    e0, _ = split(C, box, ref)
    px = np.linalg.norm(step, axis=-1)
    ok = np.isfinite(e0) & np.isfinite(px)
    grid = np.arange(0, 12.01, 0.25)
    return float(grid[np.argmin([abs(np.median(e0[ok] + n * px[ok])) for n in grid])])


def far_basis(p: np.ndarray, px: np.ndarray) -> np.ndarray:
    """(.., 3) a linear field over the court (1, x, y), zero where the camera's ground pixel is under FAR[0] and
    whole from FAR[1]."""
    r = np.clip((px - FAR[0]) / (FAR[1] - FAR[0]), 0, 1)
    return np.stack([np.ones_like(r), (p[..., 0] - 20) / 20, (p[..., 1] - 10) / 10], -1) * r[..., None]


def far_fit(p: np.ndarray, px: np.ndarray, target: np.ndarray, px_target: np.ndarray) -> np.ndarray:
    """(3, 2) the field that takes a camera's far points to the other camera's, from the points where the other
    camera's pixel is finer than FINER times its own. far_basis(p, px) @ W is what to take off p."""
    m = np.isfinite(p).all(-1) & np.isfinite(target).all(-1) & (px_target < FINER * px)
    return np.linalg.lstsq(far_basis(p[m], px[m]), (p - target)[m], rcond=None)[0]


def noise(C, p: np.ndarray, px: np.ndarray, feet_seen: np.ndarray) -> np.ndarray:
    """(.., 2, 2) covariance of one camera's point: SD_ALONG + SD_PX * px along the view, a few cm across."""
    u = p - C[:2]
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    v = np.stack([-u[..., 1], u[..., 0]], -1)
    sa, sc = SD_ALONG + SD_PX * px, np.where(feet_seen, SD_ACROSS, SD_ACROSS_BOX)
    R = (sa ** 2)[..., None, None] * u[..., :, None] * u[..., None, :] + (sc ** 2)[..., None, None] * v[..., :, None] * v[..., None, :]
    return np.where(np.isfinite(R), R, np.eye(2))


def smooth(obs: np.ndarray, R: np.ndarray, acc: float = ACC, rounds: int = 4, nu: float = 4.0) -> np.ndarray:
    """A path through the points of one person: constant velocity with white acceleration, forwards and backwards
    (Rauch-Tung-Striebel), the points weighted again by how far they lie from the path (Student t), `rounds` times.
    obs (K, M, 2): up to M points per grid frame, NaN where none; R (K, M, 2, 2) their covariances.
    (K, 2), NaN before the first and after the last point."""
    K = len(obs)
    F = np.array([[1, 0, DT, 0], [0, 1, 0, DT], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    G = np.array([[DT * DT / 2, 0], [0, DT * DT / 2], [DT, 0], [0, DT]])
    Q, H = G @ G.T * acc * acc, np.array([[1, 0, 0, 0], [0, 1, 0, 0.0]])
    have = np.isfinite(obs).all(-1)
    out = np.full((K, 2), np.nan)
    at = np.flatnonzero(have.any(1))
    if not len(at):
        return out
    k0, k1 = at[0], at[-1]
    Ri, w = np.linalg.inv(np.where(have[..., None, None], R, np.eye(2))), np.ones(have.shape)
    for _ in range(rounds):
        x, P, xp, Pp = np.zeros((K, 4)), np.zeros((K, 4, 4)), np.zeros((K, 4)), np.zeros((K, 4, 4))
        xc, Pc = np.array([*obs[k0, np.flatnonzero(have[k0])[0]], 0, 0]), np.diag([1.0, 1.0, 9.0, 9.0])
        for k in range(k0, k1 + 1):
            if k > k0:
                xc, Pc = F @ xc, F @ Pc @ F.T + Q
            xp[k], Pp[k] = xc, Pc
            for m in np.flatnonzero(have[k]):
                gain = Pc @ H.T @ np.linalg.inv(H @ Pc @ H.T + R[k, m] / w[k, m])
                xc, Pc = xc + gain @ (obs[k, m] - H @ xc), (np.eye(4) - gain @ H) @ Pc
            x[k], P[k] = xc, Pc
        xs = x.copy()
        for k in range(k1 - 1, k0 - 1, -1):
            xs[k] = x[k] + P[k] @ F.T @ np.linalg.inv(Pp[k + 1]) @ (xs[k + 1] - xp[k + 1])
        e = np.nan_to_num(obs - xs[:, None, :2])
        w = np.where(have, (nu + 2) / (nu + np.einsum("kmi,kmij,kmj->km", e, Ri, e)), 1.0)
    out[k0:k1 + 1] = xs[k0:k1 + 1, :2]
    return out


def camera_points(g: dict, met: np.ndarray, fit: np.ndarray) -> tuple[dict, dict, dict, dict]:
    """Every camera's point of a box: as far from the camera as the box bottom moved away by m metres and n px, in
    the direction of the foot joints cut at h metres (the moved box bottom alone where no foot joint counts). m, n
    and h are the ones that leave no error along the view against the meeting points `met` of the person-frames
    `fit`. ({camera: (people, frames, 2) points}, {camera: feet seen}, {camera: (m, n)}, {camera: h})."""
    est, feet_seen, shift, height = {}, {}, {}, {}
    for c in CAMS:
        s = g[c]
        shift[c] = fit_shift(s["C"], s["box"][fit], s["step"][fit], met[fit])
        height[c] = min(HEIGHTS, key=lambda v: abs(np.nanmedian(split(s["C"], foot_point(s["C"], s["floor"], s["ok"], v), met)[0][fit])))
        feet = foot_point(s["C"], s["floor"], s["ok"], height[c])
        est[c], feet_seen[c] = along_across(s["C"], away(s["C"], s["box"], *shift[c], s["step"]), feet), np.isfinite(feet).all(-1)
    return est, feet_seen, shift, height


def merged(g: dict, est: dict, feet_seen: dict, acc: float = ACC) -> np.ndarray:
    """(people, frames, 2) one filtered path per person from both cameras' points `est`: each camera's far side moved
    towards the other camera's near side (fitted on the person-frames in which both see the feet; left as it is when
    there are under MIN_FAR of them), a camera that does not see the feet left out where the other one does, and both
    cameras' points in one filter. NaN before a person's first point and after the last."""
    feet_both = g["cam1"]["has"] & g["cam2"]["has"] & feet_seen["cam1"] & feet_seen["cam2"]
    obs, R = [], []
    for c in CAMS:
        o, p = OTHER[c], est[c]
        if feet_both.sum() >= MIN_FAR:
            p = p - far_basis(p, g[c]["px"]) @ far_fit(p[feet_both], g[c]["px"][feet_both], est[o][feet_both], g[o]["px"][feet_both])
        use = g[c]["has"] & (feet_seen[c] | ~(g[o]["has"] & feet_seen[o]))
        obs.append(np.where(use[..., None], p, np.nan))
        R.append(noise(g[c]["C"], p, g[c]["px"], feet_seen[c]))
    obs, R = np.stack(obs, 2), np.stack(R, 2)
    return np.stack([smooth(obs[i], R[i], acc=acc) for i in range(len(obs))])


def table(model: dict, labels: Path, runs: Path, match: str, clips: list, pose: tuple | None = None) -> dict:
    """Per camera and box of the stretch: t, k (grid frame), conf, court, xy (box bottom on the court), person,
    joints / jvis (all 23 joints in the picture: x, y, score; seen 1, hidden 0, none -1), kp / vis / floor of LEGS,
    step (ground move of the box bottom for 1 px up); C the camera centre. `start`: cam1's clock at grid frame 0."""
    import ident
    import xview
    from build import load
    from measure import load_window

    from futsal.geometry.homography import calibration_at
    loaded = [(start, c) for _, start, c in (load_window(runs / clip) for clip in clips)]
    cams = xview.joined(loaded)
    ids = {c: xview.chain_ids(cams, c, model) for c in cams}
    vec = xview.vectors(cams)
    person, _ = ident.people(cams, xview.join(cams, ids, vec)[0], vec)
    out = {"start": np.float64(loaded[0][0])}                        # cam1's clock at grid frame 0, s
    for cam in sorted(cams):
        c, n, at = cams[cam], len(cams[cam].conf), 0
        joints, jvis = np.full((n, 23, 3), np.nan, np.float32), np.full((n, 23), -1, np.int8)
        floor, step = np.full((n, len(LEGS), 2), np.nan, np.float32), np.full((n, 2), np.nan, np.float32)
        for clip, (_, one) in zip(clips, loaded):
            if pose:                                                 # one row per box of the run, as the detection file
                k = np.load(Path(pose[0]) / f"{match}_{clip}_{pose[1]}_{cam}.npy")
                assert len(k) == len(one[cam].conf), "pose file and detection file differ"
                joints[at:at + len(k)] = k
                jvis[at:at + len(k)] = np.where(np.isfinite(k[:, :, 2]), k[:, :, 2] >= MIN_SCORE, -1)
                at += len(k)
                continue
            d = load(labels / f"{match}_{clip}.npz")[1][cam]

            def key(t, b):
                return round(float(t), 3), round(float(b[0]), 1), round(float(b[1]), 1)
            row = {key(d["t"][i], d["box"][i]): i for i in np.flatnonzero(d["src"] == 0)}
            r = np.array([row.get(key(t, b), -1) for t, b in zip(one[cam].t, one[cam].xyxy)], int)
            idx = at + np.flatnonzero(r >= 0)
            joints[idx], jvis[idx] = d["kp"][r[r >= 0]], d["vis"][r[r >= 0]]
            at += len(r)
        kp, vis = joints[:, LEGS], jvis[:, LEGS]
        for rows in c.by_k.values():                                 # one calibration per frame
            cal = calibration_at(c.cal, float(c.t[rows[0]]))
            if cal is None:
                continue
            g = cal.to_pitch(np.concatenate([c.foot[rows], c.foot[rows] - [0, 4.0]]).astype(float))
            step[rows] = (g[len(rows):] - g[:len(rows)]) / 4
            j = rows[np.isfinite(kp[rows, 0, 0])]
            if len(j):
                floor[j] = cal.to_pitch(kp[j][:, :, :2].reshape(-1, 2).astype(float)).reshape(len(j), len(LEGS), 2)
        C, _ = rays.centre_from_calibration(calibration_at(c.cal, float(np.median(c.t))))
        for name, v in (("t", c.t), ("k", c.k), ("conf", c.conf.astype(np.float32)), ("court", c.in_court), ("xy", c.xy_raw.astype(np.float32)),
                        ("person", person[cam]), ("joints", joints), ("jvis", jvis), ("kp", kp), ("vis", vis), ("floor", floor),
                        ("step", step), ("C", C)):
            out[f"{cam}_{name}"] = v
    return out


def grid(tab: dict, n_people: int = 10, people: list | None = None) -> tuple[list, dict]:
    """(the people, {camera: per (person, grid frame) the box's values, `has` where there is a box}). The people:
    the n_people with the most boxes, or the ones given."""
    size = {}
    for c in CAMS:
        p = tab[c + "_person"]
        for q, n in zip(*np.unique(p[p >= 0], return_counts=True)):
            size[int(q)] = size.get(int(q), 0) + int(n)
    top = sorted(sorted(size, key=lambda q: -size[q])[:n_people]) if people is None else sorted(people)
    K = int(max(tab[c + "_k"].max(initial=-1) for c in CAMS)) + 1
    out = {}
    for c in CAMS:
        use = np.flatnonzero((tab[c + "_conf"] >= 0.5) & tab[c + "_court"] & np.isin(tab[c + "_person"], top) & (tab[c + "_k"] >= 0))
        row = np.full((len(top), K), -1)
        row[np.searchsorted(top, tab[c + "_person"][use]), tab[c + "_k"][use]] = use
        has, j = row >= 0, np.maximum(row, 0)
        C = tab[c + "_C"]
        box = np.where(has[..., None], tab[c + "_xy"][j].astype(float), np.nan)
        floor = np.where(has[..., None, None], tab[c + "_floor"][j].astype(float), np.nan)
        step = np.where(has[..., None], tab[c + "_step"][j].astype(float), np.nan)
        out[c] = {"has": has, "C": C, "box": box, "floor": floor, "step": step, "px": np.linalg.norm(step, axis=-1),
                  "ok": has[..., None] & seen(tab[c + "_vis"][j], tab[c + "_kp"][j], floor, C, box), "clip_k": K}
    return top, out


def spread(d: np.ndarray) -> str:
    d = d[np.isfinite(d)]
    if not len(d):
        return "n 0"
    return (f"n {len(d):6d}  median {np.median(d):.2f}  75 % {np.percentile(d, 75):.2f}  90 % {np.percentile(d, 90):.2f}  "
            f"99 % {np.percentile(d, 99):.2f}  over 1 m {np.mean(d > 1):.3f}  over 2.5 m {np.mean(d > 2.5):.3f}")


def second(p: np.ndarray, where=None) -> np.ndarray:
    """|p(k) - 2 p(k+1) + p(k+2)| of every person's three consecutive grid frames."""
    d = np.linalg.norm(p[:, 2:] - 2 * p[:, 1:-1] + p[:, :-2], axis=-1)
    if where is not None:
        d = d[where[:, 2:] & where[:, 1:-1] & where[:, :-2]]
    return d[np.isfinite(d)]


def against(name: str, C, p, ref, px) -> None:
    a, x = split(C, p, ref)
    n = np.hypot(a, x)
    ok = np.isfinite(n)
    by = "  ".join(f"{np.median(a[m]):+.2f} / {np.median(n[m]):.2f}" if m.sum() > 100 else "-"
                   for m in (ok & (px >= lo) & (px < hi) for lo, hi in BANDS))
    q = lambda v: np.subtract(*np.percentile(v[ok], [75, 25]))  # noqa: E731
    print(f"   {name:34s} n {ok.sum():6d}  error median {np.median(n[ok]):.2f}  90 % {np.percentile(n[ok], 90):.2f}  over 1 m {np.mean(n[ok] > 1):.3f} | "
          f"along {np.median(a[ok]):+.2f} (IQR {q(a):.2f})  across {np.median(x[ok]):+.2f} (IQR {q(x):.2f}) | by ground pixel (along / error): {by}")


def path(g: dict, est: dict, kind: str, met=None) -> tuple[np.ndarray, np.ndarray]:
    """One point per person and frame, and where it comes from: 3 the meeting point, 2 both cameras, 1 one."""
    a, b = g["cam1"], g["cam2"]
    both, one1 = a["has"] & b["has"], a["has"] & ~b["has"]
    src = np.where(both, 2, np.where(a["has"] | b["has"], 1, 0))
    if kind == "box":
        return np.where(both[..., None], (a["box"] + b["box"]) / 2, np.where(one1[..., None], a["box"], b["box"])), src
    fa, fb = a["ok"][..., FEET].any(-1), b["ok"][..., FEET].any(-1)
    wa, wb = (1 / np.maximum(c["px"], 1e-3) ** 2 for c in (a, b))           # the camera with the finer pixel, and with feet seen
    wa, wb = np.where(fa | ~fb, wa, 0), np.where(fb | ~fa, wb, 0)
    with np.errstate(invalid="ignore"):
        two = (np.nan_to_num(est["cam1"]) * wa[..., None] + np.nan_to_num(est["cam2"]) * wb[..., None]) / (wa + wb)[..., None]
    p = np.where(both[..., None], two, np.where(one1[..., None], est["cam1"], est["cam2"]))
    if met is not None:
        ok = np.isfinite(met).all(-1)
        p, src = np.where(ok[..., None], met, p), np.where(ok, 3, src)
    return p, src


def seams(name: str, p: np.ndarray, src: np.ndarray) -> None:
    ok = src > 0
    d = np.linalg.norm(p[:, 1:] - p[:, :-1], axis=-1)
    pair = ok[:, 1:] & ok[:, :-1]
    same, change = pair & (src[:, 1:] == src[:, :-1]), pair & (src[:, 1:] != src[:, :-1])
    print(f"   {name}: from the meeting point {np.mean(src[ok] == 3):.3f}, both cameras {np.mean(src[ok] == 2):.3f}, one camera {np.mean(src[ok] == 1):.3f}\n"
          f"      step where the source changes: median {np.median(d[change]):.2f} m, 90 % {np.percentile(d[change], 90):.2f}, over 1 m {np.mean(d[change] > 1):.3f} (n {change.sum()}); "
          f"where it does not: {np.median(d[same]):.2f}, {np.percentile(d[same], 90):.2f}, {np.mean(d[same] > 1):.4f}; all steps over 1 m in 0.1 s: {np.mean(d[pair] > 1):.4f}; "
          f"second difference median {np.median(second(p, ok)):.3f} m")


def report(tab: dict) -> None:
    top, g = grid(tab)
    a, b = g["cam1"], g["cam2"]
    both = a["has"] & b["has"]
    seen_any = a["has"] | b["has"]
    print(f"the ten people: {seen_any.sum()} person-frames, {both.sum()} in both cameras ({both.sum() / seen_any.sum():.3f}), one camera only {1 - both.sum() / seen_any.sum():.3f}")
    print("1  gap between the cameras' box bottoms")
    gap = np.linalg.norm(a["box"] - b["box"], axis=-1)
    print("   all   " + spread(gap) + f"  mean cam1 - cam2 ({np.nanmean((a['box'] - b['box'])[..., 0]):+.2f}, {np.nanmean((a['box'] - b['box'])[..., 1]):+.2f})")
    print("   per person, median: " + " ".join(f"{np.nanmedian(gap[i]):.2f}" for i in range(len(top))))
    x = ((a["box"] + b["box"]) / 2)[..., 0]
    for lo in range(0, 40, 5):
        m = np.isfinite(gap) & (x >= lo) & (x < lo + 5)
        if m.sum() > 50:
            print(f"   x {lo:2d}-{lo + 5:2d} m: n {m.sum():6d}  median {np.median(gap[m]):.2f}  90 % {np.percentile(gap[m], 90):.2f}  over 1 m {np.mean(gap[m] > 1):.2f}  over 3 m {np.mean(gap[m] > 3):.3f}")

    print("2  the meeting point of the feet's rays")
    met3 = standing(a["C"], a["floor"], a["ok"], b["C"], b["floor"], b["ok"])
    met, has = met3[..., :2], np.isfinite(met3).all(-1)
    print(f"   there is one for {has.sum() / both.sum():.3f} of the person-frames both cameras see; height median {np.nanmedian(met3[..., 2]):.3f} m")
    print(f"   second difference (three frames, 0.1 s apart), median m: meeting point {np.median(second(met)):.3f}; "
          + "; ".join(f"{c} box bottom {np.median(second(g[c]['box'], both)):.3f}, foot joints at 0.05 m {np.median(second(foot_point(g[c]['C'], g[c]['floor'], g[c]['ok'], 0.05), both)):.3f}" for c in CAMS))

    print("3  one camera against the meeting point (positive along: farther from the camera)")
    half = np.arange(a["has"].shape[1]) < a["has"].shape[1] / 2
    fit, rest = has & half, has & ~half
    est, feet_seen, shift, height = camera_points(g, met, fit)
    for c in CAMS:
        s, h = g[c], height[c]
        up, feet = away(s["C"], s["box"], *shift[c], s["step"]), foot_point(s["C"], s["floor"], s["ok"], h)
        only_px = away(s["C"], s["box"], 0, fit_px_only(s["C"], s["box"][fit], s["step"][fit], met[fit]), s["step"])
        print(f"   {c}: fitted on the first half {shift[c][0]:.2f} m + {shift[c][1]:.2f} px; scored on the second half: error median {np.nanmedian(np.linalg.norm(up - met, axis=-1)[rest]):.2f} m, "
              f"along {np.nanmedian(split(s['C'], up, met)[0][rest]):+.2f} (first half {np.nanmedian(np.linalg.norm(up - met, axis=-1)[fit]):.2f}, {np.nanmedian(split(s['C'], up, met)[0][fit]):+.2f})")
        for name, p in (("box bottom", s["box"]), ("box bottom moved, px only", only_px), ("box bottom moved, m and px", up), (f"foot joints at {h} m", feet),
                        ("along: box moved, across: feet", est[c])):
            against(f"{c} {name}", s["C"], np.where((has & ~half)[..., None], p, np.nan), met, s["px"])

    print("4  gap between the cameras on every person-frame both see")
    for name, p1, p2 in (("box bottom", a["box"], b["box"]),
                         ("box bottom moved", away(a["C"], a["box"], *shift["cam1"], a["step"]), away(b["C"], b["box"], *shift["cam2"], b["step"])),
                         ("along: box moved, across: feet", np.where(feet_seen["cam1"][..., None], est["cam1"], np.nan), np.where(feet_seen["cam2"][..., None], est["cam2"], np.nan))):
        print(f"   {name:28s} " + spread(np.linalg.norm(p1 - p2, axis=-1)))

    print("   by cam2's ground pixel (near cam2 first): cam1's point to the meeting point / cam2's to it / cam1's to cam2's, median m")
    e1, e2, g12 = (np.linalg.norm(u - v, axis=-1) for u, v in ((est["cam1"], met), (est["cam2"], met), (est["cam1"], est["cam2"])))
    for lo, hi in BANDS:
        m = has & (b["px"] >= lo) & (b["px"] < hi) & np.isfinite(e1) & np.isfinite(e2)
        if m.sum() > 100:
            print(f"      px {lo:.2f}-{hi:.2f} m (n {m.sum():6d}, cam1's pixel {np.median(a['px'][m]):.2f} m): {np.median(e1[m]):.2f} / {np.median(e2[m]):.2f} / {np.median(g12[m]):.2f}")

    print("5  one path per person from both cameras")
    for c in CAMS:                                                   # where one camera's own point jumps
        d = np.linalg.norm(est[c][:, 1:] - est[c][:, :-1], axis=-1)
        print(f"   {c} alone, steps over 1 m in 0.1 s by ground pixel: " + "  ".join(
            f"{lo:.2f}-{hi:.2f} m: {np.mean(d[m] > 1):.4f} (n {m.sum()})" for lo, hi in BANDS
            for m in [np.isfinite(d) & (g[c]["px"][:, :-1] >= lo) & (g[c]["px"][:, :-1] < hi)]))
    seams("box bottoms, their mean where both see", *path(g, est, "box"))
    seams("each camera corrected, the finer pixel weighs more", *path(g, est, "best"))
    seams("the same, the meeting point where there is one", *path(g, est, "best", met))

    print(f"6  one camera's path filtered over time (acceleration {ACC} m/s2), against the meeting point: median / 90 % / over 1 m, by ground pixel")
    sm = {}
    for c in CAMS:
        s = g[c]
        R = noise(s["C"], est[c], s["px"], feet_seen[c])
        sm[c] = np.stack([smooth(est[c][i][:, None], R[i][:, None]) for i in range(len(top))])
        for name, p in ((f"{c} each frame", est[c]), (f"{c} filtered", np.where(s["has"][..., None], sm[c], np.nan))):
            e = np.linalg.norm(p - met, axis=-1)
            d = np.linalg.norm(p[:, 1:] - p[:, :-1], axis=-1)
            by = " | ".join(f"{np.median(e[m]):.2f} / {np.percentile(e[m], 90):.2f} / {np.mean(e[m] > 1):.3f}" if m.sum() > 100 else "-"
                            for m in (np.isfinite(e) & (s["px"] >= lo) & (s["px"] < hi) for lo, hi in BANDS))
            print(f"   {name:16s} {by} | all {np.nanmedian(e):.2f} / {np.nanpercentile(e, 90):.2f} / {np.mean(e[np.isfinite(e)] > 1):.3f}; "
                  f"second difference {np.median(second(p, s['has'])):.3f}, steps over 1 m {np.mean(d[np.isfinite(d)] > 1):.4f}")
    g0, g1 = np.linalg.norm(est["cam1"] - est["cam2"], axis=-1), np.where(both, np.linalg.norm(sm["cam1"] - sm["cam2"], axis=-1), np.nan)
    print("   gap between the cameras, each frame: " + spread(g0) + "\n   gap between the cameras, filtered:   " + spread(g1))

    print("7  the far side of each camera moved towards the other camera's near side (fitted on the first half)")
    feet_both = feet_seen["cam1"] & feet_seen["cam2"] & both
    far = {}
    for c in CAMS:
        o, fit = OTHER[c], feet_both & half
        W = far_fit(est[c][fit], g[c]["px"][fit], est[o][fit], g[o]["px"][fit])
        far[c] = est[c] - far_basis(est[c], g[c]["px"]) @ W
        mv, only = np.linalg.norm(far[c] - est[c], axis=-1), g[c]["has"] & ~g[o]["has"]
        print(f"   {c} moved by: where both see median {np.nanmedian(mv[both]):.2f} m, 90 % {np.nanpercentile(mv[both], 90):.2f}; where only it sees {np.nanmedian(mv[only]):.2f}, "
              f"{np.nanpercentile(mv[only], 90):.2f}, most {np.nanmax(mv[only]):.2f} (n {only.sum()})")
    for name, p1, p2 in (("as it is", est["cam1"], est["cam2"]), ("far sides moved", far["cam1"], far["cam2"])):
        gp = np.linalg.norm(p1 - p2, axis=-1)
        for part, m in (("first half", feet_both & half), ("second half", feet_both & ~half)):
            by = " | ".join(f"{np.median(gp[z]):.2f} / {np.percentile(gp[z], 90):.2f}" for z in (m & (b["px"] >= lo) & (b["px"] < hi) for lo, hi in BANDS))
            print(f"   {name:16s} {part:11s} gap median {np.median(gp[m]):.2f}  90 % {np.percentile(gp[m], 90):.2f}  over 1 m {np.mean(gp[m] > 1):.3f} | by cam2's ground pixel: {by}")

    print(f"8  one filtered path per person from both cameras, {a['has'].shape[1] * DT / 60:.1f} min")
    raw, _ = path(g, est, "box")
    total = {}
    for acc in (ACC / 2, ACC, ACC * 2, ACC * 4):
        way = merged(g, est, feet_seen, acc)                         # the far sides fitted on the whole stretch
        d = np.where(seen_any[:, 1:] & seen_any[:, :-1], np.linalg.norm(way[:, 1:] - way[:, :-1], axis=-1), np.nan)
        total[acc] = np.nansum(d, 1) / 1000
        if acc == ACC:
            d0 = np.where(seen_any[:, 1:] & seen_any[:, :-1], np.linalg.norm(raw[:, 1:] - raw[:, :-1], axis=-1), np.nan)
            print("   person: seen | one camera only | km, box bottoms frame by frame -> filtered | filtered speed m/s median, 99 %, most | steps over 8 m/s before -> after")
            for i, q in enumerate(top):
                v = d[i][np.isfinite(d[i])] / DT
                print(f"   {q:5d}: {seen_any[i].mean():.2f} | {np.mean((a['has'][i] ^ b['has'][i])[seen_any[i]]):.2f} | {np.nansum(d0[i]) / 1000:.2f} -> {total[acc][i]:.2f} | "
                      f"{np.median(v):.2f}, {np.percentile(v, 99):.2f}, {v.max():.2f} | {np.nanmean(d0[i][np.isfinite(d0[i])] / DT > 8):.4f} -> {np.mean(v > 8):.4f}")
            print(f"   all: {np.nansum(d0) / 1000:.1f} km -> {total[acc].sum():.1f} km")
    print("   the sum with the filter's acceleration noise at " + ", ".join(f"{k:g} m/s2: {v.sum():.1f} km" for k, v in total.items()))


def main():
    a = sys.argv[1:]
    if a[:1] == ["--load"]:
        return report(dict(np.load(a[1])))
    save = pose = None
    if "--save" in a:
        i = a.index("--save")
        save, a = a[i + 1], a[:i] + a[i + 2:]
    if "--pose" in a:
        i = a.index("--pose")
        pose, a = (a[i + 1], a[i + 2]), a[:i] + a[i + 3:]
    import bridge
    bridge.HEAD = dict(np.load(a[1]))
    tab = table(json.loads(Path(a[0]).read_text(encoding="utf-8")), Path(a[2]), Path(a[3]), a[4], a[5:], pose)
    if save:
        np.savez_compressed(save, **tab)
    report(tab)


if __name__ == "__main__":
    main()
