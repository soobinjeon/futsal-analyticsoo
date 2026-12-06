"""A camera's anchor calibration from the court's straight lines, for recordings where neither the automatic court
finder nor the seven clicks fit (the phone right beside its own goal, the corner below the picture: 12/1, 12/3).

    python -m futsal.calib.line_anchor MATCH CAM [--track | --more] [--size] [--out DIR]

reads data/matches/MATCH/lines_camCAM.json:
    video    the file's name (found under futsal.paths.videos())
    t        the second of the frame to fit (the median of a few frames around it: players are gone)
    mirror   true: the camera's own sideline is at the picture's left (as 11/03), false: at the right (as 10/8)
    court    [length, width] in metres (40 x 20 when left out)
    lines    {name: [[x, y], [x, y], half_width]}  two rough points on a straight white line and how far from the
             segment between them its pixels may be. Usual names: goal (the camera's own goal line), side (its own
             sideline), half (the halfway line), left (the other sideline)
    cross    {landmark: [line, line]}  landmarks that are crossings of two fitted lines
    points   {landmark: [x, y]}        landmarks read off the picture, taken as they are
    far      {landmark: [x, y]}        marks beyond the halfway line (far corners, where the far arc meets the goal line)
    refine   {"anchors": [landmark, ...], "weight": 1.0}  after the crossings: move the near half onto the white lines
             (capped chamfer distance) while the anchors stay; for a camera whose goal line is hardly in the picture
    mask     [[x0, y0, x1, y1], ...]   parts of the picture whose white is not court line (for refine and --size)
    span     [t0, t1]  with --track: the anchor is followed through this stretch only and the rest is left without a
             court, for "more" and for chain.py. For a camera that was turned again and again (12/1 cam1): track.py
             looks for the court up to 120 px from where it was and takes a likeness of the lines elsewhere for it
    more     [{t, lines, cross, points, far, refine, span}, ...]  further anchors for a camera that was moved during
             the recording: each is fitted at its own t and followed only through the stretch that the anchors before
             it left without a court (the one around its t, or "span": [t0, t1] inside it). video, mirror, court and
             mask are the ones above unless given again

Landmarks are named as the camera sees the court: near = its own goal line, r = the side of its own sideline,
l = the other side (the names are east()'s keys below).

How: every line is fitted to the ridge pixels (refine.ridge_map) in its corridor; the crossings and points give the
near half's homography (exact for four of them); the far half is H_near o K with K fixing the halfway line
(core.far_from_anchors), fitted to the far marks. One homography for the whole court is not enough for a low camera
at the corner: the four corners of the near half put the far corners 1 to 3 m off (measured on 12/3).

--size  the court's length and width are not known: for every size the near half is solved from the crossings and
        the near penalty area (two quarter circles of 6 m around the posts, the line between them) is laid on the
        picture; the size whose area lies on the white lines is printed. 12/3: 41 x 20 and 39 x 20.5 m from the two
        cameras (the court is 40 x 20), 12/1: 35 x 17.5.
--track follows the camera through the recording (track.track_camera) and writes calib_camCAM.json, else only
        H_camCAM.json (the anchor). Both get "virtual clicks" as auto_match.py writes them. The anchors under "more"
        then fill the stretches that are still without a court.
--more  only that last step, on the calib_camCAM.json that is there (an anchor added later; the whole recording is
        not followed again).
The frame, the fitted lines and the overlay go to --out (default <data>/runs/calib/MATCH): they are pictures of the
place and of people, not for the repository.
"""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from futsal import paths
from futsal.calib.core import HALF_SIGN, Source, draw_overlay, far_from_anchors, front_facing, in_half, match_dir, to_world
from futsal.calib.court import CourtSpec
from futsal.calib.refine import project, ridge_map, sample_model

HALF = {1: "east", 2: "west"}
CAP = 15.0                       # px: a model point further than this from a white line counts as this far
SIZES = (np.arange(26.0, 46.01, 1.0), np.arange(14.0, 23.01, 0.5))


def east(name: str, spec: CourtSpec) -> tuple:
    """The landmark for a camera that looks at the east goal with its own sideline at y < 0."""
    L2, W2, g, p, r = spec.length / 2, spec.width / 2, spec.goal_w / 2, spec.penalty_r, spec.center_r
    return {"corner_near_r": (-L2, -W2), "corner_near_l": (-L2, W2), "corner_far_r": (L2, -W2), "corner_far_l": (L2, W2),
            "hw_r": (0, -W2), "hw_l": (0, W2), "cc_r": (0, -r), "cc_l": (0, r), "center": (0, 0),
            "post_r": (-L2, -g), "post_l": (-L2, g), "pa_goal_r": (-L2, -(g + p)), "pa_goal_l": (-L2, g + p),
            "pa_front_r": (-(L2 - p), -g), "pa_front_l": (-(L2 - p), g),
            "far_post_r": (L2, -g), "far_post_l": (L2, g), "far_pa_goal_r": (L2, -(g + p)), "far_pa_goal_l": (L2, g + p),
            "far_pa_front_r": (L2 - p, -g), "far_pa_front_l": (L2 - p, g)}[name]


def world_of(names, spec: CourtSpec, half: str, mirror: bool) -> np.ndarray:
    """(n, 2) court metres of the landmarks for this camera (its half, its sideline's side)."""
    out = []
    for k in names:
        x, y = east(k, spec)
        out.append(to_world((x, -y if mirror else y), half))
    return np.array(out, float).reshape(-1, 2)


def fit_line(ridge: np.ndarray, a, b, half_width: float = 14.0, low: float = 0.35) -> tuple:
    """(unit normal n, offset c, pixels used): the line n.p = c through the ridge pixels within half_width px of a-b."""
    a, b = np.array(a, float), np.array(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]])
    ys, xs = np.nonzero(ridge >= low)
    p = np.c_[xs, ys].astype(float)
    along, off = (p - a) @ d, (p - a) @ n
    p = p[(along >= 0) & (along <= np.linalg.norm(b - a)) & (np.abs(off) <= half_width)]
    if len(p) < 20:
        raise ValueError(f"no white line between {a.tolist()} and {b.tolist()}")
    nn, c = n, float(n @ a)
    for r in (half_width, half_width / 2, 3.0, 2.0):
        vx, vy, x0, y0 = cv2.fitLine(p.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        nn = np.array([-vy, vx], float)
        c = float(nn @ [x0, y0])
        keep = np.abs(p @ nn - c) <= r
        if keep.sum() < 20:
            break
        p = p[keep]
    return nn, c, len(p)


def meet(l1: tuple, l2: tuple) -> np.ndarray:
    return np.linalg.solve(np.array([l1[0], l2[0]]), [l1[1], l2[1]])


def distance_map(ridge: np.ndarray, mask=(), low: float = 0.35) -> np.ndarray:
    D = np.minimum(cv2.distanceTransform((ridge < low).astype(np.uint8), cv2.DIST_L2, 5), CAP).astype(np.float32)
    for x0, y0, x1, y1 in mask:
        D[y0:y1, x0:x1] = CAP
    return D


def area_cost(D: np.ndarray, G: np.ndarray, spec: CourtSpec, half: str) -> tuple[float, int]:
    """(mean capped distance in px, points seen) of the near penalty area's arcs and front line to the white lines."""
    pts = sample_model(spec)
    xg = -HALF_SIGN[half] * spec.length / 2
    dx, r = np.abs(pts[:, 0] - xg), np.hypot(pts[:, 0] - xg, pts[:, 1])
    pts = pts[(dx > 0.3) & (dx <= spec.penalty_r + 0.2) & (r < spec.penalty_r + spec.goal_w / 2 + 0.3)]
    px, depth = project(G, pts)
    h, w = D.shape
    ok = (depth > 0) & (px[:, 0] >= 1) & (px[:, 0] < w - 2) & (px[:, 1] >= 1) & (px[:, 1] < h - 2)
    if ok.sum() < 30:
        return 99.0, int(ok.sum())
    return float(cv2.remap(D, px[ok, :1].astype(np.float32), px[ok, 1:].astype(np.float32), cv2.INTER_LINEAR).mean()), int(ok.sum())


def court_size(D: np.ndarray, names: list, img: np.ndarray, half: str, mirror: bool, sizes=SIZES) -> tuple:
    """((length, width), {(length, width): cost}): the size whose near penalty area lies on the white lines when the
    near half is solved from the landmarks `names` at pixels `img`."""
    table = {}
    for L in sizes[0]:
        for W in sizes[1]:
            spec = CourtSpec(float(L), float(W))
            H, _ = cv2.findHomography(img, world_of(names, spec, half, mirror), 0)
            if H is not None:
                table[(float(L), float(W))] = area_cost(D, front_facing(np.linalg.inv(H)), spec, half)[0]
    return min(table, key=table.get), table


def chamfer(D: np.ndarray, G0: np.ndarray, pts: np.ndarray, w: np.ndarray, img: np.ndarray, weight: float) -> np.ndarray:
    """The homography court -> image moved so that the model points lie on white lines, the anchors (court w at
    pixels img) held with `weight`."""
    h, wd = D.shape

    def f(g):
        G = np.append(g, 1.0).reshape(3, 3)
        px, depth = project(G, pts)
        ok = (depth > 0) & (px[:, 0] >= 1) & (px[:, 0] < wd - 2) & (px[:, 1] >= 1) & (px[:, 1] < h - 2)
        out = np.full(len(pts), CAP * 0.5)                       # unseen: a constant, or the court is pushed out of the picture
        if ok.any():
            out[ok] = cv2.remap(D, px[ok, :1].astype(np.float32), px[ok, 1:].astype(np.float32), cv2.INTER_LINEAR)[:, 0]
        return np.r_[out, (project(G, w)[0] - img).ravel() * weight]
    g0 = (G0 / G0[2, 2]).ravel()[:8]
    sol = least_squares(f, g0, x_scale=np.abs(g0) + 1e-6, loss="soft_l1", f_scale=2.0, diff_step=1e-4)
    return np.append(sol.x, 1.0).reshape(3, 3)


def anchor(cfg: dict, frame: np.ndarray, cam: int, size: bool = False, log=print) -> tuple[dict, dict]:
    """(the anchor calibration as calibrate.py's JSON without clicks, {"lines": fitted lines, "points": pixels})."""
    ridge = ridge_map(frame)
    half, mirror = HALF[cam], bool(cfg.get("mirror"))
    spec = CourtSpec(*map(float, cfg.get("court", (40.0, 20.0))))
    lines = {k: fit_line(ridge, a, b, hw) for k, (a, b, hw) in cfg.get("lines", {}).items()}
    for k, (_, _, m) in lines.items():
        log(f"line {k}: {m} px")
    pts = {k: meet(lines[a], lines[b]) for k, (a, b) in cfg.get("cross", {}).items()}
    pts.update({k: np.array(v, float) for k, v in cfg.get("points", {}).items()})
    names = list(pts)
    if len(names) < 4:
        raise ValueError("the near half needs four landmarks (cross, points)")
    img = np.array([pts[k] for k in names], float)
    D = distance_map(ridge, cfg.get("mask", ()))
    if size:
        best, table = court_size(D, names, img, half, mirror)
        log(f"court size by the near penalty area: {best[0]:.0f} x {best[1]:.1f} m ({table[best]:.2f} px)")
        log("   by width : " + "  ".join(f"{W:.1f}: {min(v for k, v in table.items() if k[1] == W):.1f}" for W in SIZES[1][::2]))
        log("   by length: " + "  ".join(f"{L:.0f}: {min(v for k, v in table.items() if k[0] == L):.1f}" for L in SIZES[0][::2]))
    w = world_of(names, spec, half, mirror)
    H, _ = cv2.findHomography(img, w, 0)
    G = front_facing(np.linalg.inv(H))
    log(f"court {spec.length} x {spec.width} m; near penalty area {area_cost(D, G, spec, half)[0]:.2f} px off the white lines")
    if cfg.get("refine"):
        model = sample_model(spec)
        an = cfg["refine"]["anchors"]
        G = chamfer(D, G, model[in_half(model, half, "near")], world_of(an, spec, half, mirror),
                    np.array([pts[k] for k in an], float), float(cfg["refine"].get("weight", 1.0)))
        off = dict(zip(names, np.round(np.linalg.norm(project(G, w)[0] - img, axis=1), 1).tolist()))
        log(f"   moved onto the white lines: {area_cost(D, G, spec, half)[0]:.2f} px; landmarks now {off} px off")
        H = np.linalg.inv(G)
    H = H / H[2, 2]
    H_far = H
    if cfg.get("far"):
        fn = list(cfg["far"])
        fw, fi = world_of(fn, spec, half, mirror), np.array([cfg["far"][k] for k in fn], float)
        by_near = np.linalg.norm(cv2.perspectiveTransform(fi[None], H)[0] - fw, axis=1)
        H_far = far_from_anchors(H, fw, fi)
        off = np.linalg.norm(project(front_facing(np.linalg.inv(H_far)), fw)[0] - fi, axis=1)
        log("far marks: " + ", ".join(f"{k} {m:.1f} m off by the near half's homography, {p:.1f} px off after" for k, m, p in zip(fn, by_near, off)))
    cal = {"half": half, "video": cfg["video"], "t_sec": float(cfg["t"]), "spec": asdict(spec), "mirror": mirror,
           "far_model": "shared", "source": "manual", "method": "lines (futsal.calib.line_anchor)",
           "H_near": H.tolist(), "H_far": H_far.tolist()}
    return cal, {"lines": lines, "points": pts}


class Window:
    """The stretch [t0, t1] of a recording as a recording of its own (its second 0 is t0), for track.track_camera."""

    def __init__(self, source, t0: float, t1: float):
        self.source, self.t0, self.duration = source, float(t0), float(t1) - float(t0)

    def frame_at(self, t):
        return self.source.frame_at(float(t) + self.t0)


def follow(source, cal: dict, t0: float, t1: float, log=lambda *_: None) -> list:
    """The segments (recording time) of the anchor `cal` followed through [t0, t1] only."""
    from futsal.calib.track import track_camera
    res = track_camera(Window(source, t0, t1), {**cal, "t_sec": float(cal["t_sec"]) - t0}, log=log)
    out = []
    for s in res["segments"]:
        s = {**s, "t0": s["t0"] + t0, "t1": s["t1"] + t0}
        if s["source"] != "unresolved":
            s["anchor_t"] = float(cal["t_sec"])
        if s.get("drift"):
            s["drift"] = [[round(t + t0, 3), dx, dy] for t, dx, dy in s["drift"]]
        out.append(s)
    return out


def gap_at(segments: list, t: float):
    """Index of the stretch without a court that holds the second t, or None."""
    for i, s in enumerate(segments):
        if s["source"] == "unresolved" and s["t0"] <= t <= s["t1"]:
            return i
    return None


def fill(segments: list, i: int, new: list) -> list:
    """`segments` with the stretch i (without a court) replaced by `new`, which lies inside it; what is left of the
    stretch on either side stays without a court, and neighbours without a court become one."""
    gap = segments[i]
    lost = {"source": "unresolved", "H_near": None, "H_far": None, "score": 0.0}
    mid = ([{**lost, "t0": gap["t0"], "t1": new[0]["t0"]}] if new[0]["t0"] > gap["t0"] + 1e-6 else []) + list(new) \
        + ([{**lost, "t0": new[-1]["t1"], "t1": gap["t1"]}] if new[-1]["t1"] < gap["t1"] - 1e-6 else [])
    out = []
    for s in segments[:i] + mid + segments[i + 1:]:
        if out and s["source"] == "unresolved" and out[-1]["source"] == "unresolved":
            out[-1] = {**out[-1], "t1": s["t1"]}
        else:
            out.append(s)
    return out


def picture(source, cfg: dict, cam: int, out: Path, tag: str, size: bool = False) -> dict:
    """The anchor of one config, its fitted lines and overlay written to `out`."""
    from futsal.calib.auto_init import median_of
    frame = median_of(source, float(cfg["t"]))
    if frame is None:
        raise SystemExit(f"no frame at {cfg['t']} s of {cfg['video']}")
    cal, found = anchor(cfg, frame, cam, size)
    view = frame.copy()
    for n, c, _ in found["lines"].values():
        d, p0 = np.array([n[1], -n[0]]), n * c
        cv2.line(view, tuple(np.int32(p0 - 3000 * d).tolist()), tuple(np.int32(p0 + 3000 * d).tolist()), (255, 0, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / f"lines_{tag}.jpg"), view, [cv2.IMWRITE_JPEG_QUALITY, 85])
    cv2.imwrite(str(out / f"anchor_{tag}.jpg"), draw_overlay(frame, np.array(cal["H_near"]), np.array(cal["H_far"]), cal["half"],
                                                             CourtSpec(**cal["spec"])), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"overlay to look at: {out / f'anchor_{tag}.jpg'}")
    cal["size"] = [frame.shape[1], frame.shape[0]]
    return cal


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    flags = {k: k in a for k in ("--track", "--more", "--size")}
    out = None
    if "--out" in a:
        out = Path(a[a.index("--out") + 1])
        del a[a.index("--out"):a.index("--out") + 2]
    a = [v for v in a if v not in flags]
    match, cam = a[0], int(a[1])
    folder = Path(match_dir(match))
    out = out or paths.data() / "runs" / "calib" / match
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((folder / f"lines_cam{cam}.json").read_text(encoding="utf-8"))
    from futsal.calib import auto_match
    source = Source(cfg["video"])
    shared = {k: cfg[k] for k in ("video", "mirror", "court", "mask") if k in cfg}
    more = [{**shared, **m} for m in cfg.get("more", ())]
    calib = folder / f"calib_cam{cam}.json"
    if flags["--more"]:
        result = json.loads(calib.read_text(encoding="utf-8"))
    else:
        cal = picture(source, cfg, cam, out, f"cam{cam}", flags["--size"])
        size = cal.pop("size")
        if not flags["--track"]:
            names, img_pts, world = auto_match.virtual_clicks(cal, size)
            cal.update(names=names, img_pts=img_pts, world=world, clicks="virtual")
            (folder / f"H_cam{cam}.json").write_text(json.dumps(cal, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"-> {folder / f'H_cam{cam}.json'}")
            return
        if cfg.get("span"):
            lost = {"source": "unresolved", "H_near": None, "H_far": None, "score": 0.0, "t0": 0.0, "t1": float(source.duration)}
            t0, t1 = max(float(cfg["span"][0]), 0.0), min(float(cfg["span"][1]), float(source.duration))
            result = {**cal, "version": 2, "segments": fill([lost], 0, follow(source, cal, t0, t1))}
        else:
            from futsal.calib.track import track_camera
            result = track_camera(source, cal, log=lambda m: None)
    for k, m in enumerate(more, 1):
        i = gap_at(result["segments"], float(m["t"]))
        if i is None:
            print(f"anchor {k} (t {m['t']} s): the court is already found there, left out")
            continue
        gap = result["segments"][i]
        t0, t1 = m.get("span", (gap["t0"], gap["t1"]))
        t0, t1 = max(float(t0), gap["t0"]), min(float(t1), gap["t1"])
        cal = picture(source, m, cam, out, f"cam{cam}_{k}", flags["--size"])
        cal.pop("size")
        result["segments"] = fill(result["segments"], i, follow(source, cal, t0, t1))
    for s in result["segments"]:
        print(f"   {s['t0']:8.1f} - {s['t1']:8.1f} s: {s['source']}, score {s.get('score', 0):.2f}, shift {s.get('shift')}"
              + (f", anchor at {s['anchor_t']:.0f} s" if "anchor_t" in s else ""))
    written, _ = auto_match.write_outputs(result, str(folder), cam)
    lost = sum(s["t1"] - s["t0"] for s in result["segments"] if s["source"] == "unresolved")
    print(f"{len(result['segments'])} stretches, the court not found in {lost:.0f} s -> {written['calib']}, {written['anchor']}")


if __name__ == "__main__":
    main()
