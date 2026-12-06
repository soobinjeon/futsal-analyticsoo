"""A calibration carried over to the stretches where the camera was turned (12/1: a phone at the fence beside the goal
that was pushed round about 25 times in 2 h 24 min).

    python -m futsal.calib.chain MATCH CAM [--step 20] [--min-score 0.3] [--keep 0.7] [--redo T [T ...]]

track.py follows a camera that slides by a few pixels: it measures a shift of the picture. A camera that is turned or
zoomed on the spot it stands on changes the picture by a homography K2 R K1^-1 (a rotation and two focal lengths, five
numbers), the same for everything it sees, near or far. So for every stretch that calib_camCAM.json has without a court:

  1. the stretch is cut into placements: runs of samples (every --step seconds) whose background does not move,
     their ends found to a second by halving;
  2. for a placement, the background's features (SIFT, as track.describe) are matched with a frame of the nearest
     stretches that have a court; the rotation and focal lengths are fitted to the matches (not a free homography:
     the features are mostly buildings at the top of the picture, and a free one is wrong at the bottom, where the
     court is);
  3. the court carried over by it is fitted to the white lines (track.refit); it is taken when the fit did not
     have to move it by more than MAX_MOVE px and the white lines are under it and not beside it: the share of the
     court's lines that lie on white (track.line_score) is at least MIN_SCORE, at least KEEP of the share in the
     stretch it was carried from, and SHARP times what is left when the court is pushed 30 px aside. A camera that
     was carried to another spot fails here (the far background shows a turn, the court near the camera is elsewhere)
     and stays without a court, for an anchor by hand (line_anchor's "more");
  4. the placement becomes a stretch with that court, and a reference for the next ones, so a chain of turns is
     followed step by step. The slow slide inside it is measured as for any stretch (track.measure_drift).

The score alone does not tell: 12/1 cam1 behind the fence has 0.3 to 0.4 for the right court (thin far lines, the
lens bends them) where track.py wants 0.4, and a likeness elsewhere reaches 0.36. Pushed aside, the right court
falls to 0.06 - 0.13 (a third or less), a wrong one stays as it is (measured: right 3.2 - 4.8 times, wrong 0.8 - 2.4).
A court that slid along its long lines still has them under it and is sharp too; it has lost the other lines, which
is what KEEP and MAX_MOVE are for.

Segments made here have "source": "tracked", "via": "features" and "anchor_t" (the second the court was carried to).
--min-score and --keep lower MIN_SCORE and KEEP for a run, which only works on what is still without a court: for a
placement that was looked at and is right where it counts (12/1 cam1, 3316 - 4429 s: the camera turned towards the
fence, its own sideline out of the picture, goal line and halfway line under the court, the near arc 20 px beside
it; 0.23). SHARP and MAX_MOVE stay.

--redo T: the stretch that holds the second T loses its court first and gets it back from its neighbours as above.
For a stretch whose court lies on the white lines and is still wrong, which only the other camera can tell
(research/ball3d/calib_check.py: the two cameras' rays of the ball pass 15 cm from one another where they pass at
3 - 4 cm in the stretch before). 12/3 cam2 from 2697 s: the anchor by lines (line_anchor) had the far end of the
halfway line from two lines that are both nearly level in the picture, so its place along them was loose, and the
court was about 10 px to the side in the middle of the picture, where every line is level and none shows it. The
stretch before it (the same anchor followed and fitted to all lines by track.py) agreed with cam1; carried over
the turn it gives 3 cm here too. When the redone stretch holds the calibration's own frame (t_sec), the file's
single-frame H_near / H_far are replaced by the stretch's as well.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from futsal.calib import line_anchor
from futsal.calib.core import Source, front_facing, in_half, match_dir
from futsal.calib.court import spec_of
from futsal.calib.court_map import drift_at
from futsal.calib.refine import CIRCLE_PAD, FAR_MARGIN, project, sample_model
from futsal.calib.track import TrackConfig, describe, line_score, measure_drift, refit, to_ridge, translation

MIN_MATCHES = 40                  # matches that agree with one turn of the camera
MAX_RMS = 2.5                     # px: how well they must agree
MAX_MOVE = 6.0                    # px: how far the fit to the white lines may move the court that was carried over
MIN_SCORE, SHARP, ASIDE = 0.3, 3.0, 30.0   # the court's lines on white: at least this share, this many times the share ASIDE px away
KEEP = 0.7                        # and this much of the share in the stretch the court was carried from
WHEN = (0.5, 0.2, 0.8)            # where in a placement the court is fitted: the middle, or when people stand on the lines there
STILL = (4.0, 0.01, 0.3)          # a placement: the background within 4 px, 1 % in scale and 0.3 deg of its first sample


def matches(a, b) -> tuple:
    """Matched feature points (pa, pb) of two describe() results, by the ratio test."""
    if a is None or b is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    pairs = cv2.BFMatcher().knnMatch(a[1], b[1], k=2)
    good = [m for m in pairs if len(m) == 2 and m[0].distance < 0.7 * m[1].distance]
    return a[0][[m[0].queryIdx for m in good]], b[0][[m[0].trainIdx for m in good]]


def still(a, b) -> bool:
    """The camera stands as it stood: the background of b is where it is in a."""
    pa, pb = matches(a, b)
    if len(pa) < 20:
        return False
    A, inl = cv2.estimateAffinePartial2D(pa, pb, ransacReprojThreshold=4.0)
    if A is None or int(inl.sum()) < 20:
        return False
    c = np.array([960.0, 540.0])
    d = A[:, :2] @ c + A[:, 2] - c
    return bool(np.hypot(*d) <= STILL[0] and abs(np.hypot(A[0, 0], A[1, 0]) - 1) <= STILL[1]
                and abs(np.degrees(np.arctan2(A[1, 0], A[0, 0]))) <= STILL[2])


def edge(seen, ref, inside: float, outside: float, eps: float = 1.0) -> float:
    """The last second towards `outside` at which the camera still stands as in `ref` (it does at `inside`)."""
    while abs(outside - inside) > eps:
        mid = (inside + outside) / 2
        if still(ref, seen(mid)):
            inside = mid
        else:
            outside = mid
    return float(inside)


def placements(source, t0: float, t1: float, step: float = 20.0) -> list:
    """[(first, last second)] of the stretches of [t0, t1] during which the camera stands still: runs of two or more
    samples (every `step` seconds) whose background stays where it is in the run's first sample."""
    def seen(t):
        return describe(source.frame_at(float(t)))
    times = [float(t) for t in np.arange(t0, t1 - 0.5, step)] + [float(t1) - 0.5]
    out, ref, first, last, n = [], None, None, None, 0
    for t in times:
        d = seen(t)
        if ref is not None and still(ref, d):
            last, n = t, n + 1
            continue
        begin = t
        if ref is not None:
            end = edge(seen, ref, last, t)
            if n >= 2:
                out.append((first, end))
            begin = edge(seen, d, t, end) if d is not None else t
        ref, first, last, n = d, begin, t, 1
    if n >= 2:
        out.append((first, last))
    return out


def turn(pa: np.ndarray, pb: np.ndarray, size: tuple):
    """The homography picture a -> picture b of a camera turned and zoomed on its spot (K2 R K1^-1, the principal
    point at the picture's centre), fitted to the matches; (M, matches that agree, their rms in px) or None."""
    if len(pa) < MIN_MATCHES:
        return None
    M0, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 4.0)
    if M0 is None or int(inl.sum()) < MIN_MATCHES:
        return None
    keep = inl.ravel() > 0
    c = np.array([size[0] / 2, size[1] / 2])
    a, b = pa[keep].astype(float) - c, pb[keep].astype(float) - c

    def M_of(p):
        R = cv2.Rodrigues(np.asarray(p[:3], float))[0]
        return np.diag([p[4], p[4], 1.0]) @ R @ np.diag([1 / p[3], 1 / p[3], 1.0])

    def f(p):
        q = np.c_[a, np.ones(len(a))] @ M_of(p).T
        return (q[:, :2] / q[:, 2:] - b).ravel()
    best = None
    for f0 in (700.0, 1400.0):                                   # a phone's wide and main lens at 1920 px
        sol = least_squares(f, [0, 0, 0, f0, f0], loss="soft_l1", f_scale=2.0, bounds=([-1, -1, -1, 300, 300], [1, 1, 1, 6000, 6000]))
        r = f(sol.x).reshape(-1, 2)
        ok = np.linalg.norm(r, axis=1) < 3 * MAX_RMS
        rms = float(np.sqrt((r[ok] ** 2).sum(1).mean())) if ok.any() else 99.0
        if best is None or (int(ok.sum()), -rms) > (best[1], -best[2]):
            best = (sol.x, int(ok.sum()), rms)
    if best[1] < MIN_MATCHES or best[2] > MAX_RMS:
        return None
    T = np.array([[1, 0, c[0]], [0, 1, c[1]], [0, 0, 1.0]])
    return T @ M_of(best[0]) @ np.linalg.inv(T), best[1], best[2]


def sharp(ridge: np.ndarray, G: np.ndarray, pts: np.ndarray) -> tuple:
    """(share of the court's lines on white, the same with the court pushed ASIDE px away: median of eight ways)."""
    aside = [line_score(ridge, translation(ASIDE * np.cos(a), ASIDE * np.sin(a)) @ G, pts) for a in np.arange(8) * np.pi / 4]
    return line_score(ridge, G, pts), float(np.median(aside))


def carry(source, result: dict, seg: dict, t: float, log=lambda *_: None):
    """The court of the stretch `seg` carried to the second t of the recording: (H_near, H_far, score) or None."""
    spec, half = spec_of(result), result["half"]
    model = sample_model(spec)
    near = model[in_half(model, half, "near", margin=spec.center_r + CIRCLE_PAD)]
    far = model[in_half(model, half, "far", margin=FAR_MARGIN)]
    if seg.get("via") == "features":                                 # where its court was fitted
        t_ref = float(seg["anchor_t"])
    else:
        t_ref = float(np.clip(t, seg["t0"] + 2.0, seg["t1"] - 2.0)) if seg["t1"] - seg["t0"] > 4 else (seg["t0"] + seg["t1"]) / 2
    a, b = source.frame_at(t_ref), source.frame_at(t)
    if a is None or b is None:
        return None
    found = turn(*matches(describe(a), describe(b)), (b.shape[1], b.shape[0]))
    if found is None:
        return None
    M, n, rms = found
    slid = translation(*drift_at(seg, t_ref)[0])
    G_near = M @ slid @ front_facing(np.linalg.inv(np.array(seg["H_near"], float)))
    G_far = M @ slid @ front_facing(np.linalg.inv(np.array(seg["H_far"], float)))
    frames = [f for f in (source.frame_at(t + d) for d in (-4.0, -2.0, 0.0, 2.0, 4.0)) if f is not None]
    frame = np.median(np.stack(frames), axis=0).astype(np.uint8)
    H_near, H_far, _ = refit(frame, G_near, G_far, near, far, None, None, result.get("far_model", "shared"), spec, half)
    G_new = front_facing(np.linalg.inv(H_near))
    before, depth = project(G_near, near)
    after = project(G_new, near)[0]
    seen = (depth > 0) & (before[:, 0] >= 0) & (before[:, 0] < b.shape[1]) & (before[:, 1] >= 0) & (before[:, 1] < b.shape[0])
    moved = float(np.median(np.linalg.norm(after - before, axis=1)[seen])) if seen.sum() > 50 else 99.0
    score, aside = sharp(to_ridge(frame), G_new, near)
    log(f"      from {t_ref:.0f} s: {n} matches (rms {rms:.1f} px), white lines {score:.2f} ({aside:.2f} pushed aside), fit moved {moved:.1f} px")
    if score < max(MIN_SCORE, KEEP * float(seg.get("score") or 0.0), SHARP * aside) or moved > MAX_MOVE:
        return None
    return H_near / H_near[2, 2], H_far / H_far[2, 2], score


def nearest(segments: list, t: float, n: int = 3) -> list:
    """The n stretches with a court that are nearest in time to the second t."""
    done = [s for s in segments if s["source"] != "unresolved"]
    return sorted(done, key=lambda s: max(s["t0"] - t, t - s["t1"], 0.0))[:n]


def forget(result: dict, times) -> list:
    """The stretches of `result` that hold one of the seconds `times` are left without a court; they are returned."""
    gone = [s for s in result["segments"] if s["source"] != "unresolved" and any(s["t0"] <= t < s["t1"] for t in times)]
    for s in gone:
        for k in ("via", "anchor_t", "shift", "drift"):
            s.pop(k, None)
        s.update(source="unresolved", H_near=None, H_far=None, score=0.0)
    return gone


def chain(source, result: dict, step: float = 20.0, log=print) -> dict:
    """`result` (calib_cam<N>.json) with the stretches without a court filled where the camera was only turned."""
    places = []
    for s in result["segments"]:
        if s["source"] == "unresolved":
            places += placements(source, s["t0"], s["t1"], step)
    log(f"{len(places)} placements in the stretches without a court")
    todo, made = places, []
    while todo:
        left = []
        for a, b in todo:
            i = line_anchor.gap_at(result["segments"], (a + b) / 2)
            if i is None:
                continue
            gap = result["segments"][i]
            log(f"   placement {a:.0f} - {b:.0f} s")
            tries = [(t, ref) for t in (a + k * (b - a) for k in WHEN) for ref in nearest(result["segments"], t)]
            for t, ref in tries:
                got = carry(source, result, ref, t, log)
                if got is None:
                    continue
                new = {"t0": max(a, gap["t0"]), "t1": min(b, gap["t1"]), "source": "tracked", "via": "features", "anchor_t": t,
                       "H_near": got[0].tolist(), "H_far": got[1].tolist(), "score": got[2]}
                result["segments"] = line_anchor.fill(result["segments"], i, [new])
                made.append(new)
                break
            else:
                left.append((a, b))
        if len(left) == len(todo):
            break
        todo = left
    measure_drift(source, {**result, "segments": made}, TrackConfig(min_score=MIN_SCORE))   # the dicts are the result's own
    return result


def main(argv=None):
    global MIN_SCORE, KEEP
    a = list(sys.argv[1:] if argv is None else argv)
    opt = {"--step": 20.0, "--min-score": MIN_SCORE, "--keep": KEEP}
    for k in opt:
        if k in a:
            opt[k] = float(a[a.index(k) + 1])
            del a[a.index(k):a.index(k) + 2]
    step, MIN_SCORE, KEEP = opt["--step"], opt["--min-score"], opt["--keep"]
    redo = []
    if "--redo" in a:
        i = a.index("--redo")
        redo, a = [float(x) for x in a[i + 1:]], a[:i]
    match, cam = a[0], int(a[1])
    folder = Path(match_dir(match))
    result = json.loads((folder / f"calib_cam{cam}.json").read_text(encoding="utf-8"))
    from futsal.calib import auto_match
    for s in forget(result, redo):
        print(f"   {s['t0']:8.1f} - {s['t1']:8.1f} s: its court is left out and looked for again")
    result = chain(Source(result["video"]), result, step, log=lambda m: print(m, flush=True))
    own = [s for s in result["segments"] if s.get("via") and s["t0"] <= float(result.get("t_sec", -1.0)) < s["t1"]] if redo else []
    if own:                                                          # the single-frame calibration follows its stretch
        result.update(H_near=own[0]["H_near"], H_far=own[0]["H_far"])
    for s in result["segments"]:
        print(f"   {s['t0']:8.1f} - {s['t1']:8.1f} s: {s['source']}, score {s.get('score', 0):.2f}" + (f", carried to {s['anchor_t']:.0f} s" if s.get("via") else ""))
    written, _ = auto_match.write_outputs(result, str(folder), cam)
    lost = sum(s["t1"] - s["t0"] for s in result["segments"] if s["source"] == "unresolved")
    print(f"{len(result['segments'])} stretches, the court not found in {lost:.0f} s -> {written['calib']}")


if __name__ == "__main__":
    main()
