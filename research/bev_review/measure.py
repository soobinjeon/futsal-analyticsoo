"""BEV review (docs/bev-review.md), step 1: where the two cameras put the same player on the court.

    python research/bev_review/measure.py OUT_DIR RUN_DIR [RUN_DIR ...]

RUN_DIR: an analysis run (python -m futsal.pipeline.analyze ... --no-video) with det_cam1/2.json and summary.json.
Boxes are put on the grid as the pipeline does (boxes.build_cam_boxes with the match calibration), then the players
seen by both cameras at once are paired with align.matched_pairs' rule (Hungarian on distance - 0.5 ReID, kept when
< 2.5 m apart, ReID > 0.7 and mutual nearest), keeping the box indices. Per window it prints the raw gap cam2 - cam1,
the gap after the pipeline's cubic alignment (align._fit both ways, each camera moved half way, as align_cameras)
and the in-court boxes cut by the frame edge. Writes OUT_DIR/report.json (per window, with the cubic coefficients)
and OUT_DIR/pairs.npy (per pair: positions, box size, the ground step of 1 px down the image) for foot_fit.py and
compare.py.
"""
import json
import sys
from pathlib import Path

import numpy as np

from futsal.detect import person as detect
from futsal.geometry.court import Court
from futsal.geometry.homography import calibration_at
from futsal.pipeline.match import load_team_calibration
from futsal.track.align import _assignment, _fit, aligned
from futsal.track.boxes import COURT_MARGIN_M, build_cam_boxes

court = Court()
CELL = 4.0
NX, NY = int(court.length / CELL), int(court.width / CELL)


def window_key(run: Path) -> str:
    return f"{run.parent.name}/{run.name}"                 # <match>/<start>-<duration>


def load_window(run: Path):
    """(summary, start on cam1's clock, {camera: CamBoxes}) of a run folder, xy_raw straight from the calibration."""
    s = json.loads((run / "summary.json").read_text())
    start = s["window_cam1_s"][0]
    cams = {}
    for i, (n, v) in enumerate(s["inputs"]["videos"].items()):
        d, _ = detect.load(str(run / f"det_{n}.json"))
        cal = load_team_calibration(i + 1, v, log=lambda m: None)
        off, drift = s["offsets"][n]
        cams[n] = build_cam_boxes(n, d, cal, off - start, drift, 0.0, 10.0, court, (1920, 1080))
    return s, start, cams


def pairs(a, b, min_conf=0.5, max_d=2.5, min_sim=0.7):
    """(ia, ib) box indices of the same player in both cameras (align.matched_pairs' rule)."""
    ina, inb = court.contains(a.xy_raw, COURT_MARGIN_M), court.contains(b.xy_raw, COURT_MARGIN_M)
    out = []
    for k in sorted(set(a.by_k) & set(b.by_k)):
        ia, ib = a.by_k[k], b.by_k[k]
        ia = ia[(a.conf[ia] >= min_conf) & ina[ia]]
        ib = ib[(b.conf[ib] >= min_conf) & inb[ib]]
        if not len(ia) or not len(ib):
            continue
        D = np.linalg.norm(a.xy_raw[ia][:, None] - b.xy_raw[ib][None], axis=2)
        S = a.reid[ia] @ b.reid[ib].T
        r, c = _assignment(D - 0.5 * S)
        for i, j in zip(r, c):
            if D[i, j] < max_d and S[i, j] > min_sim and D[i].argmin() == j and D[:, j].argmin() == i:
                out.append((ia[i], ib[j]))
    return np.array(out, int).reshape(-1, 2)


def step_down(cam, idx):
    """Ground move (m, x / y) of each box's foot point when it goes 1 px down the image, i.e. towards the camera."""
    out = np.full((len(idx), 2), np.nan)
    for i, (uv, t) in enumerate(zip(cam.foot[idx], cam.t[idx])):
        g = calibration_at(cam.cal, float(t)).to_pitch(np.array([uv, uv + [0, 1.0]]))
        out[i] = g[1] - g[0]
    return out


def cells(xy):
    cx = np.clip((xy[:, 0] // CELL).astype(int), 0, NX - 1)
    cy = np.clip((xy[:, 1] // CELL).astype(int), 0, NY - 1)
    return cx, cy


def edge_cut(cam):
    """(in-court boxes touching the bottom edge, touching the left / right edge, in-court boxes)."""
    inc = court.contains(cam.xy_raw, 0.0)
    x1, _, x2, y2 = cam.xyxy.T
    return int(((y2 >= 1080 - 2) & inc).sum()), int((((x1 <= 1) | (x2 >= 1920 - 2)) & inc).sum()), int(inc.sum())


def med(v):
    return round(float(np.median(np.linalg.norm(v, axis=1))), 3)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    report, rows = {}, []
    for run in map(Path, sys.argv[2:]):
        s, start, cams = load_window(run)
        a, b = cams["cam1"], cams["cam2"]
        pr = pairs(a, b)
        Q, P = a.xy_raw[pr[:, 0]], b.xy_raw[pr[:, 1]]          # cam1, cam2
        d = P - Q
        Wba, Wab = _fit(P, Q, court), _fit(Q, P, court)       # as align.align_cameras
        da = aligned(P, Wba, court) - aligned(Q, Wab, court)
        g1, g2 = step_down(a, pr[:, 0]), step_down(b, pr[:, 1])
        w = {"match": run.parent.name, "start": start, "pairs": len(pr),
             "raw_median_m": med(d), "raw_p90_m": round(float(np.percentile(np.linalg.norm(d, axis=1), 90)), 3),
             "raw_mean_vec_m": np.round(d.mean(0), 3).tolist(),
             "aligned_median_m": med(da), "aligned_p90_m": round(float(np.percentile(np.linalg.norm(da, axis=1), 90)), 3),
             "edge_cut": {"cam1": edge_cut(a), "cam2": edge_cut(b)},
             "coef": {"cam1": Wab.tolist(), "cam2": Wba.tolist()}}
        report[window_key(run)] = w
        rows.append({"key": window_key(run), "start": start, "Q": Q, "P": P, "mid": (P + Q) / 2, "d": d, "da": da,
                     "h1": a.h[pr[:, 0]], "h2": b.h[pr[:, 1]], "g1": g1, "g2": g2,
                     "t1": g1 / np.linalg.norm(g1, axis=1, keepdims=True), "t2": g2 / np.linalg.norm(g2, axis=1, keepdims=True)})
        print(f"{window_key(run)}: pairs {len(pr)}, gap raw median {w['raw_median_m']} m (p90 {w['raw_p90_m']}, "
              f"mean cam2 - cam1 {w['raw_mean_vec_m']}), after the cubic {w['aligned_median_m']} m (p90 {w['aligned_p90_m']}); "
              f"edge-cut boxes (bottom, side, all in court) cam1 {w['edge_cut']['cam1']} cam2 {w['edge_cut']['cam2']}",
              flush=True)
    np.save(out / "pairs.npy", np.array(rows, dtype=object), allow_pickle=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
