"""Pre-label of one clip: boxes, SAM 3 tracks and masks, joints, in one file, with the list a person has to look at.

    python research/prelabel/build.py SAM_DIR SIZE POSE_DIR POSE_MODEL OUT_DIR RUN_DIR [RUN_DIR ...]

RUN_DIR is a run of futsal.pipeline.analyze (both cameras' boxes at 10 Hz) that also has SAM 3 tracks
(research/sam3_teacher/run.py OUT SIZE RUN_DIR:cam, SIZE as there, e.g. 1008n) and joints
(research/pose_teacher/infer.py). Three labellers that fail in different ways check each other; no ground truth.

A row of the file is a person in a frame of one camera: a detector box with conf >= MIN_CONF (src 0), a weaker
detector box that a SAM 3 person is on (src 2: the detector alone was not sure, the two together are), or a SAM 3
person with no detector box at all (src 1; "on" a box is IoU >= 0.5). The weaker boxes that no SAM 3 person is on are
nobody's rows; they are kept apart (low_*), for training to leave those places out. The checks, for the people on
the court:
  mask     no SAM 3 person on a detector box: no mask, no track -> look
           a SAM 3 person without any detector box -> look (it has no joints)
  joints   a joint outside the SAM 3 mask (TOL px) is marked hidden; that is a label, not a reason to look
  cameras  the same player in the other camera (research/bev_review/measure.pairs): the rays of the foot joints
           visible in both should meet. Further apart than RAY_CM (median of those joints) -> look
  tracks   SAM 3 tracks (cut where they were away for more than GAP frames; a second track on a person who has a
           longer one is left out, see doubles) against the other camera's: a track that is paired, for >= MIN_LEN
           frames each, with two tracks of the other camera that are two people (in >= MIN_LEN frames both are on
           a detector box and the boxes are apart, see together) holds two people, or one of the two does, or the
           pairing is wrong -> look at the whole track. One track that changes person puts the tracks of the
           other camera it is paired with on the list too: they contradict each other, and which one is wrong
           is the person's call
People off the court (the bench, passers-by) are rows too, never on the list: a frame's labels have to hold
everybody in it, and what the labellers do not agree on there is left out of training instead of looked at.

Writes OUT_DIR/<match>_<window>.npz (load() reads it; the arrays are listed there) and
OUT_DIR/<match>_<window>_review.csv (camera, frame, time, row, track, reasons), and prints the size of each list.
"""
import csv
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "bev_review"))
from measure import court, load_window, pairs, window_key  # noqa: E402

from futsal.geometry.homography import calibration_at  # noqa: E402
from training.person.eval import iou_matrix  # noqa: E402


def module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rays = module("pose_compare", ROOT / "research" / "pose_teacher" / "compare.py")      # bev_review has a compare.py too
masks = module("mask_check", ROOT / "research" / "sam3_teacher" / "mask_check.py")
NAMES = module("pose_infer", ROOT / "research" / "pose_teacher" / "infer.py").NAMES

MIN_CONF, TOL, RAY_CM, GAP, MIN_LEN = 0.5, 3, 30.0, 30, 5
DOUBLE = (0.9, 0.6, 0.6)
FEET = list(range(15, 23))                                     # ankles and the six foot points
LOOK = {1: "no SAM 3 person", 2: "feet rays apart", 4: "in a track with two people of the other camera",
        8: "SAM 3 person without a detector box"}
CAMS = ("cam1", "cam2")


def tracklets(sam) -> np.ndarray:
    """Per SAM 3 row its tracklet: id * 1000 + how often the id had been away for more than GAP frames before."""
    out, last, part = np.zeros(len(sam.rows), int), {}, {}
    for i in np.argsort(sam.rows[:, 0], kind="stable"):
        fr, tid = int(sam.rows[i, 0]), int(sam.rows[i, 1])
        if fr - last.get(tid, fr) > GAP:
            part[tid] = part.get(tid, 0) + 1
        last[tid] = fr
        out[i] = tid * 1000 + part.get(tid, 0)
    return out


def doubles(sam, part: np.ndarray) -> np.ndarray:
    """SAM 3 rows of a second track on a person who has one: a tracklet that shares >= DOUBLE[0] of its frames with a
    longer one, the two boxes at IoU >= DOUBLE[2] in >= DOUBLE[1] of those frames (training.eval.sam3_gt's rule)."""
    both, same = Counter(), Counter()
    for rows in sam.by_frame.values():
        m = iou_matrix(sam.rows[rows, 2:6], sam.rows[rows, 2:6])
        for x in range(len(rows)):
            for y in range(x + 1, len(rows)):
                k = tuple(sorted((int(part[rows[x]]), int(part[rows[y]]))))
                both[k] += 1
                same[k] += m[x, y] >= DOUBLE[2]
    length = Counter(part.tolist())
    drop = set()
    for (a, b), n in sorted(both.items(), key=lambda kv: -kv[1]):
        short, long_ = (a, b) if length[a] < length[b] else (b, a)
        if long_ not in drop and n >= 3 and n / length[short] >= DOUBLE[0] and same[a, b] / n >= DOUBLE[1]:
            drop.add(short)
    return np.isin(part, list(drop))


def camera(sam, cam, kp: np.ndarray) -> dict:
    """The rows of one camera: detector boxes with their SAM 3 person, then the SAM 3 people without a box."""
    n = len(cam.conf)
    det, weak = np.flatnonzero(cam.conf >= MIN_CONF), np.flatnonzero(cam.conf < MIN_CONF)
    by, by_weak = defaultdict(list), defaultdict(list)
    for i in det:
        by[int(cam.fid[i])].append(i)
    for i in weak:
        by_weak[int(cam.fid[i])].append(i)
    part, stride = tracklets(sam), sam.info["stride"]
    twice = doubles(sam, part)
    srow, alone = np.full(n, -1), []                               # SAM 3 row of a box; SAM 3 rows without a box
    for fr, rows in sorted(sam.by_frame.items()):
        rows = [r for r in rows if not twice[r]]
        di = by.get((fr - 1) * stride, [])
        if rows and di:
            m = iou_matrix(cam.xyxy[di].astype(float), sam.rows[rows, 2:6])
            for a, i in enumerate(di):
                j = int(m[a].argmax())
                if m[a, j] >= 0.5:
                    srow[i] = rows[j]
            rows = [r for r, best in zip(rows, m.max(0)) if best < 0.5]
        wi = by_weak.get((fr - 1) * stride, [])
        if rows and wi:                                            # the weaker boxes: each SAM 3 person left takes its best
            m = iou_matrix(cam.xyxy[wi].astype(float), sam.rows[rows, 2:6])
            for b, r in enumerate(rows):
                a = int(m[:, b].argmax())
                if m[a, b] >= 0.5 and srow[wi[a]] < 0:
                    srow[wi[a]] = r
            taken = {int(srow[i]) for i in wi}
            rows = [r for r in rows if r not in taken]
        alone += rows
    weak, low = weak[srow[weak] >= 0], weak[srow[weak] < 0]
    boxes = np.r_[det, weak]                                       # the rows on a detector box: first the sure ones
    alone = np.array(alone, int)
    # the people SAM 3 has alone: a time and a place on the court from the box's bottom centre
    frame_s = np.polyfit(cam.fid[det], cam.t[det], 1)
    a_fid = (sam.rows[alone, 0].astype(int) - 1) * stride
    t_of = dict(zip(cam.fid.tolist(), cam.t.tolist()))             # the frame's own time where a detector box has it
    a_t = np.array([t_of.get(int(f), np.polyval(frame_s, f)) for f in a_fid], float)
    a_box = sam.rows[alone, 2:6]
    a_xy = np.array([calibration_at(cam.cal, float(t)).to_pitch(np.array([[(b[0] + b[2]) / 2, b[3]]]))[0]
                     for t, b in zip(a_t, a_box)]).reshape(-1, 2)
    vis = np.full((n, 23), -1, np.int8)                            # 1 inside the mask, 0 outside (hidden), -1 unknown
    for i in det[srow[det] >= 0]:
        if np.isfinite(kp[i, :, 0]).all():
            vis[i] = sam.inside(srow[i], kp[i, :, :2], TOL)
    sr = np.concatenate([srow[boxes], alone])
    xy = np.concatenate([cam.xy_raw[boxes], a_xy])
    on = np.isfinite(xy).all(1)
    on[on] = court.contains(xy[on], 0.0)
    src = np.r_[np.zeros(len(det), np.uint8), np.full(len(weak), 2, np.uint8), np.ones(len(alone), np.uint8)]
    return {"det": det, "doubles": len(set(part[twice].tolist())), "src": src,
            "frame": np.r_[cam.fid[boxes], a_fid].astype(np.int32), "t": np.r_[cam.t[boxes], a_t],
            "box": np.concatenate([cam.xyxy[boxes], a_box]).astype(np.float32),
            "conf": np.r_[cam.conf[boxes], sam.rows[alone, 6]].astype(np.float32),
            "court": on, "xy": xy.astype(np.float32), "sam": sr,
            "track": np.where(sr >= 0, part[np.maximum(sr, 0)], -1).astype(np.int32),
            "kp": np.concatenate([kp[boxes], np.full((len(alone), 23, 3), np.nan, np.float32)]).astype(np.float32),
            "vis": np.concatenate([vis[boxes], np.full((len(alone), 23), -1, np.int8)]),
            "low_frame": cam.fid[low].astype(np.int32), "low_box": cam.xyxy[low].astype(np.float32),
            "low_conf": cam.conf[low].astype(np.float32)}


def together(track: np.ndarray, step: np.ndarray, box: np.ndarray, src: np.ndarray) -> Counter:
    """{two tracks of one camera}: in how many time steps they are two people, i.e. both are on a detector box and
    the boxes are apart (IoU under DOUBLE[2]). A track that goes on as a strip of background after it lost its
    person, or sits on a person who has another track, is not a second person."""
    n = Counter()
    ok = np.flatnonzero((track >= 0) & (src == 0))
    ok = ok[np.argsort(step[ok], kind="stable")]
    for rows in np.split(ok, np.flatnonzero(np.diff(step[ok])) + 1):
        if len(rows) > 1:
            m = iou_matrix(box[rows].astype(float), box[rows].astype(float))
            for x, y in zip(*np.nonzero(np.triu(m < DOUBLE[2], 1))):
                if track[rows[x]] != track[rows[y]]:
                    n[frozenset((int(track[rows[x]]), int(track[rows[y]])))] += 1
    return n


def two_people(mine: np.ndarray, other: np.ndarray, apart: Counter) -> set:
    """Tracks of one camera that go with two people of the other. mine / other: the tracks of the pairs (both
    cameras see the player); apart: together() of the other camera."""
    c = defaultdict(Counter)
    for x, y in zip(mine, other):
        if x >= 0 and y >= 0:
            c[x][y] += 1
    bad = set()
    for t, v in c.items():
        u = [y for y, n in v.items() if n >= MIN_LEN]
        if any(apart[frozenset((x, y))] >= MIN_LEN for i, x in enumerate(u) for y in u[i + 1:]):
            bad.add(t)
    return bad


def steps(t: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(t) * 10).astype(int)


def build(run: Path, sam_dir: Path, size: str, pose: Path, model: str) -> tuple[dict, dict]:
    """(arrays of the file, numbers to print) of one run."""
    s, _, cams = load_window(run)
    key = f"{run.parent.name}_{run.name}"
    a, b = cams["cam1"], cams["cam2"]
    pr = pairs(a, b)
    kps = [np.load(pose / f"{key}_{model}_{c}.npy") for c in CAMS]
    sams = [masks.Sam(sam_dir / f"{key}_{c}_sam3_{size}") for c in CAMS]
    per = [camera(sam, cam, kp) for sam, cam, kp in zip(sams, (a, b), kps)]
    row = []                                                       # box index of the detection file -> row
    for cam, p in zip((a, b), per):
        r = np.full(len(cam.conf), -1)
        r[p["det"]] = np.arange(len(p["det"]))
        row.append(r)
    pr = np.column_stack([row[0][pr[:, 0]], row[1][pr[:, 1]]])
    # the two cameras on the pairs: the foot joints both see
    C = [rays.centre_from_calibration(calibration_at(c.cal, float(np.median(c.t))))[0] for c in (a, b)]
    p1 = rays.floor_points(a, per[0]["det"][pr[:, 0]], kps[0])
    p2 = rays.floor_points(b, per[1]["det"][pr[:, 1]], kps[1])
    _, D = rays.meet(C[0], p1, C[1], p2)
    seen = (per[0]["vis"][pr[:, 0]] == 1) & (per[1]["vis"][pr[:, 1]] == 1) & np.isfinite(D).all(-1)
    d = np.where(seen, np.linalg.norm(D, axis=-1), np.nan)[:, FEET] * 100
    foot = np.array([np.median(r[np.isfinite(r)]) if np.isfinite(r).any() else np.nan for r in d], np.float32)
    apart = foot > RAY_CM
    t1, t2 = per[0]["track"][pr[:, 0]], per[1]["track"][pr[:, 1]]
    two = [together(p["track"], steps(p["t"]), p["box"], p["src"]) for p in per]
    split = [two_people(t1, t2, two[1]), two_people(t2, t1, two[0])]
    out = {}
    for k, (c, p, sam) in enumerate(zip(CAMS, per, sams)):
        n = len(p["src"])
        p["pair"], p["ray_cm"] = np.full(n, -1, np.int32), np.full(n, np.nan, np.float32)
        p["pair"][pr[:, k]], p["ray_cm"][pr[:, k]] = pr[:, 1 - k], foot
        far = np.zeros(n, bool)
        far[pr[apart, k]] = True
        look = (1 * ((p["src"] == 0) & (p["track"] < 0)) | 2 * far | 4 * np.isin(p["track"], list(split[k]))
                | 8 * (p["src"] == 1))
        p["look"] = np.where(p["court"], look, 0).astype(np.uint8)
        got = np.flatnonzero(p["sam"] >= 0)
        sizes = np.zeros(n, np.int64)
        sizes[got] = sam.off[p["sam"][got] + 1] - sam.off[p["sam"][got]]
        p["mbox"] = np.zeros((n, 4), np.int32)
        p["mbox"][got] = sam.rows[p["sam"][got], 2:6].astype(np.int32)
        p["moff"] = np.concatenate([[0], np.cumsum(sizes)])
        p["mbits"] = (np.concatenate([sam.bits[sam.off[j]:sam.off[j + 1]] for j in p["sam"][got]])
                      if len(got) else np.zeros(0, np.uint8))
        for name in ("src", "frame", "t", "box", "conf", "court", "xy", "track", "kp", "vis", "pair", "ray_cm", "look",
                     "mbox", "moff", "mbits", "low_frame", "low_box", "low_conf"):
            out[f"{c}_{name}"] = p[name]
    out["meta"] = np.array(json.dumps({
        "match": run.parent.name, "window": run.name, "window_cam1_s": s["window_cam1_s"], "rate_hz": s["rate_hz"],
        "videos": {c: Path(v).name for c, v in s["inputs"]["videos"].items()}, "offsets": s["offsets"],
        "detector": s["detection"], "sam3": {c: sam.info for c, sam in zip(CAMS, sams)}, "sam3_size": size,
        "pose": model, "joints": NAMES, "look": LOOK,
        "limits": {"min_conf": MIN_CONF, "mask_tol_px": TOL, "ray_cm": RAY_CM, "gap_frames": GAP, "min_len": MIN_LEN,
                   "double": DOUBLE}}))
    # what to print
    people = [p["court"] for p in per]
    n = sum(int(x.sum()) for x in people)
    why = Counter()
    for p in per:
        for bit, text in LOOK.items():
            why[text] += int((p["look"] & bit > 0).sum())
    hidden = np.concatenate([p["vis"][p["court"] & (p["vis"][:, 0] >= 0)] == 0 for p in per])
    tr = [set(p["track"][p["court"] & (p["track"] >= 0)].tolist()) for p in per]
    clean = sum(1 for p, ts in zip(per, tr) for t in ts if not p["look"][p["track"] == t].any())
    stats = {"key": window_key(run), "people": n, "paired": 2 * len(pr) / n, "foot_seen": float(np.isfinite(foot).mean()),
             "ray_cm": float(np.nanmedian(foot)), "apart": float(apart.sum() / max(np.isfinite(foot).sum(), 1)),
             "hidden": float(hidden.mean()), "hidden_feet": float(hidden[:, FEET].mean()),
             "all_visible": float((~hidden.any(1)).mean()), "look": sum(int((p["look"] > 0).sum()) for p in per) / n,
             "why": dict(why), "tracks": [len(t) for t in tr], "split": len(split[0]) + len(split[1]), "clean": clean,
             "off_court": sum(int((~x).sum()) for x in people), "doubles": sum(p["doubles"] for p in per),
             "weak": [sum(int(((p["src"] == 2) & (p["court"] == on)).sum()) for p in per) for on in (True, False)],
             "low": sum(len(p["low_frame"]) for p in per)}
    return out, stats


def load(path: Path) -> tuple[dict, dict]:
    """(meta, {camera: arrays}) of a pre-label file. Per camera, one row per person and frame:
      src     0 detector box, 2 a weaker one with a SAM 3      frame   frame of the video window (0 = its start)
              person on it, 1 SAM 3 person without a box
      t       camera clock, s                                  box     x1, y1, x2, y2, px
      conf    the detector's (src 0, 2) or SAM 3's (src 1)     court   the foot point is on the court
      xy      foot point on the court, m                       track   SAM 3 tracklet, -1 none
      kp      23 joints: x, y, the pose model's score          vis     per joint 1 in the mask, 0 hidden, -1 unknown
      pair    row of the same player in the other camera, -1   ray_cm  how far the foot rays of the pair are apart
      look    bits of meta["look"]: why a person has to look   mask(i) the SAM 3 mask inside mbox[i], or None
    and low_frame, low_box, low_conf: the detector boxes under MIN_CONF that no SAM 3 person is on (not rows)."""
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    cams = {}
    for c in CAMS:
        d = {k[len(c) + 1:]: z[k] for k in z.files if k.startswith(c + "_")}

        def mask(i, d=d):
            x1, y1, x2, y2 = d["mbox"][i]
            if d["moff"][i + 1] == d["moff"][i]:
                return None
            return np.unpackbits(d["mbits"][d["moff"][i]:d["moff"][i + 1]])[:(y2 - y1) * (x2 - x1)].reshape(y2 - y1, x2 - x1).astype(bool)
        d["mask"] = mask
        cams[c] = d
    return meta, cams


def review(path: Path, out: dict):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["camera", "frame", "time_s", "row", "track", "why", "x1", "y1", "x2", "y2"])
        for c in CAMS:
            for i in np.flatnonzero(out[f"{c}_look"]):
                why = "; ".join(text for bit, text in LOOK.items() if out[f"{c}_look"][i] & bit)
                w.writerow([c, int(out[f"{c}_frame"][i]), f"{out[f'{c}_t'][i]:.2f}", int(i), int(out[f"{c}_track"][i]), why,
                            *(f"{v:.0f}" for v in out[f"{c}_box"][i])])


def main():
    sam_dir, size, pose, model, dst = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4], Path(sys.argv[5])
    dst.mkdir(parents=True, exist_ok=True)
    for run in map(Path, sys.argv[6:]):
        out, s = build(run, sam_dir, size, pose, model)
        stem = dst / f"{run.parent.name}_{run.name}"
        np.savez_compressed(f"{stem}.npz", **out)
        review(Path(f"{stem}_review.csv"), out)
        n = s["people"]
        print(f"{s['key']}: {n} people on the court (rows of both cameras; {s['off_court']} more off it), SAM 3 at {size}\n"
              f"   weaker detector boxes  conf under {MIN_CONF}: with a SAM 3 person on them {s['weak'][0]} on the court and "
              f"{s['weak'][1]} off it (rows); with none {s['low']} (kept apart)\n"
              f"   seen by both cameras   {s['paired']:.3f} of the people; a foot joint visible in both for {s['foot_seen']:.3f} "
              f"of the pairs, rays apart {s['ray_cm']:.0f} cm (median), > {RAY_CM:.0f} cm for {s['apart']:.3f}\n"
              f"   joints marked hidden   {s['hidden']:.3f} of all joints, {s['hidden_feet']:.3f} of the foot joints; "
              f"people with every joint visible {s['all_visible']:.3f}\n"
              f"   to look at             {s['look']:.3f} of the people | "
              + "  ".join(f"{k} {v} ({v / n:.3f})" for k, v in s["why"].items()) + "\n"
              f"   tracks                 {sum(s['tracks'])} SAM 3 tracks (cam1 {s['tracks'][0]}, cam2 {s['tracks'][1]}); "
              f"with two people of the other camera {s['split']}; with nothing to look at {s['clean']}; "
              f"second tracks on one person left out {s['doubles']}", flush=True)


if __name__ == "__main__":
    main()
