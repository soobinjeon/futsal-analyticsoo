"""How much of a pre-label would a person have to look at? (docs/redesign.md, data engine; no ground truth)

    python research/prelabel/audit.py SAM_DIR SIZE POSE_DIR POSE_MODEL RUN_DIR [RUN_DIR ...]

For a run of futsal.pipeline.analyze that also has SAM 3 tracks (research/sam3_teacher/run.py, SIZE as there, e.g.
1008n) and joints (research/pose_teacher/infer.py), every detector box on the court (conf >= MIN_CONF) is a person
to label: box, 23 joints, the SAM 3 track it belongs to. Three labellers check each other:
  mask     no SAM 3 person on the box (IoU < 0.5): no mask, no track -> look
  joints   a joint outside the SAM 3 mask (TOL px) is marked hidden; that is a label, not a reason to look
  cameras  the same player in the other camera (research/bev_review/measure.pairs): the rays of the foot joints
           visible in both should meet. Further apart than RAY_CM (median of those joints) -> look
  tracks   SAM 3 tracks (cut where they were away for more than GAP frames) against the other camera's: a track
           that is paired, for >= MIN_LEN frames each, with two tracks of the other camera that exist at the same
           time (two people there) holds two people, or the pairing is wrong -> look at the track
Prints the share of people that pass everything and the size of each list.
"""
import importlib.util
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "bev_review"))
from measure import court, load_window, pairs, window_key  # noqa: E402

from futsal.detect import person as detect  # noqa: E402
from futsal.geometry.homography import calibration_at  # noqa: E402
from training.person.eval import iou_matrix  # noqa: E402


def module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rays = module("pose_compare", ROOT / "research" / "pose_teacher" / "compare.py")      # bev_review has a compare.py too
masks = module("mask_check", ROOT / "research" / "sam3_teacher" / "mask_check.py")

MIN_CONF, TOL, RAY_CM, GAP, MIN_LEN = 0.5, 3, 30.0, 30, 5
FEET = list(range(15, 23))                                     # ankles and the six foot points


def camera(sam, dets, kp: np.ndarray, people: np.ndarray):
    """Per box of the detection file: its SAM 3 track (-1: none; cut at gaps) and which joints are inside the mask."""
    by = defaultdict(list)
    for i in np.flatnonzero(people):
        by[dets[i].frame].append(i)
    track, inside, last, part = np.full(len(dets), -1), np.zeros((len(dets), 23), bool), {}, {}
    for fr, rows in sorted(sam.by_frame.items()):
        di = by.get((fr - 1) * sam.info["stride"], [])
        if not di:
            continue
        m = iou_matrix(np.array([dets[i].box for i in di], float), sam.rows[rows, 2:6])
        for a, i in enumerate(di):
            j = int(m[a].argmax())
            if m[a, j] < 0.5:
                continue
            tid = int(sam.rows[rows[j], 1])
            if fr - last.get(tid, fr) > GAP:
                part[tid] = part.get(tid, 0) + 1
            last[tid] = fr
            track[i] = tid * 1000 + part.get(tid, 0)
            if np.isfinite(kp[i, :, 0]).all():
                inside[i] = sam.inside(rows[j], kp[i, :, :2], TOL)
    return track, inside


def main():
    sam_dir, size, pose, model = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4]
    for run in map(Path, sys.argv[5:]):
        _, _, cams = load_window(run)
        a, b = cams["cam1"], cams["cam2"]
        pr = pairs(a, b)
        C = [rays.centre_from_calibration(calibration_at(c.cal, float(np.median(c.t))))[0] for c in (a, b)]
        per = []
        for name, cam in (("cam1", a), ("cam2", b)):
            dets, _ = detect.load(str(run / f"det_{name}.json"))
            kp = np.load(pose / f"{run.parent.name}_{run.name}_{model}_{name}.npy")
            people = (cam.conf >= MIN_CONF) & court.contains(cam.xy_raw, 0.0)
            sam = masks.Sam(sam_dir / f"{run.parent.name}_{run.name}_{name}_sam3_{size}")
            track, inside = camera(sam, dets, kp, people)
            per.append({"cam": cam, "kp": kp, "people": people, "track": track, "inside": inside})
        # the two cameras on the pairs
        p1, p2 = rays.floor_points(a, pr[:, 0], per[0]["kp"]), rays.floor_points(b, pr[:, 1], per[1]["kp"])
        _, D = rays.meet(C[0], p1, C[1], p2)
        seen = per[0]["inside"][pr[:, 0]] & per[1]["inside"][pr[:, 1]] & np.isfinite(D).all(-1)
        d = np.where(seen, np.linalg.norm(D, axis=-1), np.nan)[:, FEET] * 100
        foot = np.array([np.median(r[np.isfinite(r)]) if np.isfinite(r).any() else np.nan for r in d])   # NaN: no foot
                                                                                                        # joint visible in both
        apart = foot > RAY_CM
        # tracks that go with two people of the other camera: two of its tracks that exist at the same time
        t1, t2 = per[0]["track"][pr[:, 0]], per[1]["track"][pr[:, 1]]
        both = (t1 >= 0) & (t2 >= 0)
        split = []
        for mine, other, o in ((t1, t2, per[1]), (t2, t1, per[0])):
            when = defaultdict(set)
            for t, k in zip(o["track"], np.round(o["cam"].t * 10).astype(int)):
                when[t].add(k)
            c = defaultdict(Counter)
            for x, y in zip(mine[both], other[both]):
                c[x][y] += 1
            bad = set()
            for t, v in c.items():
                u = [y for y, n in v.items() if n >= MIN_LEN]
                if any(len(when[x] & when[y]) >= MIN_LEN for i, x in enumerate(u) for y in u[i + 1:]):
                    bad.add(t)
            split.append(bad)
        # per person
        look = [np.zeros(len(p["people"]), bool) for p in per]
        why = Counter()
        for k, p in enumerate(per):
            no_mask = p["people"] & (p["track"] < 0)
            in_split = p["people"] & np.isin(p["track"], list(split[k]))
            far = np.zeros(len(p["people"]), bool)
            far[pr[apart, k]] = True
            far &= p["people"]
            look[k] = no_mask | in_split | far
            why.update({"no SAM 3 person": int(no_mask.sum()), "feet rays apart": int(far.sum()),
                        "in a track with two people of the other camera": int(in_split.sum())})
        n = sum(int(p["people"].sum()) for p in per)
        hidden = np.concatenate([(~p["inside"][p["people"] & (p["track"] >= 0)]) for p in per])
        tracks = [set(p["track"][p["people"] & (p["track"] >= 0)].tolist()) for p in per]
        clean = sum(1 for k, p in enumerate(per) for t in tracks[k] if not look[k][p["track"] == t].any())
        paired = sum(len(set(pr[:, k].tolist())) for k in (0, 1))
        print(f"{window_key(run)}: {n} people on the court (boxes of both cameras), SAM 3 at {size}\n"
              f"   seen by both cameras   {paired / n:.3f} of the people; a foot joint visible in both for {np.isfinite(foot).mean():.3f} "
              f"of the pairs, rays apart {np.nanmedian(foot):.0f} cm (median), > {RAY_CM:.0f} cm for {apart.sum() / max(np.isfinite(foot).sum(), 1):.3f}\n"
              f"   joints marked hidden   {hidden.mean():.3f} of all joints, {hidden[:, FEET].mean():.3f} of the foot joints; "
              f"people with every joint visible {(~hidden.any(1)).mean():.3f}\n"
              f"   to look at             {sum(int(x.sum()) for x in look) / n:.3f} of the people | "
              + "  ".join(f"{k} {v} ({v / n:.3f})" for k, v in why.items()) + "\n"
              f"   tracks                 {sum(map(len, tracks))} SAM 3 tracks (cam1 {len(tracks[0])}, cam2 {len(tracks[1])}); "
              f"with two people of the other camera {len(split[0]) + len(split[1])}; with nothing to look at {clean}", flush=True)


if __name__ == "__main__":
    main()
