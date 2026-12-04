"""Do SAM 3's people (run.py on RUN_DIR:cam), the detector's boxes and the pose teacher's joints agree? No ground truth.

    python research/sam3_teacher/mask_check.py SAM_DIR IMGSZ POSE_DIR POSE_MODEL RUN_DIR [RUN_DIR ...]
    python research/sam3_teacher/mask_check.py SAM_DIR IMGSZ POSE_DIR POSE_MODEL RUN_DIR --sheet OUT.jpg CAM FRAME

Three labellers that fail in different ways looked at the same frames: where they disagree is what a person has to
look at, and how often they disagree is the size of that list. Per run and camera it prints
  boxes    detector boxes (conf >= MIN_CONF) that have a SAM 3 person at IoU >= 0.5, all and by box height; SAM 3
           people with no detector box at all (conf >= 0.1), split by height
  bottom   SAM 3 box bottom minus detector box bottom on the matched boxes (px; the ground point hangs on it)
  joints   share of the pose model's joints inside the SAM 3 mask of the matched person (within TOL px), per joint
           group, and the share of people with every joint of the 23 inside; once for everybody and once for the
           people whose box bottom is on the court (the others sit or stand around it, mostly half hidden)
  tracks   SAM 3 ids in the window and how long they live
--sheet draws one frame (FRAME as in the SAM 3 file, 1-based): masks coloured by id, detector boxes, joints. It
shows people: keep it out of the repository.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from futsal import paths  # noqa: E402
from futsal.detect import person as detect  # noqa: E402
from futsal.geometry.court import Court  # noqa: E402
from futsal.geometry.homography import calibration_at  # noqa: E402
from futsal.pipeline.match import load_team_calibration  # noqa: E402
from training.person.eval import iou_matrix  # noqa: E402

MIN_CONF, TOL = 0.5, 3
HEIGHTS = ((0, 60), (60, 100), (100, 160), (160, 10000))
GROUPS = {"nose": [0], "shoulder": [5, 6], "wrist": [9, 10], "hip": [11, 12], "knee": [13, 14], "ankle": [15, 16],
          "foot": [17, 18, 19, 20, 21, 22]}


class Sam:
    def __init__(self, stem: Path):
        z = np.load(f"{stem}.npz")
        self.rows, self.off, self.bits = z["rows"], z["off"], z["bits"]
        self.info = json.loads(Path(f"{stem}.json").read_text())
        self.by_frame = {}
        for i, r in enumerate(self.rows):
            self.by_frame.setdefault(int(r[0]), []).append(i)

    def mask(self, i: int) -> np.ndarray:
        x1, y1, x2, y2 = self.rows[i, 2:6].astype(int)
        h, w = y2 - y1, x2 - x1
        return np.unpackbits(self.bits[self.off[i]:self.off[i + 1]])[:h * w].reshape(h, w).astype(bool)

    def inside(self, i: int, xy: np.ndarray, tol: int) -> np.ndarray:
        """Which of the points (n, 2) are within tol px of the mask of row i."""
        x1, y1 = self.rows[i, 2:4].astype(int)
        m = np.pad(self.mask(i), tol).astype(np.uint8)
        if tol:
            m = cv2.dilate(m, np.ones((2 * tol + 1, 2 * tol + 1), np.uint8))
        px, py = np.floor(xy[:, 0]).astype(int) - x1 + tol, np.floor(xy[:, 1]).astype(int) - y1 + tol
        ok = (px >= 0) & (py >= 0) & (px < m.shape[1]) & (py < m.shape[0])
        out = np.zeros(len(xy), bool)
        out[ok] = m[py[ok], px[ok]] > 0
        return out


def by_height(h: np.ndarray, hit: np.ndarray) -> str:
    return "  ".join(f"{a}-{b if b < 10000 else ''}px {hit[(h >= a) & (h < b)].mean() if ((h >= a) & (h < b)).any() else float('nan'):.3f} "
                     f"(n {((h >= a) & (h < b)).sum()})" for a, b in HEIGHTS)


def on_court(dets, cam: str, video: str) -> np.ndarray:
    cal, court = load_team_calibration(int(cam[-1]), video, log=lambda m: None), Court()
    xy = np.array([calibration_at(cal, float(d.t)).to_pitch(np.array([[d.u, d.v]], float))[0] for d in dets])
    ok = np.isfinite(xy).all(1)
    ok[ok] = court.contains(xy[ok], 0.0)
    return ok


def check(sam: Sam, dets, kp: np.ndarray, court: np.ndarray) -> str:
    stride = sam.info["stride"]
    by = {}
    for i, d in enumerate(dets):
        if d.box is not None:
            by.setdefault(d.frame, []).append(i)
    found, heights, bottom, lone_h, n_sam = [], [], [], [], 0
    joint_in = {g: [] for g in GROUPS}
    all_in, where = [], []
    for fr, rows in sorted(sam.by_frame.items()):
        di = by.get((fr - 1) * stride, [])
        sb = sam.rows[rows, 2:6]
        db = np.array([dets[i].box for i in di], float).reshape(-1, 4)
        m = iou_matrix(db, sb)
        n_sam += len(rows)
        lone = m.max(0) < 0.5 if len(db) else np.ones(len(rows), bool)
        lone_h += list((sb[:, 3] - sb[:, 1])[lone])
        for a, i in enumerate(di):
            if dets[i].conf < MIN_CONF:
                continue
            j = int(m[a].argmax())
            ok = m[a, j] >= 0.5
            found.append(ok)
            heights.append(db[a, 3] - db[a, 1])
            if not ok:
                continue
            bottom.append(sb[j, 3] - db[a, 3])
            if np.isfinite(kp[i, :, 0]).all():
                ins = sam.inside(rows[j], kp[i, :, :2], TOL)
                for g, idx in GROUPS.items():
                    joint_in[g].append(ins[idx])
                all_in.append(ins.all())
                where.append(court[i])
    for fr in set(by) - {(f - 1) * stride for f in sam.by_frame}:           # frames where SAM 3 has nobody
        for i in by[fr]:
            if dets[i].conf >= MIN_CONF:
                found.append(False)
                heights.append(dets[i].box[3] - dets[i].box[1])
    found, heights, bottom, lone_h = np.array(found), np.array(heights), np.array(bottom), np.array(lone_h)
    ids = sam.rows[:, 1].astype(int)
    life = np.array(sorted(np.bincount(ids)[np.unique(ids)]))
    q = np.percentile(bottom, [10, 50, 90])
    all_in, where = np.array(all_in), np.array(where)
    joints = lambda k: ("  ".join(f"{g} {np.array(v)[k].mean():.3f}" for g, v in joint_in.items())
                        + f" | all 23 inside {all_in[k].mean():.3f} of {k.sum()} people")
    return (f"   boxes   SAM 3 has {found.mean():.3f} of {len(found)} detector boxes | {by_height(heights, found)}\n"
            f"           SAM 3 alone: {len(lone_h)} of its {n_sam} boxes ({len(lone_h) / n_sam:.3f}) | "
            + "  ".join(f"{a}-{b if b < 10000 else ''}px {((lone_h >= a) & (lone_h < b)).sum()}" for a, b in HEIGHTS) + "\n"
            f"   bottom  SAM 3 minus detector, px: 10 % {q[0]:+.1f}, median {q[1]:+.1f}, 90 % {q[2]:+.1f}; "
            f"more than 5 px apart {np.mean(np.abs(bottom) > 5):.3f}\n"
            f"   joints  inside the mask (+{TOL} px), everybody: {joints(np.ones(len(where), bool))}\n"
            f"           on the court: {joints(where)}\n"
            f"   tracks  {len(life)} ids over {sam.info['frames']} frames; frames per id: median {int(np.median(life))}, "
            f"{(life >= 0.9 * sam.info['frames']).sum()} ids live >= 90 % of the window, {(life < 10).sum()} ids < 10 frames")


def video_frame(run: Path, cam: str, sam: Sam, frame: int) -> np.ndarray:
    v = Path(json.loads((run / "summary.json").read_text())["inputs"]["videos"][cam])
    cap = cv2.VideoCapture(str(paths.videos() / v.parent.name / v.name))
    if sam.info["start"] > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, sam.info["start"] * 1000)
    for _ in range((frame - 1) * sam.info["stride"]):
        cap.grab()
    ok, img = cap.read()
    assert ok
    return img


def sheet(out: str, run: Path, cam: str, frame: int, sam: Sam, dets, kp: np.ndarray):
    img = video_frame(run, cam, sam, frame)
    rng = np.random.default_rng(1)
    colours = rng.integers(60, 255, (1000, 3))
    for i in sam.by_frame.get(frame, []):
        x1, y1, x2, y2 = sam.rows[i, 2:6].astype(int)
        c = colours[int(sam.rows[i, 1]) % 1000].tolist()
        m = sam.mask(i)
        roi = img[y1:y2, x1:x2]
        roi[m] = (0.5 * roi[m] + 0.5 * np.array(c)).astype(np.uint8)
        cv2.putText(img, str(int(sam.rows[i, 1])), (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)
    for i, d in enumerate(dets):
        if d.frame == (frame - 1) * sam.info["stride"] and d.box is not None and d.conf >= MIN_CONF:
            x1, y1, x2, y2 = map(int, d.box)
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), 1)
            if np.isfinite(kp[i, :, 0]).all():
                for x, y, _ in kp[i]:
                    cv2.circle(img, (int(x), int(y)), 2, (0, 0, 255), -1)
    cv2.imwrite(out, img)


def main():
    a = sys.argv[1:]
    draw = a[a.index("--sheet") + 1:] if "--sheet" in a else None
    a = a[:a.index("--sheet")] if draw else a
    sam_dir, imgsz, pose, model = Path(a[0]), a[1], Path(a[2]), a[3]
    for run in map(Path, a[4:]):
        for cam in ("cam1", "cam2"):
            if draw and cam != draw[1]:
                continue
            stem = sam_dir / f"{run.parent.name}_{run.name}_{cam}_sam3_{imgsz}"
            if not Path(f"{stem}.npz").exists():
                continue
            sam = Sam(stem)
            dets, _ = detect.load(str(run / f"det_{cam}.json"))
            kp = np.load(pose / f"{run.parent.name}_{run.name}_{model}_{cam}.npy")
            if draw:
                sheet(draw[0], run, cam, int(draw[2]), sam, dets, kp)
            else:
                v = Path(json.loads((run / "summary.json").read_text())["inputs"]["videos"][cam])
                court = on_court(dets, cam, str(paths.videos() / v.parent.name / v.name))
                print(f"{run.parent.name}/{run.name} {cam}, SAM 3 at {imgsz}\n{check(sam, dets, kp, court)}", flush=True)


if __name__ == "__main__":
    main()
