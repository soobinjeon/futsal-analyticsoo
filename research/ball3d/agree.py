"""The ball from two cameras: which candidates of the two pictures are the same thing in 3D? (docs/ball-3d.md)

    python research/ball3d/agree.py GT_DIR VIDEO1 VIDEO2 CAM1.csv[,CAM1b.csv] CAM2.csv[,CAM2b.csv]
                                    [--start 1080] [--fps 30] [--meet 0.5] [--save OUT.npz]

GT_DIR is the ball ground truth (training.ball.eval: boxes every 0.5 s of two clips whose N-th frames are the same
moment, START + N / FPS on the videos' clock). VIDEO1 and VIDEO2 are the match's videos (for the calibration only).
The CSVs are the ball model's candidates on every frame of the clips (futsal.ball.detect; several files of one
camera, e.g. two picture sizes, are merged).

A pixel is a ray from the camera centre through its floor point (research/pose_teacher/compare.py). The rays of
the same ball from the two cameras meet; the rays of a white shoe in one picture and a leaf in the other do not.
  1  what the calibration gives for the true ball: at the ground-truth frames where both cameras have a box, how
     far the two rays pass from each other and how high their meeting point is. This is the 3D error of the
     calibration and the bound for everything below.
  2  candidates one camera at a time (what there is today): boxes at conf >= CONF against the ground truth.
  3  pairs: every candidate of cam1 with every candidate of cam2 of the same frame whose rays pass within --meet
     metres, above the floor and over the court's surroundings, and whose boxes are as big as a ball at that
     distance (SIZE). A frame's ball is the pair with the best score.
  4  one ball over time: pairs that stay in one place off the court are a spare ball and are left out. Of the
     rest one chain through the frames is taken, the one with the best total (follow): a pair counts its score
     less CLAIM, a pair can follow one up to GAP_S earlier that a ball can have come from (SPEED), fast moves
     cost a little, and starting anew costs START (so a few weak pairs of a white shoe start nothing). Where
     the chain has a gap of up to FILL_S the place in between is filled in on a straight line and put back into
     both pictures.
Scores are per camera as in training.ball.eval: a box counts when it overlaps the frame's ball (IoU >= 0.3), boxes
on the parked spare balls are not counted, every other box is false. A box that was put into a picture from the
3D place (no candidate of that camera) is counted apart where the ground truth has no ball in that camera: the
ball can be there behind a player, the ground truth cannot say ("unseen").
"""
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("rays", ROOT / "research" / "pose_teacher" / "compare.py")
rays = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rays)

from futsal.geometry.homography import calibration_at  # noqa: E402
from training.ball import eval as score  # noqa: E402

CAMS = ("cam1", "cam2")
CONF = 0.25                      # the pipeline's threshold for one camera's boxes
LOW = 0.03                       # candidates for pairing
Z = (-0.4, 8.0)                  # heights a ball's meeting point may have, m
AROUND = 6.0                     # metres around the court in which a ball is looked for
SPEED, SLACK = 35.0, 0.6         # m/s a ball can move between two frames, and metres of noise on top
GAP_S = 1.0                      # the chain goes on after up to this long without a pair
FILL_S = 0.2                     # gaps of the chain that are filled in on a straight line
SIZE = (0.5, 2.0)                # box size against a ball's size at that distance
CLAIM, START, FAST = 0.1, 1.0, 0.3   # follow(): what a pair must be worth, what a new start costs, what full speed costs
STILL = (0.5, 4.0)               # pairs within (m) of one place off the court in at least (s) of frames: a ball lying there
BALL_R = 0.105                   # radius of a size-4 futsal ball, m


def candidates(files: list, fps: float, n_frames: int, low: float = LOW) -> list:
    """[frame] -> (k, 5) boxes x1 y1 x2 y2 conf of all files; a box that overlaps a surer one (IoU >= 0.3) is dropped."""
    rows = [[] for _ in range(n_frames)]
    for f in files:
        with open(f, encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                k = int(round(float(r["t"]) * fps))
                if r["x1"] and k < n_frames and float(r["conf"]) >= low:
                    rows[k].append([float(r[c]) for c in ("x1", "y1", "x2", "y2", "conf")])
    out = []
    for boxes in rows:
        keep = []
        for b in sorted(boxes, key=lambda b: -b[4]):
            if all(score.iou(b, o) < 0.3 for o in keep):
                keep.append(b)
        out.append(np.array(keep, float).reshape(-1, 5))
    return out


def centre(box: np.ndarray) -> np.ndarray:
    return np.stack([(box[..., 0] + box[..., 2]) / 2, (box[..., 1] + box[..., 3]) / 2], -1)


class Camera:
    """A camera of the match: its centre and, per time, the floor point of a pixel and the pixel of a 3D point."""
    def __init__(self, n: int, video: str):
        from futsal.pipeline.match import load_team_calibration
        self.cal = load_team_calibration(n, video, log=lambda m: None)
        self.C, self.f = None, None

    def at(self, t: float):
        cal = calibration_at(self.cal, t)
        if self.C is None:
            self.C, self.f = rays.centre_from_calibration(cal)
        return cal

    def floor(self, uv: np.ndarray, t: float) -> np.ndarray:
        return self.at(t).to_pitch(np.asarray(uv, float).reshape(-1, 2))

    def pixel(self, X: np.ndarray, t: float) -> np.ndarray:
        """Where the camera sees the 3D points X (.., 3): along the ray from C through X down to the floor."""
        X = np.asarray(X, float).reshape(-1, 3)
        p = self.C[:2] + (X[:, :2] - self.C[:2]) * (self.C[2] / (self.C[2] - X[:, 2]))[:, None]
        return self.at(t).to_image(p)


def pairs(p1: np.ndarray, p2: np.ndarray, C1, C2, meet: float, court=(40.0, 20.0)) -> tuple:
    """Every pair of floor points (n, 2) x (m, 2) whose rays meet: (i, j, X (k, 3), miss (k,))."""
    if not len(p1) or not len(p2):
        return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3)), np.zeros(0)
    X, D = rays.meet(C1, p1[:, None, :], C2, p2[None, :, :])
    miss = np.linalg.norm(D, axis=-1)
    ok = (miss < meet) & (X[..., 2] > Z[0]) & (X[..., 2] < Z[1])
    ok &= (X[..., 0] > -AROUND) & (X[..., 0] < court[0] + AROUND) & (X[..., 1] > -AROUND) & (X[..., 1] < court[1] + AROUND)
    i, j = np.nonzero(ok)
    return i, j, X[i, j], miss[i, j]


def ball_px(C, f: float, X: np.ndarray) -> np.ndarray:
    """How many pixels wide a ball at X (.., 3) is for the camera at C with focal length f."""
    return f * 2 * BALL_R / np.linalg.norm(X - C, axis=-1)


def lying_places(frames: list, fps: float, court=(40.0, 20.0), off: float = 0.3) -> np.ndarray:
    """(n, 2) places off the court where pairs are found in at least STILL[1] seconds of frames: spare balls."""
    cells = {}
    for k, items in enumerate(frames):
        for X, _, _ in items:
            if X[0] < -off or X[0] > court[0] + off or X[1] < -off or X[1] > court[1] + off:
                cells.setdefault((int(np.floor(X[0] / STILL[0])), int(np.floor(X[1] / STILL[0]))), set()).add(k)
    return np.array([[(i + 0.5) * STILL[0], (j + 0.5) * STILL[0]] for (i, j), ks in cells.items() if len(ks) >= STILL[1] * fps]).reshape(-1, 2)


def follow(frames: list, fps: float) -> list:
    """One ball through the frames. frames: [frame] -> [(X (3,), score, payload)]. Returns the chain with the best
    total as [(frame, index in the frame, linked to the one before)], in time order: see the module docstring."""
    reach = int(GAP_S * fps)
    value, back, best_before = [], [], [0.0]                     # best_before[k]: best total of a chain that ends before frame k
    best_node = [None]
    for k, items in enumerate(frames):
        v, bk = [], []
        for X, s, _ in items:
            top, src = best_before[k] - START, best_node[k]      # a new start after whatever was best so far
            link = False
            for g in range(1, min(reach, k) + 1):
                for n, (X0, _, _) in enumerate(frames[k - g]):
                    d = float(np.linalg.norm(X - X0))
                    if d <= SPEED * g / fps + SLACK:
                        got = value[k - g][n] - FAST * min(d / (g / fps) / SPEED, 1.0)
                        if got > top:
                            top, src, link = got, (k - g, n), True
            v.append(top + s - CLAIM)
            bk.append((src, link))
        value.append(v)
        back.append(bk)
        n = int(np.argmax(v)) if v else -1
        if v and v[n] > best_before[k]:
            best_before.append(v[n])
            best_node.append((k, n))
        else:
            best_before.append(best_before[k])
            best_node.append(best_node[k])
    out, at = [], best_node[-1]
    while at is not None:
        src, link = back[at[0]][at[1]]
        out.append((at[0], at[1], link))
        at = src
    return out[::-1]


def tally(pred: dict, files: list, gt: dict, parked: dict) -> dict:
    """training.ball.eval's count for {file: [(x1, y1, x2, y2, conf)]}, per camera and in all. A box with conf 0 was
    put there from the 3D place: where the ground truth has no ball in that picture it is "unseen", not false."""
    pred = score.drop_parked({f: pred.get(f, []) for f in files}, parked)
    out = {}
    for cam in (*CAMS, "all"):
        hit = false = n_gt = unseen = 0
        for f in files:
            if cam != "all" and not f.startswith(cam):
                continue
            boxes = sorted(pred.get(f, []), key=lambda b: -b[4])
            n_gt += f in gt
            found = False
            for b in boxes:
                if f in gt and not found and score.iou(b, gt[f]) >= score.IOU:
                    found = True
                elif f not in gt and b[4] == 0.0:
                    unseen += 1
                else:
                    false += 1
            hit += found
        out[cam] = {"gt": n_gt, "hit": hit, "false": false, "unseen": unseen, "p": hit / max(hit + false, 1), "r": hit / max(n_gt, 1)}
    return out


def line(name: str, t: dict) -> str:
    return f"   {name:46s}" + "  ".join(f"{c}: P {t[c]['p']:.3f} R {t[c]['r']:.3f} ({t[c]['hit']}/{t[c]['gt']}, false {t[c]['false']}"
                                        + (f", unseen {t[c]['unseen']}" if t[c]['unseen'] else "") + ")" for c in ("all", *CAMS))


def box_at(uv: np.ndarray, size: float) -> tuple:
    return (uv[0] - size / 2, uv[1] - size / 2, uv[0] + size / 2, uv[1] + size / 2)


def main():
    a = sys.argv[1:]
    opt = {"--start": 1080.0, "--fps": 30.0, "--meet": 0.5, "--save": None}
    for k in list(opt):
        if k in a:
            i = a.index(k)
            opt[k], a = (a[i + 1] if k == "--save" else float(a[i + 1])), a[:i] + a[i + 2:]
    gt_dir, videos, lists = Path(a[0]), a[1:3], [x.split(",") for x in a[3:5]]
    start, fps, meet = opt["--start"], opt["--fps"], opt["--meet"]
    files, gt = score.load_gt(gt_dir)
    parked = score.load_parked(gt_dir)
    frame_of = {f: int(f.split("_")[1][1:]) for f in files}
    n_frames = max(frame_of.values()) + 15
    name = {c: {k: f for f, k in frame_of.items() if f.startswith(c)} for c in CAMS}
    cams = {c: Camera(i + 1, videos[i]) for i, c in enumerate(CAMS)}
    for c in CAMS:
        cams[c].at(start + n_frames / fps / 2)
    C = {c: cams[c].C for c in CAMS}
    print(f"camera centres from the calibration: cam1 {np.round(C['cam1'], 2)}  cam2 {np.round(C['cam2'], 2)}")

    # 1  the true ball's rays
    both = sorted(k for k in name["cam1"] if name["cam1"][k] in gt and name["cam2"].get(k) in gt)
    X, D = zip(*[rays.meet(C["cam1"], cams["cam1"].floor(centre(np.array(gt[name["cam1"][k]])), start + k / fps)[0],
                           C["cam2"], cams["cam2"].floor(centre(np.array(gt[name["cam2"][k]])), start + k / fps)[0]) for k in both])
    X, miss = np.array(X), np.linalg.norm(np.array(D), axis=-1)
    n_gt = {c: sum(f in gt for f in name[c].values()) for c in CAMS}
    print(f"1  the true ball: {n_gt['cam1']} boxes in cam1, {n_gt['cam2']} in cam2, {len(both)} frames with both")
    print(f"   rays pass at {np.median(miss):.2f} m (median), 90 % within {np.percentile(miss, 90):.2f} m, "
          + ", ".join(f"{(miss < m).mean():.0%} within {m} m" for m in (0.2, 0.3, 0.5, 1.0)))
    ratio = {c: np.array([np.mean([gt[name[c][k]][2] - gt[name[c][k]][0], gt[name[c][k]][3] - gt[name[c][k]][1]]) for k in both])
             / ball_px(C[c], cams[c].f, X) for c in CAMS}
    print("   box size against a ball's size at that distance: " + ", ".join(
        f"{c} median {np.median(ratio[c]):.2f}, 5-95 % {np.percentile(ratio[c], 5):.2f}-{np.percentile(ratio[c], 95):.2f}" for c in CAMS))
    low = X[:, 2] < np.percentile(X[:, 2], 50)
    print(f"   height of the meeting point: median {np.median(X[:, 2]):.2f} m, lower half {np.median(X[low, 2]):.2f} m "
          f"(a ball on the floor is at {BALL_R} m), highest {X[:, 2].max():.1f} m; {(X[:, 2] > 0.5).mean():.0%} above 0.5 m")

    # 2  one camera at a time
    cand = {c: candidates(lists[i], fps, n_frames) for i, c in enumerate(CAMS)}
    per_frame = {c: float(np.mean([len(b) for b in cand[c]])) for c in CAMS}
    print(f"2  candidates at conf >= {LOW}: {per_frame['cam1']:.1f} a frame in cam1, {per_frame['cam2']:.1f} in cam2")
    for th in (CONF, 0.1, LOW):
        pred = {name[c][k]: [tuple(b) for b in cand[c][k] if b[4] >= th] for c in CAMS for k in name[c]}
        print(line(f"one camera, conf >= {th}", tally(pred, files, gt, parked)))

    # 3  pairs of one frame
    found, n_size = [], 0
    for k in range(n_frames):
        t = start + k / fps
        b1, b2 = cand["cam1"][k], cand["cam2"][k]
        p1 = cams["cam1"].floor(centre(b1), t) if len(b1) else np.zeros((0, 2))
        p2 = cams["cam2"].floor(centre(b2), t) if len(b2) else np.zeros((0, 2))
        i, j, Xp, m = pairs(p1, p2, C["cam1"], C["cam2"], meet)
        if len(i):                                                              # as big as a ball at that distance, in both pictures
            r1 = (b1[i, 2] - b1[i, 0] + b1[i, 3] - b1[i, 1]) / 2 / ball_px(C["cam1"], cams["cam1"].f, Xp)
            r2 = (b2[j, 2] - b2[j, 0] + b2[j, 3] - b2[j, 1]) / 2 / ball_px(C["cam2"], cams["cam2"].f, Xp)
            ok = (r1 > SIZE[0]) & (r1 < SIZE[1]) & (r2 > SIZE[0]) & (r2 < SIZE[1])
            n_size += int((~ok).sum())
            i, j, Xp, m = i[ok], j[ok], Xp[ok], m[ok]
        found.append([(Xp[n], float(b1[i[n], 4] * b2[j[n], 4]) ** 0.5 * (1 - 0.5 * m[n] / meet), (b1[i[n]], b2[j[n]], float(m[n]))) for n in range(len(i))])
    n_pairs = np.array([len(f) for f in found])
    print(f"3  pairs whose rays pass within {meet} m: in {(n_pairs > 0).mean():.0%} of the frames, {n_pairs[n_pairs > 0].mean():.1f} a frame "
          f"where there is one ({n_size} more were not the size of a ball)")

    def as_pred(chosen: dict) -> dict:
        pred = {}
        for k, (b1, b2) in chosen.items():
            for c, b in (("cam1", b1), ("cam2", b2)):
                if k in name[c] and b is not None:
                    pred[name[c][k]] = [tuple(b)]
        return pred
    best = {k: max(f, key=lambda it: it[1])[2][:2] for k, f in enumerate(found) if f}
    print(line("the best pair of each frame", tally(as_pred(best), files, gt, parked)))

    # 4  one ball over time
    spare = lying_places(found, fps)
    kept = [[it for it in f if not len(spare) or np.linalg.norm(spare - it[0][:2], axis=1).min() > STILL[0]] for f in found]
    chain = follow(kept, fps)
    starts = sum(not link for _, _, link in chain)
    print(f"4  spare balls off the court: {len(spare)} place(s) {np.round(spare, 1).tolist()}; the chain: {len(chain)} pairs in {starts} stretches")

    def on_chain(fill_s: float) -> tuple[dict, dict]:
        chosen, place = {}, {}
        for n, (k, i, link) in enumerate(chain):
            X, _, pay = kept[k][i]
            chosen[k], place[k] = pay[:2], X
            if link and 1 < k - chain[n - 1][0] <= fill_s * fps + 1:            # a short gap: the straight line, put back into the pictures
                k0, i0, _ = chain[n - 1]
                X0, _, pay0 = kept[k0][i0]
                for j in range(k0 + 1, k):
                    Xj = X0 + (X - X0) * (j - k0) / (k - k0)
                    size = [(pay0[c][2] - pay0[c][0] + pay[c][2] - pay[c][0]) / 2 for c in (0, 1)]
                    chosen[j] = tuple(np.array((*box_at(cams[c].pixel(Xj, start + j / fps)[0], size[m]), 0.0)) for m, c in enumerate(CAMS))
                    place[j] = Xj
        return chosen, place
    print(line("the chain, no filling", tally(as_pred(on_chain(0)[0]), files, gt, parked)))
    for fill in (FILL_S, 0.5, 1.0):
        print(line(f"the chain, gaps to {fill} s filled", tally(as_pred(on_chain(fill)[0]), files, gt, parked)))
    chosen, place = on_chain(FILL_S)
    known = np.zeros(n_frames, bool)
    known[list(place)] = True
    edge = np.flatnonzero(np.diff(np.concatenate([[0], (~known).astype(int), [0]])))
    runs = (edge[1::2] - edge[::2]) / fps if len(edge) else np.zeros(1)
    print(f"   a 3D place in {known.mean():.0%} of the frames; without one: {len(runs)} stretches, longest {runs.max():.1f} s, "
          f"{(runs[runs > 1].sum() / (n_frames / fps)):.0%} of the time in stretches over 1 s")
    z = np.array([place[k][2] for k in sorted(place)])
    print(f"   height of the ball on the chain: median {np.median(z):.2f} m, {(z > 0.5).mean():.0%} of the frames above 0.5 m, highest {z.max():.1f} m")

    # what one camera adds where there is no pair: its surest box, if sure enough
    alone = dict(as_pred(chosen))
    for c in CAMS:
        for k, f in name[c].items():
            sure = [tuple(b) for b in cand[c][k] if b[4] >= CONF]
            if f not in alone and sure:
                alone[f] = [max(sure, key=lambda b: b[4])]
    print(line(f"the chain, else one camera's box at conf >= {CONF}", tally(alone, files, gt, parked)))
    if opt["--save"]:
        ks = sorted(place)
        np.savez_compressed(opt["--save"], frame=np.array(ks), xyz=np.array([place[k] for k in ks]), start=start, fps=fps)
        print("->", opt["--save"])


if __name__ == "__main__":
    main()
