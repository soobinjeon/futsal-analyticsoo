"""Joint dataset for the student (one person per picture, 23 joints) from pre-label clip files (docs/prelabel.md).

    python -m training.pose.dataset training/pose/configs/crop_s.toml

Each person of a clip file becomes one picture: the box grown by PAD, widened to 3:4, cut from the video frame and
resized to 288 x 384, with an Ultralytics pose label (the person's box and the 23 joints of training.pose.NAMES).
A joint the teacher has outside the SAM 3 mask ("hidden") is written as not labelled: its place is the teacher's
guess, and the student's joint score then learns "can be seen". Rows that are used: a detector box with a SAM 3
person and joints (court or not), nothing to look at (docs/prelabel.md), at least MIN_H px tall.

[dataset] keys:
  name     -> FUTSAL_DATA/datasets/pose/<name>
  labels   folder of the clip files (default FUTSAL_DATA/prelabel)
  every    keep every n-th frame of a clip (default 5: 2 pictures a second)
  exclude  CHECK.json files of service.label.joints: their frames are a ground truth and stay out
[[dataset.sources]]: match, clips (list of <start>-<length>, or "all"), split ("train" / "val")
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

from futsal import paths
from training.common import dataset_dir, load_config

ROOT = Path(__file__).resolve().parents[2]
PAD, W, H, MIN_H = 1.25, 288, 384, 40
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 20, 21, 22, 17, 18, 19]


def prelabel():
    sys.path.insert(0, str(ROOT / "research" / "prelabel"))
    import build
    return build


def crop_matrix(box) -> np.ndarray:
    """2 x 3 affine of the picture around a box (video px -> picture px)."""
    x1, y1, x2, y2 = map(float, box)
    w, h = (x2 - x1) * PAD, (y2 - y1) * PAD
    w = max(w, h * W / H)
    h = max(h, w * H / W)
    s = W / w
    return np.array([[s, 0, W / 2 - s * (x1 + x2) / 2], [0, s, H / 2 - s * (y1 + y2) / 2]])


def label_line(box, kp: np.ndarray, vis: np.ndarray, M: np.ndarray) -> str:
    """Ultralytics pose label of the person in its own picture (class 0, box, 23 x (x, y, v))."""
    s, tx, ty = M[0, 0], M[0, 2], M[1, 2]
    x1, y1, x2, y2 = np.clip([box[0] * s + tx, box[1] * s + ty, box[2] * s + tx, box[3] * s + ty], 0, [W, H, W, H])
    out = [f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"]
    for (x, y), v in zip(kp[:, :2], vis):
        px, py = x * s + tx, y * s + ty
        if v == 1 and 0 <= px < W and 0 <= py < H:
            out.append(f"{px / W:.6f} {py / H:.6f} 2")
        else:
            out.append("0 0 0")
    return " ".join(out)


def rows_of(d: dict) -> np.ndarray:
    h = d["box"][:, 3] - d["box"][:, 1]
    return np.flatnonzero((d["src"] == 0) & (d["track"] >= 0) & (d["look"] == 0) & (d["vis"][:, 0] >= 0) & (h >= MIN_H))


def build(cfg: dict, log=print) -> Path:
    import cv2
    pl = prelabel()
    d = cfg["dataset"]
    out = dataset_dir("pose", d["name"])
    labels = Path(d.get("labels", paths.data() / "prelabel")).expanduser()
    every = int(d.get("every", 5))
    held = set()                                                   # (match, clip, camera, frame) of a ground truth
    for f in d.get("exclude", []):
        chk = json.loads(Path(f).expanduser().read_text())
        held |= {(chk["match"], it["clip"], it["camera"], it["frame"]) for it in chk["items"]}
    if out.exists():
        shutil.rmtree(out)
    counts = {"train": 0, "val": 0}
    for src in d["sources"]:
        match, split = src["match"], src.get("split", "train")
        files = sorted(labels.glob(f"{match}_*-*.npz"))
        for f in files:
            meta, cams = pl.load(f)
            if src["clips"] != "all" and meta["window"] not in src["clips"]:
                continue
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
            for cam, c in cams.items():
                use = rows_of(c)
                frames = np.unique(c["frame"])[::every]
                use = use[np.isin(c["frame"][use], frames)]
                use = np.array([i for i in use if (match, meta["window"], cam, int(c["frame"][i])) not in held], int)
                by = {}
                for i in use:
                    by.setdefault(int(c["frame"][i]), []).append(i)
                cap = cv2.VideoCapture(str(paths.videos() / match / meta["videos"][cam]))
                t0 = float(c["t"][c["frame"] == c["frame"].min()][0])
                cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)                  # frame numbers count from here
                n, last = int(c["frame"].min()), max(by, default=-1)
                while n <= last and cap.grab():
                    if n in by:
                        ok, img = cap.retrieve()
                        if not ok:
                            break
                        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                        if abs(t - float(c["t"][by[n][0]])) > 0.02:
                            raise RuntimeError(f"{f.name} {cam}: frame {n} is at {t:.3f} s, the label says {float(c['t'][by[n][0]]):.3f}")
                        for i in by[n]:
                            M = crop_matrix(c["box"][i])
                            stem = f"{match}_{meta['window']}_{cam}_{n:06d}_{i}"
                            cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR),
                                        [cv2.IMWRITE_JPEG_QUALITY, 92])
                            (out / "labels" / split / f"{stem}.txt").write_text(label_line(c["box"][i], c["kp"][i], c["vis"][i], M) + "\n")
                            counts[split] += 1
                    n += 1
                cap.release()
            log(f"  {f.name} → {split}: 지금까지 train {counts['train']}, val {counts['val']}")
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/{'val' if counts['val'] else 'train'}\n"
                                   f"kpt_shape: [23, 3]\nflip_idx: {FLIP}\nnc: 1\nnames: ['person']\n", encoding="utf-8")
    log(f"데이터셋 {out}: train {counts['train']}명, val {counts['val']}명 (사람이 나오는 사진: 저장소 밖에만 둠)")
    return out / "data.yaml"


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if len(a) != 1:
        raise SystemExit(__doc__)
    build(load_config(a[0]))


if __name__ == "__main__":
    main()
