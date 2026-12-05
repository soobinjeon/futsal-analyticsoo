"""Person detection dataset (YOLO format), from two kinds of sources.

    python -m training.person.dataset training/person/configs/yolo26x_ft.toml

A labelled clip in the MOT 1.1 layout CVAT exports (the same layout as datasets/person_mot_1008/<clip>: frames.zip
with 00001.jpg..., gt/gt.txt, gt/labels.txt). [[dataset.sources]] keys:
  path     a clip folder, absolute or relative to FUTSAL_DATA/datasets
  split    "train" or "val"
  every    keep every n-th frame (default 2: neighbouring 10 Hz frames are near copies)

Pre-label clip files (docs/prelabel.md), nobody labelled by hand. [[dataset.sources]] keys:
  match    the match; clips: list of <start>-<length>, or "all"
  split, every (default 5: 2 frames a second)
A frame of a clip file becomes one picture with every person the two labellers agree on: a detector box with a
SAM 3 person on it, also the weaker boxes (conf under 0.5) that the detector alone would not count. What only one
of them has (a detector box without a SAM 3 person, a SAM 3 person without a box, a weaker box without a SAM 3
person) is neither a person nor background: those boxes are painted grey in the picture, except where a labelled
person's box covers them, so the model is not told either way.

[dataset] keys: name, classes ("person": players and other people as one class, the pipeline's COCO setting; or
"player"/"nonplayer" as labelled; pre-labels are always "person"), labels (folder of the clip files, default
FUTSAL_DATA/prelabel), allow_eval (default false: the scoring clips, and the clip files of the same minutes, are
refused, see datasets/00_읽어주세요.txt).
"""
from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

from training.common import dataset_dir, load_config, source_dir

EVAL_SETS = ("person_mot_1008",)          # scoring ground truth: never trained on unless allow_eval
EVAL_WINDOWS = {"1008": [(394.7, 514.7), (1594.7, 1714.7)]}       # the same clips on the synced videos' clock, s
ROOT = Path(__file__).resolve().parents[2]
GREY = 114                                 # what Ultralytics pads pictures with


def frame_labels(d: dict, rows, low) -> tuple:
    """(boxes of the people, boxes to paint) of one frame of a clip file: rows of the frame, its low_box rows."""
    import numpy as np
    rows = np.asarray(rows, int)
    agreed = ((d["src"][rows] == 0) & (d["track"][rows] >= 0)) | (d["src"][rows] == 2)
    return d["box"][rows[agreed]], np.concatenate([d["box"][rows[~agreed]], d["low_box"][low]]).reshape(-1, 4)


def paint(img, people, others) -> float:
    """Grey over `others` where no box of `people` is; returns the share of the picture painted."""
    import numpy as np
    h, w = img.shape[:2]
    m = np.zeros((h, w), bool)
    for boxes, value in ((others, True), (people, False)):
        for x1, y1, x2, y2 in np.clip(np.round(boxes), 0, [w, h, w, h]).astype(int):
            m[y1:y2, x1:x2] = value
    img[m] = GREY
    return float(m.mean())


def build_prelabel(src: dict, d: dict, out: Path, counts: dict, log) -> None:
    """The frames of the clip files of one source."""
    import cv2
    import numpy as np
    from futsal import paths
    sys.path.insert(0, str(ROOT / "research" / "prelabel"))
    from build import load
    match, split, every = src["match"], src.get("split", "train"), int(src.get("every", 5))
    labels = Path(d.get("labels", paths.data() / "prelabel")).expanduser()
    files = [(f, *load(f)) for f in sorted(labels.glob(f"{match}_*-*.npz"))]
    files = [(f, meta, cams) for f, meta, cams in files if src["clips"] == "all" or meta["window"] in src["clips"]]
    missing = set(src["clips"] if src["clips"] != "all" else []) - {meta["window"] for _, meta, _ in files}
    if missing or not files:
        raise FileNotFoundError(f"{labels}: {match} 의 클립 파일이 없습니다 ({sorted(missing) or src['clips']})")
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for f, meta, cams in files:
        a, b = meta["window_cam1_s"]
        if any(a < y and x < b for x, y in EVAL_WINDOWS.get(match, [])) and not d.get("allow_eval"):
            raise ValueError(f"{f.name} 은 채점용 정답과 같은 시간입니다. 학습에 넣으면 채점할 자료가 없어집니다 (꼭 써야 하면 allow_eval = true)")
        for cam, c in cams.items():
            if "low_frame" not in c:
                raise ValueError(f"{f.name}: 낮은 점수의 검출 박스가 없는 예전 파일입니다. research/prelabel/build.py 로 다시 만드세요")
            by, low = {}, {}
            for i, fr in enumerate(c["frame"].tolist()):
                by.setdefault(fr, []).append(i)
            for i, fr in enumerate(c["low_frame"].tolist()):
                low.setdefault(fr, []).append(i)
            keep = set(sorted(by)[::every])
            cap = cv2.VideoCapture(str(paths.videos() / match / meta["videos"][cam]))
            first = min(by)
            cap.set(cv2.CAP_PROP_POS_MSEC, float(c["t"][by[first][0]]) * 1000)      # frame numbers count from here
            n, last = first, max(keep)
            while n <= last and cap.grab():
                if n in keep:
                    ok, img = cap.retrieve()
                    if not ok:
                        break
                    t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                    if abs(t - float(c["t"][by[n][0]])) > 0.02:
                        raise RuntimeError(f"{f.name} {cam}: frame {n} is at {t:.3f} s, the label says {float(c['t'][by[n][0]]):.3f}")
                    people, others = frame_labels(c, by[n], low.get(n, []))
                    counts["painted"] += paint(img, people, others)
                    h, w = img.shape[:2]
                    stem = f"{match}_{meta['window']}_{cam}_{n:06d}"
                    cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    (out / "labels" / split / f"{stem}.txt").write_text("".join(
                        f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n"
                        for x1, y1, x2, y2 in np.clip(people, 0, [w, h, w, h])), encoding="utf-8")
                    rows = np.array(by[n])
                    counts[split] += 1
                    counts["people"] += len(people)
                    counts["weak"] += int((c["src"][rows] == 2).sum())
                    counts["others"] += len(others)
                n += 1
            cap.release()
        log(f"  {f.name} → {split}: 지금까지 train {counts['train']}장, val {counts['val']}장")


def build(cfg: dict, log=print) -> Path:
    import cv2
    import numpy as np
    from training.person.eval import load_mot
    d = cfg["dataset"]
    names = d.get("classes", ["person"])
    out = dataset_dir("person", d["name"])
    pre = [s for s in d.get("sources", []) if "match" in s]
    srcs = [(source_dir(s["path"]), s) for s in d.get("sources", []) if "match" not in s]
    if not srcs and not pre:
        raise ValueError("학습 클립이 없습니다 ([[dataset.sources]]). training/person/README.md 의 '학습 데이터'")
    if pre and names != ["person"]:
        raise ValueError("사전 라벨에는 선수와 다른 사람의 구분이 없습니다. classes = [\"person\"] 로만 씁니다")
    for p, _ in srcs:
        if not (p / "gt" / "gt.txt").exists() or not (p / "frames.zip").exists():
            raise FileNotFoundError(f"{p}: frames.zip 과 gt/gt.txt 가 있는 클립 폴더가 아닙니다")
        if any(e in p.parts for e in EVAL_SETS) and not d.get("allow_eval"):
            raise ValueError(f"{p} 는 채점용 정답입니다. 학습에 넣으면 채점할 자료가 없어집니다 (꼭 써야 하면 allow_eval = true)")
    if out.exists():
        shutil.rmtree(out)
    counts = {"train": 0, "val": 0, "people": 0, "weak": 0, "others": 0, "painted": 0.0}
    for s in pre:
        build_prelabel(s, d, out, counts, log)
    if pre:
        n = max(counts["train"] + counts["val"], 1)
        log(f"사전 라벨: 사람 {counts['people']}명 (약한 검출 박스를 SAM 3가 확인한 {counts['weak']}명 포함), "
            f"가린 박스 {counts['others']}개 (장당 {counts['others'] / n:.2f}개, 화면의 {counts['painted'] / n:.4f})")
    for p, s in srcs:
        split, every = s.get("split", "train"), int(s.get("every", 2))
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        gt = load_mot(p / "gt" / "gt.txt")
        with zipfile.ZipFile(p / "frames.zip") as z:
            for fr in sorted(gt)[::every]:
                data = z.read(f"{fr:05d}.jpg")
                h, w = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2).shape[:2]
                h, w = h * 2, w * 2
                stem = f"{p.name}_{fr:05d}"
                (out / "images" / split / f"{stem}.jpg").write_bytes(data)
                lines = []
                for x1, y1, x2, y2, _, cls in gt[fr]:
                    c = 0 if names == ["person"] else (0 if cls == 1 else 1)
                    lines.append(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
                (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                counts[split] += 1
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/{'val' if counts['val'] else 'train'}\nnc: {len(names)}\n"
                                   f"names: {names}\n", encoding="utf-8")
    log(f"데이터셋 {out}: train {counts['train']}장, val {counts['val']}장")
    return out / "data.yaml"


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if len(a) != 1:
        raise SystemExit(__doc__)
    build(load_config(a[0]))


if __name__ == "__main__":
    main()
