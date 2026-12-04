"""Person detection dataset (YOLO format) from labelled clips in the MOT 1.1 layout CVAT exports (the same layout as
datasets/person_mot_1008/<clip>: frames.zip with 00001.jpg..., gt/gt.txt, gt/labels.txt).

    python -m training.person.dataset training/person/configs/yolo26x_ft.toml

[[dataset.sources]] keys:
  path     a clip folder, absolute or relative to FUTSAL_DATA/datasets
  split    "train" or "val"
  every    keep every n-th frame (default 2: neighbouring 10 Hz frames are near copies)

[dataset] keys: name, classes ("person": players and other people as one class, the pipeline's COCO setting; or
"player"/"nonplayer" as labelled), allow_eval (default false: the scoring clips are refused, see datasets/00_읽어주세요.txt).
"""
from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

from training.common import dataset_dir, load_config, source_dir

EVAL_SETS = ("person_mot_1008",)          # scoring ground truth: never trained on unless allow_eval


def build(cfg: dict, log=print) -> Path:
    import cv2
    import numpy as np
    from training.person.eval import load_mot
    d = cfg["dataset"]
    names = d.get("classes", ["person"])
    out = dataset_dir("person", d["name"])
    srcs = [(source_dir(s["path"]), s) for s in d.get("sources", [])]
    if not srcs:
        raise ValueError("학습 클립이 없습니다 ([[dataset.sources]]). training/person/README.md 의 '학습 데이터'")
    for p, _ in srcs:
        if not (p / "gt" / "gt.txt").exists() or not (p / "frames.zip").exists():
            raise FileNotFoundError(f"{p}: frames.zip 과 gt/gt.txt 가 있는 클립 폴더가 아닙니다")
        if any(e in p.parts for e in EVAL_SETS) and not d.get("allow_eval"):
            raise ValueError(f"{p} 는 채점용 정답입니다. 학습에 넣으면 채점할 자료가 없어집니다 (꼭 써야 하면 allow_eval = true)")
    if out.exists():
        shutil.rmtree(out)
    counts = {"train": 0, "val": 0}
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
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnc: {len(names)}\n"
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
