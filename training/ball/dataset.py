"""Ball detection dataset (YOLO format, one class "ball") from the sources a config lists. Port of
build_dataset_v3.py (ball_v3_s, 2026-12-02): our frames repeated in train so the public set does not drown them,
public frames resized back to their real aspect.

    python -m training.ball.dataset training/ball/configs/v3_s.toml

[[dataset.sources]] keys:
  path          folder, absolute or relative to FUTSAL_DATA/datasets
  layout        "yolo"     images/{train,val}/*.jpg + labels/{train,val}/*.txt   (default)
                "roboflow" {train,valid}/images/*.jpg + {train,valid}/labels/*.txt (Roboflow YOLO export)
  prefix        file name prefix in the built set (keeps sources apart)
  repeat_train  copies of each train image (default 1); val is never repeated
  resize        [w, h]: resize images (labels are ratios, unchanged). Roboflow stretched 1280x720 to 1280x1280

Out: FUTSAL_DATA/datasets/ball/<dataset.name>/{images,labels}/{train,val}, data.yaml.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import cv2

from training.common import dataset_dir, load_config, source_dir

SPLITS = {"yolo": {"train": "train", "val": "val"}, "roboflow": {"train": "train", "val": "valid"}}


def _pairs(root: Path, layout: str, split: str):
    sub = SPLITS[layout][split]
    img_dir, lbl_dir = ((root / "images" / sub, root / "labels" / sub) if layout == "yolo"
                        else (root / sub / "images", root / sub / "labels"))
    for img in sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png")):
        yield img, lbl_dir / f"{img.stem}.txt"


def build(cfg: dict, log=print) -> Path:
    d = cfg["dataset"]
    out = dataset_dir("ball", d["name"])
    missing = [s["path"] for s in d["sources"] if not source_dir(s["path"]).is_dir()]
    if missing:
        raise FileNotFoundError("데이터 원본 폴더가 없습니다: " + ", ".join(str(source_dir(m)) for m in missing)
                                + " (training/ball/README.md 의 '데이터 원본')")
    if out.exists():
        shutil.rmtree(out)
    counts = {}
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        for s in d["sources"]:
            root, layout, prefix = source_dir(s["path"]), s.get("layout", "yolo"), s["prefix"]
            repeat = int(s.get("repeat_train", 1)) if split == "train" else 1
            k = 0
            for img, lbl in _pairs(root, layout, split):
                if not lbl.exists():
                    continue                               # an image nobody labelled
                frame = cv2.imread(str(img)) if s.get("resize") else None
                if frame is not None:
                    frame = cv2.resize(frame, tuple(s["resize"]), interpolation=cv2.INTER_AREA)
                for r in range(repeat):
                    name = f"{prefix}_{img.stem}" + (f"_r{r}" if repeat > 1 else "")
                    if frame is not None:
                        cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    else:
                        shutil.copy(img, out / "images" / split / f"{name}{img.suffix}")
                    shutil.copy(lbl, out / "labels" / split / f"{name}.txt")
                    k += 1
            counts[f"{prefix}_{split}"] = k
    names = d.get("classes", ["ball"])
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnc: {len(names)}\n"
                                   f"names: {names}\n", encoding="utf-8")
    log(f"데이터셋 {out}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    return out / "data.yaml"


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if len(a) != 1:
        raise SystemExit(__doc__)
    build(load_config(a[0]))


if __name__ == "__main__":
    main()
