"""Score a ball model on the 11/03 ground truth (FUTSAL_DATA/datasets/ball_gt_1103: 480 frames, 2 min of both
cameras every 0.5 s, 363 balls, a match no ball model has trained on). Detection only, as result_v3s.txt "[검출만]":
boxes at conf >= 0.25, a box matches the frame's ball at IoU >= 0.3 (highest confidence first), every other box is a
false positive (the frames without a ball count too), except boxes on a parked spare ball (static_clusters.csv,
within 22 px, the rule result_v3s.txt was scored with): real balls, which the pipeline drops after detection; and
except the boxes of one picture that a person could not tell (gt_left_out.csv, training.ball.gt_more).

    python -m training.ball.eval ball                 # registry name or weights file
    python -m training.ball.eval runs/.../best.pt --imgsz 1280 1920 --out metrics.json

The ground truth had 338 balls until 2026-12-06 (gt_1103.before_more.csv), when balls that newer models found were
added: on those 338, ball_v3_s gives P 0.938 R 0.805 at 1280 and P 0.822 R 0.858 at 1920 (both cameras).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from futsal import models, paths

CONF, IOU = 0.25, 0.3
PARKED_PX = 22.0              # 00_읽어주세요.txt: "22픽셀 안에 잡힌 검출은 빼야 함"
LEFT_OUT, LEFT_PX = "gt_left_out.csv", 12.0    # one picture's boxes that are not counted (gt_more merge), and how near
FILES = "gt_files.txt"        # gt_new.py: the pictures that count


def gt_dir() -> Path:
    return paths.datasets() / "ball_gt_1103"


def load_gt(root: Path) -> tuple[list[str], dict[str, tuple]]:
    """All frame files and {file: (x1, y1, x2, y2)} of the frames with a ball. A folder of gt_new.py has gt.csv in
    place of gt_1103.csv, and FILES: only the pictures in it are counted (looked at, and not unclear)."""
    files = sorted(p.name for p in (root / "images").glob("*.jpg"))
    if (root / FILES).exists():
        listed = set((root / FILES).read_text(encoding="utf-8").split())
        files = [f for f in files if f in listed]
    name = "gt.csv" if (root / "gt.csv").exists() else "gt_1103.csv"
    with open(root / name, encoding="utf-8-sig", newline="") as f:
        gt = {r["file"]: tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2")) for r in csv.DictReader(f)}
    return files, gt


def load_parked(root: Path) -> dict[str, list[tuple[float, float]]]:
    """What is not counted: {camera: [(x, y)]} of the spare balls parked off the court (static_clusters.csv) and
    {file: [(x, y)]} of one picture's boxes that a person could not tell, or that are a second ball (LEFT_OUT)."""
    out: dict[str, list] = {}
    for name, key in (("static_clusters.csv", "cam"), (LEFT_OUT, "file")):
        if (root / name).exists():
            with open(root / name, encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    out.setdefault(r[key], []).append((float(r["x"]), float(r["y"])))
    return out


def drop_parked(preds: dict[str, list[tuple]], parked: dict[str, list]) -> dict[str, list[tuple]]:
    def on_spot(f, p):
        u, v = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
        return (any(abs(u - x) <= PARKED_PX and abs(v - y) <= PARKED_PX for x, y in parked.get(f.split("_")[0], []))
                or any(abs(u - x) <= LEFT_PX and abs(v - y) <= LEFT_PX for x, y in parked.get(f, [])))
    return {f: [p for p in ps if not on_spot(f, p)] for f, ps in preds.items()}


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def score(files: list[str], gt: dict[str, tuple], preds: dict[str, list[tuple]]) -> dict:
    """preds {file: [(x1, y1, x2, y2, conf)]} -> counts, P/R/F1, mean IoU and centre error of the matches."""
    tp = fp = 0
    ious, errs = [], []
    for f in files:
        boxes = sorted((p for p in preds.get(f, []) if p[4] >= CONF), key=lambda p: -p[4])
        target = gt.get(f)
        for p in boxes:
            v = iou(p, target) if target is not None else 0.0
            if target is not None and v >= IOU:
                tp += 1
                ious.append(v)
                errs.append((((p[0] + p[2]) - (target[0] + target[2])) ** 2
                             + ((p[1] + p[3]) - (target[1] + target[3])) ** 2) ** 0.5 / 2)
                target = None                              # one ball per frame
            else:
                fp += 1
    n_gt = sum(1 for f in files if f in gt)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / n_gt if n_gt else 0.0
    return {"gt": n_gt, "matched": tp, "missed": n_gt - tp, "false": fp, "precision": round(p, 3), "recall": round(r, 3),
            "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
            "iou_mean": round(sum(ious) / len(ious), 3) if ious else None,
            "center_err_px": round(sum(errs) / len(errs), 2) if errs else None}


def predict(weights: str, root: Path, files: list[str], imgsz: int, device=0) -> dict[str, list[tuple]]:
    from ultralytics import YOLO
    model = YOLO(weights)
    out = {}
    for f in files:
        r = model.predict(str(root / "images" / f), imgsz=imgsz, conf=0.1, device=device, verbose=False)[0]
        out[f] = [(*(round(v, 1) for v in b.xyxy[0].tolist()), round(float(b.conf[0]), 3)) for b in r.boxes]
    return out


def evaluate(weights: str, imgszs=(1280, 1920), root: Path | None = None, log=print) -> dict:
    root = root or gt_dir()
    files, gt = load_gt(root)
    parked = load_parked(root)
    res = {"weights": weights, "gt": str(root), "conf": CONF, "iou": IOU, "parked_px": PARKED_PX, "by_imgsz": {}}
    for imgsz in imgszs:
        preds = drop_parked(predict(weights, root, files, imgsz), parked)
        rows = {cam: score([f for f in files if f.startswith(cam)], gt, preds) for cam in ("cam1", "cam2")}
        rows["all"] = score(files, gt, preds)
        res["by_imgsz"][str(imgsz)] = rows
        for cam, s in rows.items():
            log(f"imgsz {imgsz} {cam:>4}: 정답 {s['gt']:3d} 맞춤 {s['matched']:3d} 놓침 {s['missed']:3d} 오검출 {s['false']:3d}"
                f" | P {s['precision']:.3f} R {s['recall']:.3f} F1 {s['f1']:.3f} | IoU {s['iou_mean']} | 중심 오차 {s['center_err_px']}px")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m training.ball.eval", description="공 모델을 11/03 정답으로 채점 (검출만)")
    ap.add_argument("model", help="configs/models.toml 이름(ball) 또는 weights 파일")
    ap.add_argument("--imgsz", type=int, nargs="+", default=[1280, 1920])
    ap.add_argument("--gt", default=None, help="정답 폴더 (기본: FUTSAL_DATA/datasets/ball_gt_1103)")
    ap.add_argument("--out", default=None, help="결과 JSON 파일")
    a = ap.parse_args(argv)
    res = evaluate(models.resolve(a.model), a.imgsz, Path(a.gt) if a.gt else None)
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
