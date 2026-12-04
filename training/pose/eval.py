"""Score a joint model (one person per picture, 23 joints) against the teacher's labels or a checked ground truth.

    python -m training.pose.eval WEIGHTS --data pose_1008_game1 [--split val] [--out metrics.json]
    python -m training.pose.eval WEIGHTS --check CHECK.json [--out metrics.json]

--data: the pictures and labels of a dataset made by training.pose.dataset (the labels are the teacher's, so this
says how well the student copies the teacher on clips it was not trained on). --check: the rows a person accepted
or put right in service.label.joints (a real ground truth; the pictures are cut from the video the same way).
Per joint group, over the joints the reference has as seen: the distance to the reference in box heights (median,
90 %) and the share within 0.05 and 0.1 box heights. "seen" is how well the model's joint score tells the seen
joints from the hidden ones (area under the ROC curve; 0.5 = not at all). "no person" counts pictures where the
model found nobody.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from futsal import models
from training.common import dataset_dir
from training.pose.dataset import H, W, crop_matrix

GROUPS = {"head": [0, 1, 2, 3, 4], "arms": [5, 6, 7, 8, 9, 10], "hips_knees": [11, 12, 13, 14], "ankles": [15, 16],
          "feet": [17, 18, 19, 20, 21, 22]}


def predict(model, pictures: list, imgsz: int, batch: int = 64) -> np.ndarray:
    """(n, 23, 3) joints in picture px and their scores; NaN where the model found nobody. The person kept is the
    one whose box centre is nearest the picture's (the picture was cut around its person)."""
    out = np.full((len(pictures), 23, 3), np.nan, np.float32)
    for i in range(0, len(pictures), batch):
        for j, r in enumerate(model.predict(pictures[i:i + batch], imgsz=imgsz, conf=0.05, verbose=False)):
            if r.keypoints is None or not len(r.boxes):
                continue
            c = r.boxes.xywh.cpu().numpy()[:, :2]
            k = int(np.linalg.norm(c - [W / 2, H / 2], axis=1).argmin())
            out[i + j] = r.keypoints.data.cpu().numpy()[k]
    return out


def auc(score: np.ndarray, positive: np.ndarray) -> float:
    if positive.all() or not positive.any():
        return float("nan")
    order = np.argsort(score)
    rank = np.empty(len(score))
    rank[order] = np.arange(1, len(score) + 1)
    n1, n0 = positive.sum(), (~positive).sum()
    return float((rank[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def score(pred: np.ndarray, ref: np.ndarray, seen: np.ndarray, height: np.ndarray) -> dict:
    """pred (n, 23, 3), ref (n, 23, 2), seen (n, 23) bool: the reference's seen joints, height (n,) box height (same px)."""
    found = np.isfinite(pred[:, 0, 0])
    err = np.linalg.norm(pred[:, :, :2] - ref, axis=2) / height[:, None]
    out = {"people": int(len(pred)), "no_person": float(1 - found.mean()), "groups": {}}
    for g, idx in GROUPS.items():
        e = err[found][:, idx][seen[found][:, idx]]
        out["groups"][g] = {"joints": int(e.size), "median": float(np.median(e)) if e.size else None,
                            "p90": float(np.percentile(e, 90)) if e.size else None,
                            "within_0.05": float((e <= 0.05).mean()) if e.size else None,
                            "within_0.10": float((e <= 0.10).mean()) if e.size else None}
    out["seen_auc"] = auc(pred[found][:, :, 2].ravel(), seen[found].ravel())
    return out


def from_dataset(name: str, split: str):
    import cv2
    root = dataset_dir("pose", name)
    files = sorted((root / "images" / split).glob("*.jpg"))
    pictures, ref, seen, height = [], [], [], []
    for f in files:
        v = np.array((root / "labels" / split / f"{f.stem}.txt").read_text().split(), float)
        k = v[5:].reshape(23, 3)
        pictures.append(cv2.imread(str(f)))
        ref.append(k[:, :2] * [W, H]), seen.append(k[:, 2] > 0), height.append(v[4] * H)
    return pictures, np.array(ref), np.array(seen), np.array(height)


def from_check(path: Path):
    import cv2
    from service.label.frames import Videos
    chk = json.loads(path.read_text())
    videos = Videos(chk["match"], chk["videos"])
    pictures, ref, seen, height = [], [], [], []
    for it in chk["items"]:
        if it["verdict"] not in ("ok", "fixed") or it["box_wrong"]:
            continue
        img = videos.read(it["camera"], it["t"])
        M = crop_matrix(it["box"])
        pictures.append(cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR))
        kp = np.array(it["kp_fixed"] or it["kp"], float)
        ref.append(kp * M[0, 0] + M[:, 2])
        seen.append(np.array(it["vis_fixed"] or it["vis"]) == 1)
        height.append((it["box"][3] - it["box"][1]) * M[0, 0])
    return pictures, np.array(ref), np.array(seen), np.array(height)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m training.pose.eval", description="관절 모델 채점 (선생 라벨 또는 사람이 확인한 정답)")
    ap.add_argument("weights", help="모델 파일 또는 configs/models.toml 의 이름")
    ap.add_argument("--data", help="training.pose.dataset 이 만든 데이터셋 이름")
    ap.add_argument("--split", default="val")
    ap.add_argument("--check", help="service.label.joints 의 CHECK.json")
    ap.add_argument("--imgsz", type=int, default=384)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if bool(a.data) == bool(a.check):
        ap.error("--data 와 --check 중 하나를 주세요")
    from ultralytics import YOLO
    try:
        weights = models.resolve(a.weights)
    except (KeyError, FileNotFoundError):
        weights = a.weights
    pictures, ref, seen, height = from_dataset(a.data, a.split) if a.data else from_check(Path(a.check).expanduser())
    if not pictures:
        raise SystemExit("채점할 사람이 없습니다")
    m = score(predict(YOLO(weights), pictures, a.imgsz), ref, seen, height)
    m |= {"weights": str(weights), "reference": f"teacher labels of {a.data}/{a.split}" if a.data else f"checked by a person: {a.check}"}
    print(f"{m['reference']}: {m['people']} people, no person found {m['no_person']:.3f}, seen / hidden AUC {m['seen_auc']:.3f}")
    for g, v in m["groups"].items():
        if v["joints"]:
            print(f"   {g:<11} median {v['median']:.3f}  90 % {v['p90']:.3f}  within 0.05: {v['within_0.05']:.3f}  within 0.10: {v['within_0.10']:.3f}  ({v['joints']} joints, box heights)")
    if a.out:
        Path(a.out).write_text(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
