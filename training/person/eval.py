"""Score a person detector on the player-tracking ground truth (FUTSAL_DATA/datasets/person_mot_1008: two 2-min cam1
clips of the 10/8 match at 10 Hz, MOT 1.1, class 1 player / 2 nonplayer).

    python -m training.person.eval person                       # registry name or weights file
    python -m training.person.eval person --every 5 --imgsz 1280 --out metrics.json

A box matches an unmatched player box at IoU >= 0.5 (highest confidence first). A box that matches no player but
overlaps a nonplayer box (bench, people off the court) at IoU >= 0.5 is ignored, as TrackEval treats distractors;
every other box is a false positive. Reports AP50 and precision / recall at the pipeline's confidence floors.

Caution (datasets/person_mot_1008/읽어주세요.txt): cam1_0900 player 9's boxes in frames 930-1199 are YOLO26x boxes,
which flatters YOLO26x a little there. Tracking (IDF1, HOTA) is scored with score_mot() on a tracker's MOT file.
"""
from __future__ import annotations

import argparse
import csv
import json
import zipfile
from pathlib import Path

import numpy as np

from futsal import models, paths

IOU = 0.5
CONF_FLOORS = (0.1, 0.3)          # the pipeline's: 0.1 for tracker v2, 0.3 otherwise


def gt_dir() -> Path:
    return paths.datasets() / "person_mot_1008"


def clips(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if (p / "gt" / "gt.txt").exists() and (p / "frames.zip").exists())


def load_mot(path: Path) -> dict[int, list[tuple]]:
    """{frame: [(x1, y1, x2, y2, id, cls)]} from a MOT 1.1 file."""
    out: dict[int, list] = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row:
                continue
            fr, tid, x, y, w, h = int(row[0]), int(row[1]), *map(float, row[2:6])
            out.setdefault(fr, []).append((x, y, x + w, y + h, tid, int(row[7])))
    return out


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def mark(preds: np.ndarray, gt: list[tuple]) -> list[tuple[float, str]]:
    """(conf, "tp" | "fp" | "ignore") per predicted box (x1, y1, x2, y2, conf) of one frame."""
    players = np.array([g[:4] for g in gt if g[5] == 1]).reshape(-1, 4)
    others = np.array([g[:4] for g in gt if g[5] != 1]).reshape(-1, 4)
    order = np.argsort(-preds[:, 4]) if len(preds) else []
    ip, io = iou_matrix(preds[:, :4], players), iou_matrix(preds[:, :4], others)
    taken, out = set(), []
    for i in order:
        cand = [(ip[i, j], j) for j in range(len(players)) if j not in taken and ip[i, j] >= IOU]
        if cand:
            taken.add(max(cand)[1])
            out.append((float(preds[i, 4]), "tp"))
        elif len(others) and io[i].max() >= IOU:
            out.append((float(preds[i, 4]), "ignore"))
        else:
            out.append((float(preds[i, 4]), "fp"))
    return out


def summarize(marks: list[tuple[float, str]], n_gt: int) -> dict:
    m = sorted((c, k) for c, k in marks if k != "ignore")
    m.reverse()
    tp = np.cumsum([k == "tp" for _, k in m])
    fp = np.cumsum([k == "fp" for _, k in m])
    rec = tp / max(n_gt, 1)
    prec = tp / np.maximum(tp + fp, 1)
    ap = 0.0                                          # all-point interpolated AP
    if len(m):
        mrec = np.concatenate([[0], rec, [rec[-1]]])
        mpre = np.concatenate([[1], prec, [0]])
        mpre = np.maximum.accumulate(mpre[::-1])[::-1]
        ap = float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]))
    res = {"players": n_gt, "AP50": round(ap, 3)}
    for floor in CONF_FLOORS:
        k = sum(1 for c, _ in m if c >= floor)
        t, f = (int(tp[k - 1]), int(fp[k - 1])) if k else (0, 0)
        p, r = t / max(t + f, 1), t / max(n_gt, 1)
        res[f"conf{floor}"] = {"tp": t, "fp": f, "missed": n_gt - t, "precision": round(p, 3), "recall": round(r, 3),
                               "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}
    return res


def evaluate(weights: str, imgsz: int = 1280, every: int = 5, root: Path | None = None, device=0, log=print) -> dict:
    import cv2
    from ultralytics import YOLO
    root = root or gt_dir()
    model = YOLO(weights)
    res = {"weights": weights, "gt": str(root), "imgsz": imgsz, "every": every, "iou": IOU, "clips": {}}
    all_marks, all_gt = [], 0
    for clip in clips(root):
        gt = load_mot(clip / "gt" / "gt.txt")
        marks, n_gt = [], 0
        with zipfile.ZipFile(clip / "frames.zip") as z:
            for fr in sorted(gt)[::every]:
                img = cv2.imdecode(np.frombuffer(z.read(f"{fr:05d}.jpg"), np.uint8), cv2.IMREAD_COLOR)
                r = model.predict(img, imgsz=imgsz, conf=min(CONF_FLOORS), classes=[0], device=device, verbose=False)[0]
                preds = np.concatenate([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()[:, None]], 1)
                marks += mark(preds, gt[fr])
                n_gt += sum(1 for g in gt[fr] if g[5] == 1)
        res["clips"][clip.name] = summarize(marks, n_gt)
        all_marks += marks
        all_gt += n_gt
    res["clips"]["all"] = summarize(all_marks, all_gt)
    for name, s in res["clips"].items():
        c = s["conf0.1"]
        log(f"{name:>10}: 선수 {s['players']:5d} | AP50 {s['AP50']:.3f} | conf 0.1: P {c['precision']:.3f} "
            f"R {c['recall']:.3f} (놓침 {c['missed']}, 오검출 {c['fp']}) | conf 0.3: P {s['conf0.3']['precision']:.3f} "
            f"R {s['conf0.3']['recall']:.3f}")
    return res


def score_mot(gt_txt: str, tracker_txt: str, n_frames: int, work_dir: str) -> dict:
    """HOTA / IDF1 / MOTA of a tracker's MOT file against a clip's gt.txt with TrackEval (pip install
    git+https://github.com/JonathonLuiten/TrackEval). nonplayer rows are distractors, as in training/eval/sam3_gt.py."""
    import shutil
    import trackeval
    name = Path(gt_txt).parent.parent.name
    work = Path(work_dir)
    shutil.rmtree(work, ignore_errors=True)
    (work / "gt" / name / "gt").mkdir(parents=True)
    (work / "trackers" / "ours" / "data").mkdir(parents=True)
    shutil.copy(gt_txt, work / "gt" / name / "gt" / "gt.txt")
    shutil.copy(tracker_txt, work / "trackers" / "ours" / "data" / f"{name}.txt")
    ev = trackeval.Evaluator({"USE_PARALLEL": False, "PLOT_CURVES": False, "LOG_ON_ERROR": None, "PRINT_CONFIG": False,
                              "PRINT_RESULTS": False, "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False})
    ds = trackeval.datasets.MotChallenge2DBox({"GT_FOLDER": str(work / "gt"), "TRACKERS_FOLDER": str(work / "trackers"),
                                               "OUTPUT_FOLDER": str(work / "out"), "SKIP_SPLIT_FOL": True,
                                               "SEQ_INFO": {name: n_frames}, "TRACKERS_TO_EVAL": ["ours"], "PRINT_CONFIG": False})
    res, _ = ev.evaluate([ds], [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()])
    r = res["MotChallenge2DBox"]["ours"]["COMBINED_SEQ"]["pedestrian"]
    h, c, i = r["HOTA"], r["CLEAR"], r["Identity"]
    return {k: float(v) for k, v in {"HOTA": h["HOTA"].mean(), "DetA": h["DetA"].mean(), "AssA": h["AssA"].mean(),
                                     "IDF1": i["IDF1"], "MOTA": c["MOTA"], "IDSW": c["IDSW"]}.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m training.person.eval", description="사람 검출 모델을 10/8 선수 정답으로 채점")
    ap.add_argument("model", help="configs/models.toml 이름(person) 또는 weights 파일")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--every", type=int, default=5, help="몇 장마다 한 장 채점 (1 = 모두, 클립당 1200장)")
    ap.add_argument("--gt", default=None, help="정답 폴더 (기본: FUTSAL_DATA/datasets/person_mot_1008)")
    ap.add_argument("--out", default=None, help="결과 JSON 파일")
    a = ap.parse_args(argv)
    res = evaluate(models.resolve(a.model), a.imgsz, a.every, Path(a.gt) if a.gt else None)
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
