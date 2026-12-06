"""More balls for the ball ground truth: what newer models find on its pictures and it does not have.

    python -m training.ball.gt_more page  GT_DIR NAME=BOXES.csv [NAME=BOXES.csv ...] [--low 0.4]
    python -m training.ball.gt_more merge GT_DIR gt_review_more.json [--write]

The ground truth (GT_DIR/gt_1103.csv) was made by a person looking at the candidates of SAM 3 and of the ball model
of that time; a ball that neither found is in it only if the person saw it in the whole picture. A better model
finds such balls, and eval.py counts them as false. BOXES.csv is a model's boxes on the ground-truth pictures
(file,x1,y1,x2,y2,conf: training.ball.seq.score --boxes).

page   GT_DIR/review_more.html: every picture where a model has a box of conf >= LOW that is not the picture's
       ball (IoU < eval.IOU, or the picture has none) and not on a parked spare ball. The ball of the ground truth
       is shown as "ball", the new boxes as "?"; the person clicks them to ball / not, or clicks a ball nobody
       found. The page keeps its state in the browser and saves gt_review_more.json. Open it from GT_DIR (it shows
       images/<file>); it holds pictures of people, so it stays in the data folder.
merge  reads that file and prints what changes; --write puts it into gt_1103.csv (the old file is kept as
       gt_1103.before_more.csv). A picture has one ball:
         the old ball set to "not"                 it is taken out
         one new box set to "ball", no old ball    it becomes the picture's ball ("추가(새 모델)")
         a new box set to "ball" on the old one    the ball's box becomes the box around both (a smeared ball, or the
                                                   picture and the video's frame are a frame apart) ("넓힘(새 모델)")
         a new box set to "ball" away from it      the old one stays; the new one is another ball: left out of the count
         several new boxes set to "ball"           the first (highest conf) is taken, and the picture is named
         a click, no ball from the above           a box of the size of the nearest balls of that camera
         "?" left                                  the box is left out of the count, the picture is named
       Boxes left out go to GT_DIR/gt_left_out.csv (file,x,y,why), which eval.load_parked reads: a model's box there
       is neither a hit nor false.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from . import eval as score

NEW_ID = 1000                    # ids from here are the new boxes; 1 is the ball of the ground truth
SAME_PX = 12.0                   # boxes of two models with centres this close are one box
OLD, HOW, WIDER = "지금 정답", "추가(새 모델)", "넓힘(새 모델)"


def read_boxes(path: str) -> dict:
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["file"], []).append(tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2", "conf")))
    return out


def candidates(models: dict, files: list, gt: dict, parked: dict, low: float) -> list:
    """The page's data: [{"f": file, "c": [{"id", "b": box, "src", "init"}]}] of the pictures with a box to look at."""
    data, cid = [], NEW_ID
    for f in files:
        found = []                                                     # [box, {model: conf}]
        for name, boxes in models.items():
            for b in score.drop_parked({f: [b for b in boxes.get(f, []) if b[4] >= low]}, parked)[f]:
                if f in gt and score.iou(b, gt[f]) >= score.IOU:
                    continue
                c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
                same = next((it for it in found if np.linalg.norm(c - [(it[0][0] + it[0][2]) / 2, (it[0][1] + it[0][3]) / 2]) < SAME_PX), None)
                if same:
                    same[1][name] = max(same[1].get(name, 0.0), b[4])
                else:
                    found.append([list(b[:4]), {name: b[4]}])
        if not found:
            continue
        c = [{"id": 1, "b": list(gt[f]), "src": OLD, "init": "ball"}] if f in gt else []
        for box, src in sorted(found, key=lambda it: -max(it[1].values())):
            cid += 1
            c.append({"id": cid, "b": box, "src": " ".join(f"{k} {v:.2f}" for k, v in sorted(src.items())), "init": "?"})
        data.append({"f": f, "c": c})
    return data


def size_near(gt: dict, cam: str, xy, k: int = 5) -> float:
    """The size (px) of the k balls of that camera nearest to the picture point xy."""
    b = np.array([v for f, v in gt.items() if f.startswith(cam)])
    d = np.linalg.norm((b[:, :2] + b[:, 2:]) / 2 - np.asarray(xy, float), axis=1)
    near = b[np.argsort(d)[:k]]
    return float(np.median((near[:, 2] - near[:, 0] + near[:, 3] - near[:, 1]) / 2))


def merged(review: list, gt: dict) -> tuple[dict, list, list]:
    """({file: (box, how)} for the pictures that change (box None: no ball any more), [notes],
    [(file, x, y, why)] of the boxes to leave out of the count)."""
    change, notes, out = {}, [], []
    centre = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)  # noqa: E731
    for d in review:
        f = d["file"]
        old = next((c for c in d["cands"] if c["id"] < NEW_ID), None)
        new = [c for c in d["cands"] if c["id"] >= NEW_ID]
        balls = [c for c in new if c["label"] == "ball"]
        keep_old = old is not None and old["label"] == "ball"
        for c in d["cands"]:
            if c["label"] == "?":
                out.append((f, *centre(c["box"]), "?"))
        if any(c["label"] == "?" for c in d["cands"]):
            notes.append(f"{f}: a box is still '?', left out")
        if old is not None and not keep_old:
            change[f] = (None, "")
        if balls and not keep_old:
            change[f] = (tuple(balls[0]["box"]), HOW)
            if len(balls) > 1:
                notes.append(f"{f}: {len(balls)} new boxes set to ball, the first is taken")
        elif d["added"] and not keep_old:
            x, y = d["added"][0]
            h = size_near(gt, f.split("_")[0], (x, y)) / 2
            change[f] = ((x - h, y - h, x + h, y + h), "추가(크기 추정)")
            if len(d["added"]) > 1:
                notes.append(f"{f}: {len(d['added'])} clicks, the first is taken")
        elif keep_old:
            box = tuple(float(v) for v in old["box"])
            for c in balls:
                if score.iou(tuple(c["box"]), box) > 0:
                    box = (min(box[0], c["box"][0]), min(box[1], c["box"][1]), max(box[2], c["box"][2]), max(box[3], c["box"][3]))
                else:
                    out.append((f, *centre(c["box"]), "ball"))
                    notes.append(f"{f}: another ball beside the ground truth's, left out")
            for x, y in d["added"]:
                out.append((f, float(x), float(y), "ball"))
                notes.append(f"{f}: a click beside the ground truth's ball, left out")
            if box != tuple(float(v) for v in old["box"]):
                change[f] = (box, WIDER)
                notes.append(f"{f}: the ball's box is made wider, around the new box on it")
    return change, notes, out


def main():
    a = sys.argv[1:]
    cmd, root = a[0], Path(a[1])
    files, gt = score.load_gt(root)
    parked = score.load_parked(root)
    if cmd == "page":
        low = 0.4
        if "--low" in a:
            i = a.index("--low")
            low, a = float(a[i + 1]), a[:i] + a[i + 2:]
        models = {x.split("=", 1)[0]: read_boxes(x.split("=", 1)[1]) for x in a[2:]}
        data = candidates(models, files, gt, parked, low)
        html = (Path(__file__).parent / "gt_review.html").read_text(encoding="utf-8")
        static = [{"cam": cam, "x": x, "y": y} for cam, pts in parked.items() for x, y in pts]
        html = html.replace("__DATA__", json.dumps(data, ensure_ascii=False)).replace("__STATIC__", json.dumps(static))
        html = html.replace("__KEY__", f"gt_more_{root.name}_{len(data)}_{sum(len(d['c']) for d in data)}")
        (root / "review_more.html").write_text(html, encoding="utf-8")
        print(f"{len(data)} pictures, {sum(c['init'] == '?' for d in data for c in d['c'])} boxes to look at "
              f"({sum(d['f'] in gt for d in data)} of the pictures have a ball in the ground truth) -> {root / 'review_more.html'}")
    elif cmd == "merge":
        change, notes, out = merged(json.loads(Path(a[2]).read_text(encoding="utf-8")), gt)
        added = sum(f not in gt and b is not None for f, (b, _) in change.items())
        wider = sum(how == WIDER for _, how in change.values())
        moved = sum(f in gt and b is not None for f, (b, _) in change.items()) - wider
        gone = sum(b is None for b, _ in change.values())
        print(f"{len(gt)} balls now; {added} added, {moved} moved to another box, {wider} made wider, {gone} taken out -> "
              f"{len(gt) + added - gone}; {len(out)} boxes left out of the count")
        for n in notes:
            print("  ", n)
        if "--write" in a:
            path = root / "gt_1103.csv"
            with open(path, encoding="utf-8-sig", newline="") as fh:
                rows = {r["file"]: r for r in csv.DictReader(fh)}
            (root / "gt_1103.before_more.csv").write_bytes(path.read_bytes())
            for f, (b, how) in change.items():
                rows.pop(f, None)
                if b is not None:
                    cam, t = f.split("_")[0], float(f.rsplit("_t", 1)[1][:-4])
                    rows[f] = {"file": f, "cam": cam, "t": str(t), "x1": f"{b[0]:.1f}", "y1": f"{b[1]:.1f}", "x2": f"{b[2]:.1f}", "y2": f"{b[3]:.1f}", "how": how}
            with open(path, "w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(fh, ["file", "cam", "t", "x1", "y1", "x2", "y2", "how"], quoting=csv.QUOTE_ALL)
                w.writeheader()
                w.writerows(rows[f] for f in sorted(rows))
            with open(root / score.LEFT_OUT, "w", encoding="utf-8-sig", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["file", "x", "y", "why"])
                w.writerows([f, f"{x:.1f}", f"{y:.1f}", why] for f, x, y, why in out)
            print("->", path, "and", root / score.LEFT_OUT)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
