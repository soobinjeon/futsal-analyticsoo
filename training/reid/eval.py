"""How well a ReID model tells our players apart, on the player-tracking ground truth (datasets/person_mot_1008):
crops of players 1-10 from each clip's first half are queries, the second half is the gallery. Reports rank-1 and
mAP over all players, and within a team only (same bibs: what the tracker finds hardest).

    python -m training.reid.eval reid                 # registry name or weights file
    python -m training.reid.eval reid --every 10 --min-height 40
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

from futsal import models
from training.person.eval import clips, gt_dir, load_mot


def crops_embeddings(clip: Path, embed, every: int, min_h: float):
    import cv2
    gt = load_mot(clip / "gt" / "gt.txt")
    feats, ids, frames = [], [], []
    with zipfile.ZipFile(clip / "frames.zip") as z:
        for fr in sorted(gt)[::every]:
            boxes = [g for g in gt[fr] if g[5] == 1 and 1 <= g[4] <= 10 and g[3] - g[1] >= min_h]
            if not boxes:
                continue
            img = cv2.imdecode(np.frombuffer(z.read(f"{fr:05d}.jpg"), np.uint8), cv2.IMREAD_COLOR)
            feats.append(embed(img, np.array([b[:4] for b in boxes])))
            ids += [b[4] for b in boxes]
            frames += [fr] * len(boxes)
    return np.concatenate(feats), np.array(ids), np.array(frames)


def rank_scores(q, qid, g, gid) -> dict:
    sim = q @ g.T
    r1, aps = [], []
    for i in range(len(q)):
        order = np.argsort(-sim[i])
        hit = gid[order] == qid[i]
        if not hit.any():
            continue
        r1.append(bool(hit[0]))
        k = np.flatnonzero(hit)
        aps.append(np.mean((np.arange(len(k)) + 1) / (k + 1)))
    return {"queries": len(r1), "rank1": round(float(np.mean(r1)), 3), "mAP": round(float(np.mean(aps)), 3)}


def evaluate(weights: str, every: int = 10, min_h: float = 40.0, root: Path | None = None, log=print) -> dict:
    from futsal.detect.reid import reid_embedder
    root = root or gt_dir()
    embed = reid_embedder(weights)
    res = {"weights": weights, "every": every, "min_height_px": min_h, "clips": {}}
    for clip in clips(root):
        notes = json.loads((clip / "gt_ai_corrected_notes.json").read_text(encoding="utf-8"))
        team = {pid: name[0] for name, pid in notes["persons"].items()}        # Y... / O...
        f, ids, frames = crops_embeddings(clip, embed, every, min_h)
        half = np.median(frames)
        qm, gm = frames < half, frames >= half
        r = {"all": rank_scores(f[qm], ids[qm], f[gm], ids[gm])}
        for t in sorted(set(team.values())):
            tq = qm & np.isin(ids, [p for p, x in team.items() if x == t])
            tg = gm & np.isin(ids, [p for p, x in team.items() if x == t])
            r[f"team_{t}"] = rank_scores(f[tq], ids[tq], f[tg], ids[tg])
        res["clips"][clip.name] = r
        log(f"{clip.name}: " + " | ".join(f"{k} rank-1 {v['rank1']:.3f} mAP {v['mAP']:.3f} ({v['queries']})" for k, v in r.items()))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m training.reid.eval", description="ReID 모델이 우리 선수를 얼마나 구별하는지")
    ap.add_argument("model", help="configs/models.toml 이름(reid) 또는 weights 파일")
    ap.add_argument("--every", type=int, default=10, help="몇 장마다 한 장 (클립당 1200장, 초당 10장)")
    ap.add_argument("--min-height", type=float, default=40.0, help="이보다 작은 박스는 뺌 (px)")
    ap.add_argument("--out", default=None, help="결과 JSON 파일")
    a = ap.parse_args(argv)
    res = evaluate(models.resolve(a.model), a.every, a.min_height)
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
