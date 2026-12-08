"""Ball ground truth for more of a recording (docs/ball-3d.md section 18): pictures of both cameras every STEP s, a
page on which a person marks the match ball, starting from the path's ball, and the answer in the files that
eval.load_gt reads.

    python -m training.ball.gt_new cut GT_DIR VIDEO1 VIDEO2 PTS1.npy PTS2.npy SHIFT FROM-TO[,FROM-TO ...]
                                   [--step 0.5] [--path PATH.npz] [--cands CAM1.csv CAM2.csv]
    python -m training.ball.gt_new page  GT_DIR
    python -m training.ball.gt_new merge GT_DIR LABELS.json [LABELS.json ...] [--write]

cut    FROM-TO are seconds of cam2's clock (cam1 = cam2 + SHIFT, game.py's --shift). For every moment, the frame of
       each camera nearest to it is read (in order, with grab: seeking is not exact on these videos) and written as
       GT_DIR/images/<cam>_f<N>_t<T>.jpg, T the moment (cam2's seconds) and N = round(T * 30). GT_DIR/frames.json
       holds the frame of every N ({"cam1": [...], "cam2": [...]}, 0 where there is no picture), in the form of
       research/ball3d/clip_frames.py: game.py, labels.py and path.py take it after --gt GT_DIR, and so does
       training.ball.seq.score frames.
       One page per stretch, GT_DIR/label_<FROM>.html: every picture starts with the path's ball of its camera
       (--path: path.py's OUT.npz), and the other candidates of conf >= CAND_LOW (--cands: the CSVs) are shown to be
       clicked into the ball. A ball the person clicks gets the size of a ball at that height of the picture (a
       straight line through the path's boxes of that camera). GT_DIR/static_clusters.csv: the cells of the picture
       where candidates stay through a stretch (spare balls parked off the court; eval.load_parked leaves them out
       of the count).
page   writes the pages again from GT_DIR/label_pages.json (after a change to gt_label.html), without the videos.
merge  reads the files the pages saved and prints what is in them; --write writes GT_DIR/gt.csv (file, cam, t,
       box, how) and GT_DIR/gt_files.txt (the pictures that were looked at and not marked unclear: eval.load_gt
       counts only those).
The pictures show people: GT_DIR stays in the data folder (FUTSAL_DATA/datasets), as ball_gt_1103 does.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from . import eval as score

RATE = 30                        # a picture's N: its moment in 30ths of a second
CAND_LOW, CAND_MAX = 0.2, 4      # the other candidates shown on a picture
SAME_PX = 12.0                   # a candidate this near the path's box is that box
SNAP = 1.0                       # the path's box goes onto a candidate of the picture's frame this many box widths near
STAY_PX, STAY_SHARE, STAY_LOW = 12, 0.5, 0.1    # cells (px) with a candidate in at least this share of a stretch's frames
CAMS = ("cam1", "cam2")
HOW = {0: "경로(두 카메라)", 1: "경로(cam1만)", 2: "경로(cam2만)", 3: "경로(뜬 공, cam1)", 4: "경로(뜬 공, cam2)",
       5: "경로(cam1 토막)", 6: "경로(cam2 토막)", 7: "경로(포물선)", 8: "경로(튀김)", 10: "경로(사이 채움)"}
FIELDS = ["file", "cam", "t", "x1", "y1", "x2", "y2", "how"]
PAGES = "label_pages.json"       # what the pages show, kept so that `page` can write them again


def stretches(arg: str) -> list:
    return [tuple(float(v) for v in part.split("-")) for part in arg.split(",")]


def picture(cam: str, t: float) -> str:
    return f"{cam}_f{round(t * RATE):06d}_t{t:08.3f}.jpg"


def nearest(times: np.ndarray, t: float) -> int:
    i = int(np.searchsorted(times, t))
    if i <= 0:
        return 0
    if i >= len(times):
        return len(times) - 1
    return i if times[i] - t < t - times[i - 1] else i - 1


def read_candidates(path: str, keep: set, low: float) -> dict:
    """{result number: (k, 5)} of the CSV's candidates of conf >= low at the results in keep (game.results: the
    i-th different t is result i)."""
    out, last, i = {}, None, -1
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["t"] != last:
                i, last = i + 1, r["t"]
            if i in keep and r["x1"] and float(r["conf"]) >= low:
                out.setdefault(i, []).append([float(r[c]) for c in ("x1", "y1", "x2", "y2", "conf")])
    return {k: np.array(v, float) for k, v in out.items()}


def snap(pb: list, C: np.ndarray) -> tuple:
    """(box, moved): the path's box put on the best candidate (C: (k, 5) of the picture's own frame) whose centre is
    within SNAP box widths. The path's cam1 box is at cam2's moment, up to half a frame from cam1's frame: a fast ball is
    beside it (12/1: two of twelve boxes by half a ball)."""
    if not len(C):
        return pb, False
    w = max(pb[2] - pb[0], 4.0)
    d = np.hypot((C[:, 0] + C[:, 2] - pb[0] - pb[2]) / 2, (C[:, 1] + C[:, 3] - pb[1] - pb[3]) / 2)
    ok = np.flatnonzero(d <= SNAP * w)
    if not len(ok):
        return pb, False
    j = ok[np.argmax(C[ok, 4])]
    return [round(float(v), 1) for v in C[j, :4]], bool(d[j] > 1.0)


def size_line(boxes: np.ndarray) -> list:
    """[a, b]: a ball's size (px, the mean of its width and height) at the picture's row y is a + b y."""
    if len(boxes) < 20:
        return [float(np.median((boxes[:, 2] - boxes[:, 0] + boxes[:, 3] - boxes[:, 1]) / 2)) if len(boxes) else 14.0, 0.0]
    y = (boxes[:, 1] + boxes[:, 3]) / 2
    s = (boxes[:, 2] - boxes[:, 0] + boxes[:, 3] - boxes[:, 1]) / 2
    b, a = np.polyfit(y, s, 1)
    return [round(float(a), 3), round(float(b), 5)]


def staying(cands: dict, frames: list) -> list:
    """[(x, y)] of the cells where a candidate of conf >= STAY_LOW is in at least STAY_SHARE of the frames."""
    seen = {}
    for k in frames:
        B = cands.get(k, np.zeros((0, 5)))
        B = B[B[:, 4] >= STAY_LOW]
        for cell in {(int((b[0] + b[2]) / 2 // STAY_PX), int((b[1] + b[3]) / 2 // STAY_PX)) for b in B}:
            seen[cell] = seen.get(cell, 0) + 1
    return [((cx + 0.5) * STAY_PX, (cy + 0.5) * STAY_PX) for (cx, cy), n in seen.items() if n >= STAY_SHARE * len(frames)]


def read_frames(video: str, need: dict, out: Path) -> tuple:
    """Write the frames need {frame: [file]} of the video (read in order) to out; (width, height, frames written)."""
    import cv2
    cap = cv2.VideoCapture(video)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    idx, got, end = 0, 0, max(need)
    while idx <= end and cap.grab():
        if idx in need:
            ok, img = cap.retrieve()
            if ok:
                for f in need[idx]:
                    cv2.imwrite(str(out / f), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                got += 1
        idx += 1
    return w, h, got


def cut(a: list) -> None:
    opt = {"--step": "0.5", "--path": None}
    cands_files = None
    if "--cands" in a:
        i = a.index("--cands")
        cands_files, a = a[i + 1:i + 3], a[:i] + a[i + 3:]
    for k in list(opt):
        if k in a:
            i = a.index(k)
            opt[k], a = a[i + 1], a[:i] + a[i + 2:]
    root, videos, pts_files, shift, parts = Path(a[0]), a[1:3], a[3:5], float(a[5]), stretches(a[6])
    step = float(opt["--step"])
    times = [np.load(p) for p in pts_files]
    (root / "images").mkdir(parents=True, exist_ok=True)
    # the pictures: (stretch, moment, {cam: frame})
    pics = []
    for s, (t0, t1) in enumerate(parts):
        for k in range(int(round((t1 - t0) / step))):
            t = round(t0 + k * step, 3)
            pics.append((s, t, {CAMS[0]: nearest(times[0], t + shift), CAMS[1]: nearest(times[1], t)}))
    path = np.load(opt["--path"]) if opt["--path"] else None
    row_of = {int(f): i for i, f in enumerate(path["frame"])} if path is not None else {}
    keep = {cam: {p[2][cam] for p in pics} for cam in CAMS}
    cands = {cam: read_candidates(f, keep[cam], STAY_LOW) for cam, f in zip(CAMS, cands_files)} if cands_files else {c: {} for c in CAMS}
    size = {cam: [14.0, 0.0] for cam in CAMS}
    if path is not None:
        for n, cam in enumerate(CAMS):
            B = path[f"box{n + 1}"]
            size[cam] = size_line(B[np.isfinite(B[:, 0])])
    # the frames, in order
    sizes = {}
    for n, cam in enumerate(CAMS):
        need = {}
        for _, t, fr in pics:
            need.setdefault(fr[cam], []).append(picture(cam, t))
        w, h, got = read_frames(videos[n], need, root / "images")
        sizes[cam] = (w, h)
        print(f"{cam}: {len(need)} frames to read, {got} written ({w} x {h})", flush=True)
    table = {}
    for cam in CAMS:
        top = max(round(t * RATE) for _, t, _ in pics)
        table[cam] = [0] * (top + 1)
        for _, t, fr in pics:
            table[cam][round(t * RATE)] = fr[cam]
    (root / "frames.json").write_text(json.dumps(table))
    statics = []
    for s, (t0, _) in enumerate(parts):
        for n, cam in enumerate(CAMS):
            frames = [fr[cam] for q, _, fr in pics if q == s]
            if cands_files:
                lo, hi = min(frames), max(frames)
                statics += [(cam, x, y, t0) for x, y in staying(cands[cam], [k for k in range(lo, hi + 1) if k in keep[cam]])]
    with open(root / "static_clusters.csv", "w", encoding="utf-8", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["id", "cam", "x", "y", "from"])
        wr.writerows([i + 1, cam, f"{x:.0f}", f"{y:.0f}", f"{t0:g}"] for i, (cam, x, y, t0) in enumerate(statics))
    pages = []
    for s, (t0, t1) in enumerate(parts):
        data = []
        for n, cam in enumerate(CAMS):
            for q, t, fr in pics:
                if q != s:
                    continue
                d = {"f": picture(cam, t), "cam": cam, "t": t, "pb": None, "src": "", "c": []}
                k2 = fr[CAMS[1]]
                if k2 in row_of:
                    b = path[f"box{n + 1}"][row_of[k2]]
                    if np.isfinite(b[0]):
                        d["pb"], d["src"] = [round(float(v), 1) for v in b[:4]], HOW.get(int(path["how"][row_of[k2]]), "경로")
                C = cands[cam].get(fr[cam], np.zeros((0, 5)))
                if d["pb"]:
                    d["pb"], moved = snap(d["pb"], C)
                    d["src"] += " · 후보에 맞춤" if moved else ""
                C = C[C[:, 4] >= CAND_LOW]
                if d["pb"]:
                    cx, cy = (d["pb"][0] + d["pb"][2]) / 2, (d["pb"][1] + d["pb"][3]) / 2
                    C = C[np.hypot((C[:, 0] + C[:, 2]) / 2 - cx, (C[:, 1] + C[:, 3]) / 2 - cy) > SAME_PX]
                d["c"] = [[round(float(v), 1) for v in b[:4]] + [round(float(b[4]), 2)] for b in C[np.argsort(-C[:, 4])][:CAND_MAX]]
                data.append(d)
        meta = {"title": f"{root.name} {t0:g}-{t1:g} s", "name": f"label_{root.name}_{t0:g}", "size": size,
                "w": sizes[CAMS[0]][0], "h": sizes[CAMS[0]][1],
                "static": [{"cam": cam, "x": x, "y": y} for cam, x, y, q in statics if q == t0]}
        pages.append({"file": f"label_{t0:g}.html", "meta": meta, "data": data})
        print(f"{t0:g}-{t1:g} s: {len(data)} pictures, the path's ball on {sum(d['pb'] is not None for d in data)}, "
              f"other candidates on {sum(bool(d['c']) for d in data)}", flush=True)
    (root / PAGES).write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    write_pages(root)
    print(f"static cells: {len(statics)}; frames.json, static_clusters.csv, {PAGES} -> {root}")


def write_pages(root: Path) -> None:
    """GT_DIR/label_<FROM>.html from GT_DIR/PAGES and gt_label.html."""
    template = (Path(__file__).parent / "gt_label.html").read_text(encoding="utf-8")
    for pg in json.loads((root / PAGES).read_text(encoding="utf-8")):
        html = template.replace("__DATA__", json.dumps(pg["data"], ensure_ascii=False)).replace("__META__", json.dumps(pg["meta"], ensure_ascii=False))
        (root / pg["file"]).write_text(html, encoding="utf-8")
        print("->", root / pg["file"])


def merge(a: list) -> None:
    root, write = Path(a[0]), "--write" in a
    files = sorted(p.name for p in (root / "images").glob("*.jpg"))
    got = {}
    for f in [x for x in a[1:] if x != "--write"]:
        for d in json.loads(Path(f).read_text(encoding="utf-8")):
            if d["file"] in got and got[d["file"]] != d:
                print(f"  {d['file']}: in two files, the later one ({f}) is taken")
            got[d["file"]] = d
    seen = [f for f in files if got.get(f, {}).get("seen")]
    unclear = [f for f in seen if got[f].get("unclear")]
    kept = [f for f in seen if not got[f].get("unclear")]
    balls = {f: got[f] for f in kept if got[f].get("ball")}
    hows = {}
    for d in balls.values():
        hows[d.get("how") or "?"] = hows.get(d.get("how") or "?", 0) + 1
    print(f"{len(files)} pictures; looked at {len(seen)}, unclear {len(unclear)} (left out), not looked at "
          f"{len(files) - len(seen)} (left out); counted {len(kept)}: a ball on {len(balls)}, none on {len(kept) - len(balls)}")
    for cam in CAMS:
        k = [f for f in kept if f.startswith(cam)]
        print(f"   {cam}: counted {len(k)}, a ball on {sum(f in balls for f in k)}")
    print("   how: " + ", ".join(f"{h} {n}" for h, n in sorted(hows.items(), key=lambda it: -it[1])))
    if not write:
        return
    with open(root / "gt.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS, quoting=csv.QUOTE_ALL)
        w.writeheader()
        for f, d in sorted(balls.items()):
            b = d["ball"]
            w.writerow({"file": f, "cam": f.split("_")[0], "t": f.rsplit("_t", 1)[1][:-4], "x1": f"{b[0]:.1f}",
                        "y1": f"{b[1]:.1f}", "x2": f"{b[2]:.1f}", "y2": f"{b[3]:.1f}", "how": d.get("how") or ""})
    (root / score.FILES).write_text("".join(f + "\n" for f in kept), encoding="utf-8")
    print("->", root / "gt.csv", "and", root / score.FILES)


def main():
    a = sys.argv[1:]
    if not a or a[0] not in ("cut", "page", "merge"):
        sys.exit(__doc__)
    if a[0] == "page":
        write_pages(Path(a[1]))
    else:
        (cut if a[0] == "cut" else merge)(a[1:])


if __name__ == "__main__":
    main()
