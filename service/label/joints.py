"""Check a sample of pre-labels by eye: is the box right, are the 23 joints right? (docs/prelabel.md)

    python -m service.label.joints CHECK.json LABEL_DIR MATCH [--n 300] [--flagged 60] [--clips 360-120 ...] [--port 8091]
    python -m service.label.joints CHECK.json --report

The first run draws the sample and writes it to CHECK.json; later runs go on with that file. The sample is n rows
that passed build.py's checks and `flagged` rows that are on its list, people on the court with joints, the same
number from every group of camera x box height (under 80 px, 80-140, over 140) x "has a hidden joint" as far as the
group has rows (--clips: only from these clips, e.g. the ones kept for scoring). The page (127.0.0.1 only) shows
one person at a time with the teacher's joints; the person accepts them, drags a joint to where it is, clicks one
to switch seen / hidden, or says that the box is wrong. What was accepted or put right is a joint ground truth for
that row, so the frames in CHECK.json must stay out of training. --report prints how often the teacher was right.

Somebody who sees the teacher's joints first tends to accept them: the share "right" is an upper bound.
"""
from __future__ import annotations

import argparse
import http.server
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "prelabel"))
from build import CAMS, load  # noqa: E402

from service.label.frames import Videos, window  # noqa: E402

HERE = Path(__file__).resolve().parent
HEIGHTS = (0, 80, 140, 10 ** 6)
GROUPS = {"머리": [0, 1, 2, 3, 4], "어깨·팔": [5, 6, 7, 8, 9, 10], "골반·무릎": [11, 12, 13, 14], "발목": [15, 16],
          "발": [17, 18, 19, 20, 21, 22]}


def draw_sample(labels: Path, match: str, n: int, flagged: int, clips: list[str] | None, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    pool = {False: {}, True: {}}                                   # on the list? -> group -> rows
    meta0 = None
    for p in sorted(labels.glob(f"{match}_*-*.npz")):
        meta, cams = load(p)
        if clips and meta["window"] not in clips:
            continue
        meta0 = meta0 or meta
        for c in CAMS:
            d = cams[c]
            ok = np.flatnonzero(d["court"] & (d["src"] == 0) & np.isfinite(d["kp"][:, :, 0]).all(1))
            h = d["box"][ok, 3] - d["box"][ok, 1]
            for i, hh in zip(ok, h):
                g = (c, int(np.searchsorted(HEIGHTS, hh, side="right")) - 1, bool((d["vis"][i] == 0).any()))
                pool[bool(d["look"][i])].setdefault(g, []).append((meta["window"], c, int(i)))
    assert meta0, f"no clip files of {match} in {labels}"
    items = []
    for listed, want in ((False, n), (True, flagged)):
        groups = {g: [rows[j] for j in rng.permutation(len(rows))] for g, rows in sorted(pool[listed].items())}
        picked = []
        while len(picked) < want and any(groups.values()):             # one from every group in turn
            for g in list(groups):
                if groups[g] and len(picked) < want:
                    picked.append(groups[g].pop())
        items += picked
    order = rng.permutation(len(items))                                # the person does not see which are flagged
    cache = {}
    out = []
    for j in order:
        clip, cam, i = items[j]
        if clip not in cache:
            cache[clip] = load(labels / f"{match}_{clip}.npz")[1]
        d = cache[clip][cam]
        out.append({"clip": clip, "camera": cam, "row": i, "frame": int(d["frame"][i]), "t": round(float(d["t"][i]), 3),
                    "box": [round(float(v), 1) for v in d["box"][i]], "look": int(d["look"][i]), "track": int(d["track"][i]),
                    "kp": [[round(float(x), 1), round(float(y), 1)] for x, y, _ in d["kp"][i]],
                    "vis": [int(v) for v in d["vis"][i]], "verdict": None, "box_wrong": False, "kp_fixed": None, "vis_fixed": None})
    return {"match": match, "videos": meta0["videos"], "joints": meta0["joints"], "items": out}


def report(check: dict) -> str:
    """How often the teacher was right, among the rows somebody decided on (not "unsure")."""
    lines = []
    for name, pick in (("passed the checks", lambda it: it["look"] == 0), ("on the list", lambda it: it["look"] != 0)):
        its = [it for it in check["items"] if pick(it) and it["verdict"] in ("ok", "fixed")]
        if not its:
            lines.append(f"{name}: nothing checked yet ({sum(1 for it in check['items'] if pick(it))} in the sample)")
            continue
        h = np.array([it["box"][3] - it["box"][1] for it in its])
        kp = np.array([it["kp"] for it in its], float)
        fx = np.array([it["kp_fixed"] or it["kp"] for it in its], float)
        vis, vf = np.array([it["vis"] for it in its]), np.array([it["vis_fixed"] or it["vis"] for it in its])
        moved = np.linalg.norm(kp - fx, axis=2) > 0
        err = np.linalg.norm(kp - fx, axis=2) / h[:, None]
        box_bad = np.array([it["box_wrong"] for it in its])
        clean = ~moved.any(1) & (vis == vf).all(1) & ~box_bad
        lines.append(f"{name}: {len(its)} people checked ({sum(1 for it in check['items'] if pick(it) and it['verdict'] == 'unsure')} unsure, "
                     f"{sum(1 for it in check['items'] if pick(it) and it['verdict'] is None)} to do) | nothing changed {clean.mean():.3f} | "
                     f"box wrong {box_bad.mean():.3f} | joints moved {moved.mean():.3f} | seen / hidden switched {(vis != vf).mean():.3f}")
        lines.append("   joints moved, share (median move of those, in box heights): "
                     + "  ".join(f"{g} {moved[:, idx].mean():.3f} ({np.median(err[:, idx][moved[:, idx]]) if moved[:, idx].any() else 0:.3f})"
                                 for g, idx in GROUPS.items()))
    return "\n".join(lines)


class Check:
    def __init__(self, file: Path):
        self.file = file
        self.data = json.loads(file.read_text())
        self.videos = Videos(self.data["match"], self.data["videos"])
        self.thumbs = file.with_name(file.stem + "_thumbs")
        self.thumbs.mkdir(exist_ok=True)

    def view(self, i: int) -> tuple[int, int, int, int]:
        return window(self.data["items"][i]["box"], (1080, 1920), 1.6, (0.35, 0.3), 0.6)

    def picture(self, i: int) -> bytes | None:
        f = self.thumbs / f"{i}.jpg"
        if f.exists():
            return f.read_bytes()
        it = self.data["items"][i]
        img = self.videos.read(it["camera"], it["t"])
        if img is None:
            return None
        x1, y1, x2, y2 = window(it["box"], img.shape, 1.6, (0.35, 0.3), 0.6)
        ok, jpg = cv2.imencode(".jpg", img[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 92])
        f.write_bytes(jpg.tobytes())
        return jpg.tobytes()

    def page_data(self) -> dict:
        items = []
        for i, it in enumerate(self.data["items"]):
            x1, y1, x2, y2 = self.view(i)
            items.append({k: it[k] for k in ("camera", "t", "box", "kp", "vis", "verdict", "box_wrong", "kp_fixed", "vis_fixed")}
                         | {"view": [x1, y1, x2, y2]})
        return {"match": self.data["match"], "joints": self.data["joints"], "items": items}

    def save(self, i: int, body: dict):
        it = self.data["items"][i]
        assert body["verdict"] in (None, "ok", "fixed", "unsure") and isinstance(body["box_wrong"], bool)
        for k in ("kp_fixed", "vis_fixed"):
            assert body[k] is None or len(body[k]) == 23
        it.update({k: body[k] for k in ("verdict", "box_wrong", "kp_fixed", "vis_fixed")})
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False))
        tmp.replace(self.file)


def handler(check: Check):
    class Handler(http.server.BaseHTTPRequestHandler):
        def send(self, body: bytes, kind: str, code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store" if kind.startswith("application/json") else "max-age=3600")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/":
                return self.send((HERE / "joints.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/data":
                return self.send(json.dumps(check.page_data(), ensure_ascii=False).encode(), "application/json")
            part = path.strip("/").split("/")
            if len(part) == 2 and part[0] == "picture":
                try:
                    i = int(part[1].removesuffix(".jpg"))
                    jpg = check.picture(i) if 0 <= i < len(check.data["items"]) else None
                except ValueError:
                    jpg = None
                if jpg:
                    return self.send(jpg, "image/jpeg")
            self.send(b"not found", "text/plain", 404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            part = self.path.strip("/").split("/")
            if len(part) != 2 or part[0] != "save" or not 0 < n < 100_000:
                return self.send(b"not found", "text/plain", 404)
            try:
                i = int(part[1])
                assert 0 <= i < len(check.data["items"])
                check.save(i, json.loads(self.rfile.read(n)))
            except (ValueError, AssertionError, KeyError, TypeError):
                return self.send(b"bad item", "text/plain", 400)
            self.send(b"{}", "application/json")

        def log_message(self, *args):
            pass
    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m service.label.joints", description="사전 라벨 표본을 눈으로 확인 (박스, 관절 23개)")
    ap.add_argument("check", help="표본과 확인 결과를 두는 파일 (없으면 새로 뽑음)")
    ap.add_argument("labels", nargs="?", help="클립 파일(.npz) 폴더")
    ap.add_argument("match", nargs="?")
    ap.add_argument("--n", type=int, default=300, help="검사를 통과한 줄에서 뽑을 수")
    ap.add_argument("--flagged", type=int, default=60, help="확인 목록에 있는 줄에서 뽑을 수")
    ap.add_argument("--clips", nargs="*", help="이 클립에서만 뽑음 (예: 360-120 480-120)")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--report", action="store_true", help="확인 결과를 출력하고 끝냄")
    a = ap.parse_args(argv)
    file = Path(a.check).expanduser().resolve()
    if a.report:
        return print(report(json.loads(file.read_text())))
    if not file.exists():
        if not (a.labels and a.match):
            ap.error("새 표본을 뽑으려면 LABEL_DIR 과 MATCH 가 필요합니다")
        file.write_text(json.dumps(draw_sample(Path(a.labels).expanduser(), a.match, a.n, a.flagged, a.clips), ensure_ascii=False))
    check = Check(file)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), handler(check))
    print(f"{check.data['match']}: 표본 {len(check.data['items'])}명 · 결과는 {file} 에 저장\n→ http://127.0.0.1:{a.port}/   (끝내려면 Ctrl+C)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
