"""Name the chains of a game: which player is each one? (docs/prelabel.md; the result is the long-ID ground truth)

    python -m service.label.names CHAINS.json LABEL_DIR [--port 8090]

CHAINS.json is research/prelabel/chains.py's output, LABEL_DIR holds the clip files it was made from. Opens a page
on 127.0.0.1 only: per chain a few pictures from both cameras and its path on the court; the person picks the
player, makes a new one, or says "not a player" / "two people in it". A player cannot be in two chains of one camera
at the same time, so those players are greyed out. Every choice is saved at once to CHAINS_names.json, keyed by
tracklet (<clip>/<camera>/<track>), so the names survive when the chains are made again. The pictures are cut from
the videos in FUTSAL_VIDEOS and kept in CHAINS_thumbs/ (they show people: not for the repository).
If CHAINS_suggest.json is there (research/inview/suggest.py: which tracklets the in-view linker takes for one
person), the page says which other chains look like the same person, goes through them one after another, and
gives them the name with one key. It is a suggestion from the looks: the person decides by the pictures.
"""
from __future__ import annotations

import argparse
import http.server
import json
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "prelabel"))
from build import CAMS, load  # noqa: E402

from service.label.frames import Videos, window  # noqa: E402

HERE = Path(__file__).resolve().parent
VIEWER = HERE.parent / "viewer"
SAMPLES, CROP_H = 6, 200


class Game:
    def __init__(self, chains_file: Path, labels: Path):
        self.file = chains_file
        self.names_file = chains_file.with_name(chains_file.stem + "_names.json")
        self.thumbs = chains_file.with_name(chains_file.stem + "_thumbs")
        self.thumbs.mkdir(exist_ok=True)
        raw = json.loads(chains_file.read_text())
        suggest = chains_file.with_name(chains_file.stem + "_suggest.json")
        self.suggest = json.loads(suggest.read_text())["tracklets"] if suggest.exists() else {}
        self.match = raw["match"]
        self.clips = {}
        for p in sorted(labels.glob(f"{self.match}_*-*.npz")):
            meta, cams = load(p)
            self.clips[meta["window"]] = (meta, cams)
        meta = next(iter(self.clips.values()))[0]
        self.videos = Videos(self.match, meta["videos"])
        self.court = meta.get("court", [40.0, 20.0])
        self.chains, self.shots = [], {}
        for ch in raw["chains"]:
            self.chains.append(self.describe(ch))

    def describe(self, ch: dict) -> dict:
        """What the page needs of a chain; the rows to cut pictures from go to self.shots."""
        spans, count, steps, pts = {c: [] for c in CAMS}, {c: 0 for c in CAMS}, set(), []
        rows = {c: [] for c in CAMS}
        for tr in ch["tracklets"]:
            d = self.clips[tr["clip"]][1][tr["camera"]]
            r = np.flatnonzero(d["track"] == tr["track"])
            t = d["t"][r]
            spans[tr["camera"]].append([round(float(t.min()), 1), round(float(t.max()), 1)])
            count[tr["camera"]] += len(r)
            steps |= set(np.round(t * 10).astype(int).tolist())
            ok = d["court"][r]
            pts.append(np.column_stack([t[ok], d["xy"][r[ok]]]))
            for i in r[(d["src"][r] == 0) & d["court"][r]]:
                rows[tr["camera"]].append((float(d["t"][i]), bool(d["vis"][i].min() == 1), tr["clip"], int(i)))
        pts = np.concatenate(pts) if pts else np.zeros((0, 3))
        path = []
        for s in np.unique(np.floor(pts[:, 0])):
            m = pts[np.floor(pts[:, 0]) == s]
            path.append([int(s), round(float(np.median(m[:, 1])), 2), round(float(np.median(m[:, 2])), 2)])
        n = {}
        flagged = any(t.get("flagged") for t in ch["tracklets"])
        want = SAMPLES * 2 if flagged else SAMPLES                     # a tracklet that may change person: more pictures
        for c in CAMS:
            cand = sorted(rows[c])
            clear = [x for x in cand if x[1]]
            cand = clear if len(clear) >= want else cand
            pick = [cand[i] for i in sorted(set(np.linspace(0, len(cand) - 1, min(want, len(cand))).round().astype(int).tolist()))] if cand else []
            self.shots[ch["id"], c] = pick
            n[c] = [round(x[0], 1) for x in pick]
        keys = [f"{t['clip']}/{t['camera']}/{t['track']}" for t in ch["tracklets"]]
        said = {self.suggest[k] for k in keys if k in self.suggest}      # the linker's person, if its tracklets agree
        return {"id": ch["id"], "t0": min(steps) / 10, "t1": max(steps) / 10, "seconds": len(steps) / 10, "boxes": count,
                "spans": spans, "shots": n, "path": path,
                "flagged": flagged, "suggest": said.pop() if len(said) == 1 else None,
                "tracklets": keys}

    def crop(self, chain: int, cam: str, i: int) -> bytes | None:
        shots = self.shots.get((chain, cam), [])
        if not 0 <= i < len(shots):
            return None
        t, _, clip, row = shots[i]
        f = self.thumbs / f"{clip}_{cam}_{row}.jpg"                  # by what it shows: chains get new numbers when made again
        if f.exists():
            return f.read_bytes()
        x1, y1, x2, y2 = self.clips[clip][1][cam]["box"][row].astype(float)
        img = self.videos.read(cam, t)
        if img is None:
            return None
        a, top, b, bot = window((x1, y1, x2, y2), img.shape, 1.1, (0.25, 0.15), 0.42)
        cut = img[top:bot, a:b].copy()
        s = CROP_H / max(cut.shape[0], 1)
        cut = cv2.resize(cut, (max(int(cut.shape[1] * s), 1), CROP_H), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        cv2.rectangle(cut, (int((x1 - a) * s), int((y1 - top) * s)), (int((x2 - a) * s), int((y2 - top) * s)), (0, 255, 255), 1)
        ok, jpg = cv2.imencode(".jpg", cut, [cv2.IMWRITE_JPEG_QUALITY, 85])
        f.write_bytes(jpg.tobytes())
        return jpg.tobytes()

    def warm(self):
        """Cut every picture ahead of the person, longest chains first."""
        for ch in self.chains:
            for c in CAMS:
                for i in range(len(ch["shots"][c])):
                    self.crop(ch["id"], c, i)

    def names(self) -> dict:
        if self.names_file.exists():
            return json.loads(self.names_file.read_text())
        return {"players": [], "tracklets": {}}

    def save(self, names: dict):
        assert set(names) == {"players", "tracklets"} and isinstance(names["players"], list) and isinstance(names["tracklets"], dict)
        tmp = self.names_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(names, ensure_ascii=False, indent=1))
        tmp.replace(self.names_file)


def handler(game: Game):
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
                return self.send((HERE / "names.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/court.js":
                return self.send((VIEWER / "court.js").read_bytes(), "text/javascript; charset=utf-8")
            if path == "/data":
                body = {"match": game.match, "court": game.court, "chains": game.chains, "names": game.names(),
                        "names_file": str(game.names_file)}
                return self.send(json.dumps(body, ensure_ascii=False).encode(), "application/json")
            part = path.strip("/").split("/")
            if len(part) == 4 and part[0] == "crop" and part[2] in CAMS:
                try:
                    jpg = game.crop(int(part[1]), part[2], int(part[3].removesuffix(".jpg")))
                except ValueError:
                    jpg = None
                if jpg:
                    return self.send(jpg, "image/jpeg")
            self.send(b"not found", "text/plain", 404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            if self.path != "/save" or not 0 < n < 5_000_000:
                return self.send(b"not found", "text/plain", 404)
            try:
                game.save(json.loads(self.rfile.read(n)))
            except (ValueError, AssertionError):
                return self.send(b"bad names", "text/plain", 400)
            self.send(b"{}", "application/json")

        def log_message(self, *args):
            pass
    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m service.label.names", description="묶음에 선수 이름 붙이기")
    ap.add_argument("chains", help="research/prelabel/chains.py 가 쓴 파일")
    ap.add_argument("labels", help="그 파일을 만든 클립 파일(.npz)이 있는 폴더")
    ap.add_argument("--port", type=int, default=8090)
    a = ap.parse_args(argv)
    game = Game(Path(a.chains).expanduser().resolve(), Path(a.labels).expanduser().resolve())
    threading.Thread(target=game.warm, daemon=True).start()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), handler(game))
    people = len({c["suggest"] for c in game.chains if c["suggest"] is not None})
    print(f"{game.match}: 묶음 {len(game.chains)}개" + (f" (연결기의 제안: {people}명)" if people else "")
          + f" · 이름은 {game.names_file} 에 저장\n→ http://127.0.0.1:{a.port}/   (끝내려면 Ctrl+C)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
