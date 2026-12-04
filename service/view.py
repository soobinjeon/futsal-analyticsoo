"""Open one analysis result in the 2D map viewer (service/viewer), wherever the result lives.

    python -m service.view <tracks.json or its run folder> [--port 8080]

Serves the viewer's files and the given tracks.json as /tracks.json on 127.0.0.1 only, and prints the URL.
"""
from __future__ import annotations

import argparse
import functools
import http.server
import os
from pathlib import Path

VIEWER = Path(__file__).resolve().parent / "viewer"


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, tracks: Path, **kwargs):
        self.tracks = tracks
        super().__init__(*args, directory=str(VIEWER), **kwargs)

    def translate_path(self, path):
        if path.split("?", 1)[0] == "/tracks.json":
            return str(self.tracks)
        return super().translate_path(path)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m service.view", description="결과 하나를 2D 지도 뷰어로 열기")
    ap.add_argument("tracks", help="tracks.json 또는 그 파일이 있는 결과 폴더")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args(argv)
    tracks = Path(a.tracks).expanduser().resolve()
    if tracks.is_dir():
        tracks = tracks / "tracks.json"
    if not tracks.is_file():
        ap.error(f"tracks.json 이 없습니다: {tracks}")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), functools.partial(Handler, tracks=tracks))
    print(f"{tracks}\n→ http://127.0.0.1:{a.port}/?src=/tracks.json   (끝내려면 Ctrl+C)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
