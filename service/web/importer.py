"""Register the recordings made before the web service (10/8, 11/3, 12/1, 12/3) with what was already computed for
them, so the service shows them and goes on from there.

    python -m service.web.importer [--only 1203] [--dry-run]

Per recording: its venue; both cameras' videos linked where they are (the start-aligned *_sync.mp4 copies where the
ball results were made from them, else the originals); the calibration folder FUTSAL_MATCHES/<recording>; and,
linked into the service's folder from FUTSAL_DATA, the frame-time tables, the ball candidates of the model they were
scored with and its chain, labels and 3D path; 12/3's three games (docs/ball-3d.md section 16) and their people
results (FUTSAL_DATA/prelabel/game_1203_g<n>, docs/inview-linker.md). Nothing is run: on the recording's page
"처리 계속" marks what is there done and queues the rest. Run again, it adds what is missing and keeps the rest.

Court sizes as docs/data.md has them: 12/1's 35 x 17.5 m is an estimate from the picture, the others 40 x 20 m
(12/3 by the user's word "roughly like the first court"); none was measured.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from futsal import paths
from service.web import stages as S
from service.web.db import DB, root_dir

KNOWN = [
    dict(id="1008", date="2026-10-08", use="train", copies=True, ball=("v9c", "v9c_0.3"),
         venue=("v1008", "10/8 구장", 40.0, 20.0)),
    dict(id="1103", date="2026-11-03", use="score", copies=True, ball=("v10", "v10_0.3"),
         venue=("v1103", "11/3 구장", 40.0, 20.0)),
    dict(id="1201", date="2026-12-01", use="train", copies=False, ball=("v10", "v10_0.3_game"),
         venue=("v1201", "12/1 구장", 35.0, 17.5)),
    dict(id="1203", date="2026-12-03", use="train", copies=False, ball=("v10", "v10_0.3"),
         venue=("v1203", "12/3 구장", 40.0, 20.0),
         games_cam2=[(0, 1053), (1233, 3060), (3300, 3940)], people={1: "game_1203_g1", 2: "game_1203_g2", 3: "game_1203_g3"}),
]


def link(src: Path, dst: Path, say, dry: bool) -> bool:
    """A symbolic link dst -> src when src is there and dst is not."""
    if not src.exists():
        say(f"  없음: {src}")
        return False
    if dst.exists() or dst.is_symlink():
        return True
    say(f"  {dst.name} -> {src}")
    if not dry:
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(src, dst)
    return True


def camera_files(rid: str, copies: bool) -> dict[int, Path]:
    sync = json.loads((paths.matches() / rid / "sync.json").read_text(encoding="utf-8"))
    out = {}
    for n, name in sync["cameras"].items():
        base = re.search(r"\d{8}_\d{6}", name).group(0)
        out[int(n)] = paths.videos() / rid / (f"{base}_sync.mp4" if copies else f"{base}.mp4")
    return out


def import_one(db: DB, k: dict, say=print, dry: bool = False) -> None:
    rid = k["id"]
    say(f"{rid}:")
    vid, vname, length, width = k["venue"]
    if db.venue(vid) is None and not dry:
        db.add_venue(vid, vname, length, width, note="웹 서비스 전의 촬영에서 가져옴")
    if db.recording(rid) is None and not dry:
        db.add_recording(rid, vid, k["date"], use=k["use"], mode="stop")
    files = camera_files(rid, k["copies"])
    for cam, f in files.items():
        if not f.exists():
            say(f"  영상 없음: {f}")
            continue
        if not dry and db.video_row(rid, cam, 1) is None:
            db.link_video(rid, cam, 1, f)
            say(f"  카메라 {cam}: {f}")
        calib = paths.matches() / rid / f"calib_cam{cam}.json"
        if calib.exists() and not dry:
            db.set_venue_camera(vid, cam, calib_from=str(calib))
    own = db.rec_dir(rid)
    data = paths.data() / "ball3d"
    for cam, f in files.items():
        link(data / f"{rid}_{f.stem}_pts.npy", own / "view" / f"cam{cam}_pts.npy", say, dry)
    tag, run = k["ball"]
    for cam in (1, 2):
        link(data / f"{rid}_seq_{tag}_c{cam}.csv", own / "ball" / f"cand_cam{cam}.csv", say, dry)
    for name, src in (("chain", "chain"), ("labels", "labels"), ("path", "path3")):
        link(data / f"{rid}_{src}_{run}.npz", own / "ball" / f"{name}.npz", say, dry)
    if k.get("games_cam2") and not dry and not db.games(rid):
        shift = S.offset(db, rid)
        db.set_games(rid, [{"start_s": round(a + shift, 2), "end_s": round(b + shift, 2), "source": "공 경로 (가져옴)"}
                           for a, b in k["games_cam2"]], confirmed=True, source="ball")
        say(f"  경기 {len(k['games_cam2'])}개 (카메라 1 시각, 시간 차 {shift:.3f} s)")
    for n, folder in (k.get("people") or {}).items():
        src = paths.data() / "prelabel" / folder
        for name in ("tracks.json", "joints.npz"):
            link(src / name, own / "games" / str(n) / "people" / name, say, dry)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", help="the service's folder (default FUTSAL_WEB, else FUTSAL_DATA/web)")
    ap.add_argument("--only", nargs="*", help="these recordings only")
    ap.add_argument("--dry-run", action="store_true", help="say what would be done")
    a = ap.parse_args(argv)
    db = DB(Path(a.root) if a.root else root_dir())
    for k in KNOWN:
        if a.only and k["id"] not in a.only:
            continue
        if not (paths.matches() / k["id"] / "sync.json").exists():
            print(f"{k['id']}: {paths.matches() / k['id']}/sync.json 이 없어 건너뜀")
            continue
        import_one(db, k, dry=a.dry_run)


if __name__ == "__main__":
    main()
