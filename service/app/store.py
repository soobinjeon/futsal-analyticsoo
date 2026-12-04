"""Service state. SQLite (matches, videos, jobs) in <root>/futsal.db, job logs in <root>/logs/<job>.log; root defaults
to FUTSAL_DATA/service. The bytes live in the same folders as the command-line flow (futsal.paths), so a match the
service analysed and one done by hand look the same:

  FUTSAL_VIDEOS/<match>/<file>                uploaded videos (or a file already on this PC, linked, not copied)
  data/matches/<match>/                       calibration and sync.json (futsal.calib.auto_match; FUTSAL_MATCHES)
  FUTSAL_RUNS/<match>/<start>-<duration>/     analysis runs (futsal.pipeline.analyze)
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path

from futsal import paths

SCHEMA = """
CREATE TABLE IF NOT EXISTS matches (
  id TEXT PRIMARY KEY, title TEXT, court TEXT NOT NULL, created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS videos (
  match_id TEXT NOT NULL, camera INTEGER NOT NULL, path TEXT NOT NULL,
  received INTEGER NOT NULL DEFAULT 0, complete INTEGER NOT NULL DEFAULT 0, uploaded INTEGER NOT NULL,
  PRIMARY KEY (match_id, camera)
);
CREATE TABLE IF NOT EXISTS jobs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, match_id TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL,
  status TEXT NOT NULL, result TEXT, error TEXT, created REAL NOT NULL, started REAL, finished REAL
);
"""

MATCH_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")     # a folder name under videos/, matches/, runs/
CAMERAS = (1, 2)


class Store:
    def __init__(self, root: str | os.PathLike | None = None):
        self.root = Path(root) if root else paths.data() / "service"
        (self.root / "logs").mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(self.root / "futsal.db", check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def q(self, sql: str, args=()) -> list[sqlite3.Row]:
        with self._lock:
            return self.db.execute(sql, args).fetchall()

    # ---- folders (futsal.paths, read at call time so tests can point them elsewhere) ----
    @staticmethod
    def video_dir(mid: str) -> Path:
        return paths.videos() / mid

    @staticmethod
    def calib_dir(mid: str) -> Path:
        return paths.matches() / mid

    @staticmethod
    def runs_dir(mid: str) -> Path:
        return paths.runs() / mid

    def log_path(self, job_id: int) -> Path:
        return self.root / "logs" / f"{job_id}.log"

    # ---- matches ----
    def create_match(self, mid: str, court: str, title: str | None) -> dict:
        self.q("INSERT INTO matches (id, title, court, created) VALUES (?,?,?,?)", (mid, title, court, time.time()))
        return self.match(mid)

    def match(self, mid: str) -> dict | None:
        r = self.q("SELECT * FROM matches WHERE id=?", (mid,))
        if not r:
            return None
        m = dict(r[0])
        m["videos"] = {f"cam{v['camera']}": {"file": v["path"], "bytes": v["received"], "complete": bool(v["complete"]),
                                             "uploaded": bool(v["uploaded"])}
                       for v in self.q("SELECT * FROM videos WHERE match_id=? ORDER BY camera", (mid,))}
        m["calibration"] = self.calibration_state(mid)
        m["runs"] = self.runs(mid)
        m["status"] = self.status(m)
        return m

    def matches(self) -> list[dict]:
        return [self.match(r["id"]) for r in self.q("SELECT id FROM matches ORDER BY created DESC")]

    # ---- videos ----
    def video_path(self, mid: str, cam: int) -> Path | None:
        r = self.q("SELECT path FROM videos WHERE match_id=? AND camera=?", (mid, cam))
        return Path(r[0]["path"]) if r else None

    def video_files(self, mid: str) -> list[str] | None:
        """[cam1, cam2] files when both are complete, else None."""
        rows = {r["camera"]: r for r in self.q("SELECT * FROM videos WHERE match_id=? AND complete=1", (mid,))}
        return [rows[c]["path"] for c in CAMERAS] if all(c in rows for c in CAMERAS) else None

    def append(self, mid: str, cam: int, name: str | None, offset: int, data: bytes) -> int:
        """Resumable upload: bytes at `offset` of camera `cam`'s file (the first call names it). Returns bytes received."""
        with self._lock:
            r = self.q("SELECT * FROM videos WHERE match_id=? AND camera=?", (mid, cam))
            if r and not r[0]["uploaded"]:
                raise ValueError("this camera uses a linked file")
            if r and r[0]["complete"]:
                raise ValueError("upload already complete")
            if not r:
                if not name:
                    raise ValueError("name the file on the first upload (?name=<file>.mp4)")
                path = self.video_dir(mid) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    raise ValueError(f"{path.name} already exists for this match")
                self.q("INSERT INTO videos (match_id, camera, path, uploaded) VALUES (?,?,?,1)", (mid, cam, str(path)))
                received, path = 0, path
            else:
                received, path = r[0]["received"], Path(r[0]["path"])
            if offset != received:
                raise ValueError(f"offset mismatch: server has {received} bytes")
            with open(path, "ab") as f:
                f.write(data)
            received += len(data)
            self.q("UPDATE videos SET received=? WHERE match_id=? AND camera=?", (received, mid, cam))
            return received

    def complete_video(self, mid: str, cam: int) -> None:
        self.q("UPDATE videos SET complete=1 WHERE match_id=? AND camera=?", (mid, cam))

    def link_video(self, mid: str, cam: int, path: Path) -> None:
        """A video already on this PC: used where it is."""
        self.q("INSERT OR REPLACE INTO videos (match_id, camera, path, received, complete, uploaded) VALUES (?,?,?,?,1,0)",
               (mid, cam, str(path), path.stat().st_size))

    # ---- calibration and runs (read from the folders) ----
    def calibration_state(self, mid: str) -> dict:
        d = self.calib_dir(mid)
        cams = {}
        for c in CAMERAS:
            if (d / f"calib_cam{c}.json").exists():
                cams[f"cam{c}"] = "tracked"               # whole-match timeline: ready for analysis
            elif (d / f"H_cam{c}.json").exists():
                cams[f"cam{c}"] = "anchor"                # a single-frame calibration only
            elif (d / f"auto_overlay_cam{c}.jpg").exists():
                cams[f"cam{c}"] = "proposed"              # waiting for approval
            else:
                cams[f"cam{c}"] = None
        sync = None
        if (d / "sync.json").exists():
            with open(d / "sync.json", encoding="utf-8") as f:
                s = json.load(f)
            sync = {"offset_s": s.get("offset_a_minus_b_s"), "warning": s.get("warning")}
        return {"cameras": cams, "sync": sync, "ready": all(cams[f"cam{c}"] in ("tracked", "anchor") for c in CAMERAS)}

    def runs(self, mid: str) -> list[dict]:
        out = []
        root = self.runs_dir(mid)
        for d in sorted(root.iterdir() if root.is_dir() else [], key=lambda p: p.stat().st_mtime, reverse=True):
            if not (d / "tracks.json").exists():
                continue
            run = {"id": d.name, "files": sorted(p.name for p in d.iterdir() if p.suffix in (".json", ".csv", ".mp4")
                                                 and not p.name.startswith("det_"))}
            if (d / "summary.json").exists():
                with open(d / "summary.json", encoding="utf-8") as f:
                    s = json.load(f)
                run["summary"] = {k: s.get(k) for k in ("window_cam1_s", "tracker", "ids", "ids_over_half", "events")}
            out.append(run)
        return out

    def status(self, m: dict) -> str:
        job = self.q("SELECT kind, status FROM jobs WHERE match_id=? ORDER BY id DESC LIMIT 1", (m["id"],))
        if job and job[0]["status"] in ("queued", "running"):
            return {"calibrate": "calibrating", "analyze": "analyzing"}.get(job[0]["kind"], "processing")
        if job and job[0]["status"] == "failed":
            return "failed"
        if m["runs"]:
            return "done"
        cal = m["calibration"]
        if cal["ready"]:
            return "calibrated"
        if any(v == "proposed" for v in cal["cameras"].values()):
            return "needs_review"
        if len(m["videos"]) == len(CAMERAS) and all(v["complete"] for v in m["videos"].values()):
            return "ready"
        return "uploading" if m["videos"] else "created"

    # ---- jobs ----
    def enqueue(self, mid: str, kind: str, payload: dict) -> dict:
        with self._lock:
            self.q("INSERT INTO jobs (match_id, kind, payload, status, created) VALUES (?,?,?,?,?)",
                   (mid, kind, json.dumps(payload), "queued", time.time()))
            return self.job(self.q("SELECT last_insert_rowid() AS id")[0]["id"])

    def job(self, job_id: int) -> dict | None:
        r = self.q("SELECT * FROM jobs WHERE id=?", (job_id,))
        if not r:
            return None
        j = dict(r[0])
        j["payload"] = json.loads(j["payload"])
        j["result"] = json.loads(j["result"]) if j["result"] else None
        return j

    def jobs(self, mid: str) -> list[dict]:
        return [self.job(r["id"]) for r in self.q("SELECT id FROM jobs WHERE match_id=? ORDER BY id DESC", (mid,))]

    def active_job(self, mid: str) -> dict | None:
        r = self.q("SELECT id FROM jobs WHERE match_id=? AND status IN ('queued','running') ORDER BY id LIMIT 1", (mid,))
        return self.job(r[0]["id"]) if r else None

    def next_job(self) -> dict | None:
        with self._lock:
            r = self.q("SELECT id FROM jobs WHERE status='queued' ORDER BY id LIMIT 1")
            if not r:
                return None
            self.q("UPDATE jobs SET status='running', started=? WHERE id=?", (time.time(), r[0]["id"]))
            return self.job(r[0]["id"])

    def finish_job(self, job_id: int, result: dict | None = None, error: str | None = None) -> None:
        self.q("UPDATE jobs SET status=?, result=?, error=?, finished=? WHERE id=?",
               ("failed" if error else "done", json.dumps(result, default=str) if result is not None else None, error,
                time.time(), job_id))

    def requeue_running(self) -> None:
        """Jobs a stopped server left running start again."""
        self.q("UPDATE jobs SET status='queued', started=NULL WHERE status='running'")
