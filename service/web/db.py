"""The web service's state: SQLite in <root>/web.db (root defaults to FUTSAL_DATA/web; docs/service-spec.md 2.1).

    venues      a court: name, size, line shape; per camera place the calibration that new recordings start from
    recordings  one evening's two cameras; its venue, its use (normal / train / score), how it is run (auto / stop)
    videos      the files of a camera (several parts when the phone cut the recording); uploaded or linked
    games       stretches of a recording on cam1's clock (game / skip), confirmed and reviewed marks
    steps       the processing of a recording (game 0) or of one of its games: one row per stage, with status,
                progress, outputs, log file. The queue is the steps whose status is 'queued'.
    players     the team's list of people, kept across recordings
    people      a person tracked in a game (its number in the game's results) -> player, team, not a player
    edits       corrections to a game's results, kept apart from them (undone ones stay, marked)

The clock of a recording is cam1's (seconds of cam1's video); cam2's time = recording time - offset, offset from
the calibration folder's sync.json (offset_a_minus_b_s).
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS venues (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, length REAL NOT NULL, width REAL NOT NULL,
  lines TEXT NOT NULL DEFAULT 'standard', size_measured INTEGER NOT NULL DEFAULT 0, note TEXT, created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS venue_cameras (
  venue_id TEXT NOT NULL, camera INTEGER NOT NULL, calib_from TEXT, height REAL, note TEXT,
  PRIMARY KEY (venue_id, camera)
);
CREATE TABLE IF NOT EXISTS recordings (
  id TEXT PRIMARY KEY, title TEXT, date TEXT, venue_id TEXT, use TEXT NOT NULL DEFAULT 'normal',
  mode TEXT NOT NULL DEFAULT 'stop', calib_dir TEXT, offset_s REAL, created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS videos (
  recording_id TEXT NOT NULL, camera INTEGER NOT NULL, part INTEGER NOT NULL, path TEXT NOT NULL,
  source_name TEXT, bytes INTEGER NOT NULL DEFAULT 0, complete INTEGER NOT NULL DEFAULT 0, uploaded INTEGER NOT NULL,
  PRIMARY KEY (recording_id, camera, part)
);
CREATE TABLE IF NOT EXISTS games (
  recording_id TEXT NOT NULL, n INTEGER NOT NULL, name TEXT NOT NULL, kind TEXT NOT NULL DEFAULT 'game',
  start_s REAL NOT NULL, end_s REAL NOT NULL, source TEXT, confirmed INTEGER NOT NULL DEFAULT 0,
  reviewed INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (recording_id, n)
);
CREATE TABLE IF NOT EXISTS steps (
  recording_id TEXT NOT NULL, game INTEGER NOT NULL DEFAULT 0, stage TEXT NOT NULL, status TEXT NOT NULL,
  progress REAL, message TEXT, outputs TEXT, attempt INTEGER NOT NULL DEFAULT 0, queued REAL, started REAL,
  finished REAL, worker TEXT, error TEXT, force INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (recording_id, game, stage)
);
CREATE TABLE IF NOT EXISTS players (
  id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, note TEXT, created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS people (
  recording_id TEXT NOT NULL, game INTEGER NOT NULL, person INTEGER NOT NULL, player_id INTEGER, team TEXT,
  not_player INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (recording_id, game, person)
);
CREATE TABLE IF NOT EXISTS edits (
  id INTEGER PRIMARY KEY AUTOINCREMENT, recording_id TEXT NOT NULL, game INTEGER NOT NULL, kind TEXT NOT NULL,
  payload TEXT NOT NULL, author TEXT, created REAL NOT NULL, undone REAL
);
"""

def root_dir() -> Path:
    """The service's folder: FUTSAL_WEB, else FUTSAL_DATA/web."""
    from futsal import paths
    return Path(os.environ.get("FUTSAL_WEB") or (paths.data() / "web"))


ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")      # a folder name
USES = ("normal", "train", "score")
MODES = ("auto", "stop")
KINDS = ("game", "skip")
CAMERAS = (1, 2)
STATUSES = ("todo", "queued", "running", "done", "failed", "waiting", "stale", "skipped")


class DB:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "logs").mkdir(exist_ok=True)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(self.root / "web.db", check_same_thread=False, isolation_level=None, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    def q(self, sql: str, args=()) -> list[sqlite3.Row]:
        with self._lock:
            return self.db.execute(sql, args).fetchall()

    def one(self, sql: str, args=()) -> dict | None:
        r = self.q(sql, args)
        return dict(r[0]) if r else None

    def rec_dir(self, rid: str) -> Path:
        """Where the service keeps a recording's own files (viewing copies, stage outputs, game results)."""
        return self.root / "rec" / rid

    def log_path(self, rid: str, game: int, stage: str, attempt: int) -> Path:
        return self.root / "logs" / f"{rid}_{game}_{stage}_{attempt}.log"

    # ---- venues ----
    def venues(self) -> list[dict]:
        return [self.venue(r["id"]) for r in self.q("SELECT id FROM venues ORDER BY created")]

    def venue(self, vid: str) -> dict | None:
        v = self.one("SELECT * FROM venues WHERE id=?", (vid,))
        if v is None:
            return None
        v["cameras"] = {f"cam{r['camera']}": {k: r[k] for k in ("calib_from", "height", "note")}
                        for r in self.q("SELECT * FROM venue_cameras WHERE venue_id=? ORDER BY camera", (vid,))}
        v["recordings"] = [r["id"] for r in self.q("SELECT id FROM recordings WHERE venue_id=? ORDER BY date", (vid,))]
        v["size_measured"] = bool(v["size_measured"])
        return v

    def add_venue(self, vid: str, name: str, length: float, width: float, lines: str = "standard",
                  size_measured: bool = False, note: str | None = None) -> dict:
        self.q("INSERT INTO venues (id, name, length, width, lines, size_measured, note, created) VALUES (?,?,?,?,?,?,?,?)",
               (vid, name, length, width, lines, int(size_measured), note, time.time()))
        return self.venue(vid)

    def update_venue(self, vid: str, **kw) -> dict:
        for k, v in kw.items():
            if k in ("name", "length", "width", "lines", "note", "size_measured"):
                self.q(f"UPDATE venues SET {k}=? WHERE id=?", (int(v) if k == "size_measured" else v, vid))
        return self.venue(vid)

    def set_venue_camera(self, vid: str, cam: int, calib_from: str | None = None, height: float | None = None,
                         note: str | None = None) -> None:
        self.q("INSERT OR REPLACE INTO venue_cameras (venue_id, camera, calib_from, height, note) VALUES (?,?,?,?,?)",
               (vid, cam, calib_from, height, note))

    # ---- recordings ----
    def recordings(self) -> list[dict]:
        return [self.recording(r["id"]) for r in self.q("SELECT id FROM recordings ORDER BY date DESC, created DESC")]

    def recording(self, rid: str) -> dict | None:
        r = self.one("SELECT * FROM recordings WHERE id=?", (rid,))
        if r is None:
            return None
        r["videos"] = self.videos(rid)
        r["games"] = self.games(rid)
        return r

    def add_recording(self, rid: str, venue_id: str | None, date: str | None, title: str | None = None,
                      use: str = "normal", mode: str = "stop", calib_dir: str | None = None) -> dict:
        self.q("INSERT INTO recordings (id, title, date, venue_id, use, mode, calib_dir, created) VALUES (?,?,?,?,?,?,?,?)",
               (rid, title, date, venue_id, use, mode, calib_dir, time.time()))
        return self.recording(rid)

    def update_recording(self, rid: str, **kw) -> dict:
        for k, v in kw.items():
            if k in ("title", "date", "venue_id", "use", "mode", "calib_dir", "offset_s"):
                self.q(f"UPDATE recordings SET {k}=? WHERE id=?", (v, rid))
        return self.recording(rid)

    def delete_recording(self, rid: str) -> None:
        for t in ("videos", "games", "steps", "people", "edits"):
            self.q(f"DELETE FROM {t} WHERE recording_id=?", (rid,))
        self.q("DELETE FROM recordings WHERE id=?", (rid,))

    # ---- videos ----
    def videos(self, rid: str) -> dict:
        out = {}
        for v in self.q("SELECT * FROM videos WHERE recording_id=? ORDER BY camera, part", (rid,)):
            out.setdefault(f"cam{v['camera']}", []).append(
                {"part": v["part"], "file": v["path"], "name": v["source_name"] or Path(v["path"]).name, "bytes": v["bytes"],
                 "complete": bool(v["complete"]), "uploaded": bool(v["uploaded"])})
        return out

    def video_files(self, rid: str) -> dict[int, list[str]] | None:
        """{camera: [part files in order]} when every part of both cameras is complete, else None."""
        rows = self.q("SELECT * FROM videos WHERE recording_id=? ORDER BY camera, part", (rid,))
        out = {}
        for v in rows:
            if not v["complete"]:
                return None
            out.setdefault(v["camera"], []).append(v["path"])
        return out if all(c in out for c in CAMERAS) else None

    def video_row(self, rid: str, cam: int, part: int) -> dict | None:
        return self.one("SELECT * FROM videos WHERE recording_id=? AND camera=? AND part=?", (rid, cam, part))

    def append_video(self, rid: str, cam: int, part: int, folder: Path, name: str | None, offset: int, data: bytes) -> int:
        """Resumable upload of a part: bytes at `offset` (the first call names the file). Returns the bytes received.
        The file is kept as <folder>/<rid>_cam<cam>_<part><ext>: the calibration finds a video by its file name
        across recordings (futsal.calib.nearfar.find_video), so two phones' IMG_0001.MOV must not meet."""
        with self._lock:
            r = self.video_row(rid, cam, part)
            if r and not r["uploaded"]:
                raise ValueError("this part is a linked file")
            if r and r["complete"]:
                raise ValueError("upload already complete")
            if r is None:
                if not name:
                    raise ValueError("name the file on the first upload (?name=<file>.mp4)")
                path = folder / f"{rid}_cam{cam}_{part}{Path(name).suffix.lower()}"
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    raise ValueError(f"{path.name} already exists for this recording")
                self.q("INSERT INTO videos (recording_id, camera, part, path, source_name, uploaded) VALUES (?,?,?,?,?,1)",
                       (rid, cam, part, str(path), name))
                received = 0
            else:
                received, path = r["bytes"], Path(r["path"])
            if offset != received:
                raise ValueError(f"offset mismatch: server has {received} bytes")
            with open(path, "ab") as f:
                f.write(data)
            received += len(data)
            self.q("UPDATE videos SET bytes=? WHERE recording_id=? AND camera=? AND part=?", (received, rid, cam, part))
            return received

    def complete_video(self, rid: str, cam: int, part: int) -> None:
        self.q("UPDATE videos SET complete=1 WHERE recording_id=? AND camera=? AND part=?", (rid, cam, part))

    def link_video(self, rid: str, cam: int, part: int, path: Path) -> None:
        self.q("INSERT OR REPLACE INTO videos (recording_id, camera, part, path, bytes, complete, uploaded) "
               "VALUES (?,?,?,?,?,1,0)", (rid, cam, part, str(path), path.stat().st_size))

    def remove_video(self, rid: str, cam: int, part: int) -> dict | None:
        r = self.video_row(rid, cam, part)
        self.q("DELETE FROM videos WHERE recording_id=? AND camera=? AND part=?", (rid, cam, part))
        return r

    # ---- games ----
    def games(self, rid: str) -> list[dict]:
        out = []
        for g in self.q("SELECT * FROM games WHERE recording_id=? ORDER BY start_s", (rid,)):
            g = dict(g)
            g["confirmed"], g["reviewed"] = bool(g["confirmed"]), bool(g["reviewed"])
            out.append(g)
        return out

    def game(self, rid: str, n: int) -> dict | None:
        return next((g for g in self.games(rid) if g["n"] == n), None)

    def set_games(self, rid: str, games: list[dict], confirmed: bool, source: str) -> list[dict]:
        """Replace the recording's games. A game keeps its number when its stretch overlaps the old one's by half."""
        old = self.games(rid)
        used, rows = set(), []
        for g in sorted(games, key=lambda g: g["start_s"]):
            n = None
            for o in old:
                inter = min(o["end_s"], g["end_s"]) - max(o["start_s"], g["start_s"])
                if o["n"] not in used and inter > 0.5 * min(o["end_s"] - o["start_s"], g["end_s"] - g["start_s"]):
                    n = o["n"]
                    break
            rows.append([n, g])
            if n is not None:
                used.add(n)
        nxt = max([o["n"] for o in old] + [0]) + 1
        with self._lock:
            self.q("DELETE FROM games WHERE recording_id=?", (rid,))
            for row in rows:
                if row[0] is None:
                    row[0], nxt = nxt, nxt + 1
                n, g = row
                self.q("INSERT INTO games (recording_id, n, name, kind, start_s, end_s, source, confirmed, reviewed) "
                       "VALUES (?,?,?,?,?,?,?,?,?)",
                       (rid, n, g.get("name") or f"경기 {n}", g.get("kind", "game"), float(g["start_s"]), float(g["end_s"]),
                        g.get("source", source), int(confirmed), int(bool(g.get("reviewed")))))
        return self.games(rid)

    def mark_game(self, rid: str, n: int, **kw) -> None:
        for k, v in kw.items():
            if k in ("reviewed", "confirmed", "name", "kind"):
                self.q(f"UPDATE games SET {k}=? WHERE recording_id=? AND n=?", (int(v) if k in ("reviewed", "confirmed") else v, rid, n))

    # ---- steps ----
    def steps(self, rid: str, game: int | None = None) -> list[dict]:
        sql, args = "SELECT * FROM steps WHERE recording_id=?", [rid]
        if game is not None:
            sql, args = sql + " AND game=?", args + [game]
        return [self._step(r) for r in self.q(sql + " ORDER BY game, queued, stage", args)]

    def step(self, rid: str, game: int, stage: str) -> dict | None:
        r = self.q("SELECT * FROM steps WHERE recording_id=? AND game=? AND stage=?", (rid, game, stage))
        return self._step(r[0]) if r else None

    @staticmethod
    def _step(r) -> dict:
        s = dict(r)
        s["outputs"] = json.loads(s["outputs"]) if s["outputs"] else {}
        return s

    def set_step(self, rid: str, game: int, stage: str, **kw) -> dict:
        with self._lock:
            if self.step(rid, game, stage) is None:
                self.q("INSERT INTO steps (recording_id, game, stage, status) VALUES (?,?,?,?)", (rid, game, stage, "todo"))
            for k, v in kw.items():
                if k == "outputs":
                    v = json.dumps(v, ensure_ascii=False)
                self.q(f"UPDATE steps SET {k}=? WHERE recording_id=? AND game=? AND stage=?", (v, rid, game, stage))
            return self.step(rid, game, stage)

    def delete_steps(self, rid: str, game: int) -> None:
        self.q("DELETE FROM steps WHERE recording_id=? AND game=?", (rid, game))

    def queued(self) -> list[dict]:
        return [self._step(r) for r in self.q("SELECT * FROM steps WHERE status='queued' ORDER BY queued, recording_id, game")]

    def running(self) -> list[dict]:
        return [self._step(r) for r in self.q("SELECT * FROM steps WHERE status='running' ORDER BY started")]

    def requeue_running(self) -> None:
        """Steps a stopped server left running start again from the step (their stage's finished files stay)."""
        self.q("UPDATE steps SET status='queued', started=NULL, worker=NULL WHERE status='running'")

    # ---- players and people ----
    def players(self) -> list[dict]:
        out = []
        for p in self.q("SELECT * FROM players ORDER BY name"):
            p = dict(p)
            games = self.q("SELECT recording_id, game FROM people WHERE player_id=?", (p["id"],))
            p["games"] = len(games)
            p["recordings"] = len({g["recording_id"] for g in games})
            out.append(p)
        return out

    def add_player(self, name: str, note: str | None = None) -> dict:
        with self._lock:
            self.q("INSERT INTO players (name, note, created) VALUES (?,?,?)", (name, note, time.time()))
            return self.one("SELECT * FROM players WHERE id=last_insert_rowid()")

    def update_player(self, pid: int, name: str | None = None, note: str | None = None) -> dict | None:
        if name is not None:
            self.q("UPDATE players SET name=? WHERE id=?", (name, pid))
        if note is not None:
            self.q("UPDATE players SET note=? WHERE id=?", (note, pid))
        return self.one("SELECT * FROM players WHERE id=?", (pid,))

    def people(self, rid: str, game: int) -> dict[int, dict]:
        return {r["person"]: dict(r) for r in self.q("SELECT * FROM people WHERE recording_id=? AND game=?", (rid, game))}

    def set_person(self, rid: str, game: int, person: int, **kw) -> dict:
        with self._lock:
            if not self.q("SELECT 1 FROM people WHERE recording_id=? AND game=? AND person=?", (rid, game, person)):
                self.q("INSERT INTO people (recording_id, game, person) VALUES (?,?,?)", (rid, game, person))
            for k, v in kw.items():
                if k in ("player_id", "team", "not_player"):
                    self.q(f"UPDATE people SET {k}=? WHERE recording_id=? AND game=? AND person=?",
                           (int(v) if k == "not_player" else v, rid, game, person))
            return self.people(rid, game)[person]

    # ---- edits ----
    def edits(self, rid: str, game: int, with_undone: bool = False) -> list[dict]:
        sql = "SELECT * FROM edits WHERE recording_id=? AND game=?" + ("" if with_undone else " AND undone IS NULL")
        out = []
        for e in self.q(sql + " ORDER BY id", (rid, game)):
            e = dict(e)
            e["payload"] = json.loads(e["payload"])
            out.append(e)
        return out

    def add_edit(self, rid: str, game: int, kind: str, payload: dict, author: str | None) -> dict:
        with self._lock:
            self.q("INSERT INTO edits (recording_id, game, kind, payload, author, created) VALUES (?,?,?,?,?,?)",
                   (rid, game, kind, json.dumps(payload, ensure_ascii=False), author, time.time()))
            return self.edits(rid, game)[-1]

    def undo_edit(self, rid: str, game: int) -> dict | None:
        """The last edit not undone is marked undone (and returned)."""
        with self._lock:
            live = self.edits(rid, game)
            if not live:
                return None
            self.q("UPDATE edits SET undone=? WHERE id=?", (time.time(), live[-1]["id"]))
            return live[-1]
