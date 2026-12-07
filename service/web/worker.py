"""The worker: runs the queued steps of every recording, one step at a time on each lane (docs/service-spec.md 2.4:
one GPU stage at a time, CPU stages beside it).

    plan(rid)        start or continue a recording: each stage not done is queued in order; a stage whose results
                     are already there is marked done without running
    rerun(...)       run one stage again (its own files under the recording's folder are removed first); the
                     stages after it become 'stale' (their results stay usable), or are queued too with follow=True
    cancel(...)      stop a running step (its process group is killed) or take a queued one off the queue

A step runs when every stage it needs is done (or stale: its results are there). A gate (mapping_ok, games_ok)
passes by itself when its check says so ('auto' mode, or the thing is already settled), else it waits for a
person ('waiting') until the page approves it. Once games_ok is done, every game (kind 'game') gets its own steps.

The worker runs in the web server's process (threads); a server that stops puts its running steps back on the
queue, and they start again from the stage (a stage skips the outputs it already finished).
"""
from __future__ import annotations

import os
import socket
import threading
import time
import traceback
from pathlib import Path

from service.web import stages as S

DONE = ("done", "skipped", "stale")           # a need in one of these lets the step run (its results are there)


def job_id(s: dict) -> str:
    return f"{s['recording_id']}:{s['game']}:{s['stage']}"


def parse_job(job: str) -> tuple[str, int, str]:
    rid, game, stage = job.rsplit(":", 2)
    return rid, int(game), stage


class Worker:
    def __init__(self, db, stages: dict | None = None, gates: dict | None = None, lanes=("cpu", "gpu"), poll: float = 2.0):
        self.db = db
        self.stages = stages or S.STAGES
        self.gates = S.GATES if gates is None else gates
        self.order = list(self.stages)
        self.lanes = lanes
        self.poll = poll
        self.host = socket.gethostname()
        self._lock = threading.RLock()
        self._cancel: set = set()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._threads: list[threading.Thread] = []

    # ---- running ----
    def start(self) -> None:
        self.db.requeue_running()
        for lane in self.lanes:
            t = threading.Thread(target=self._loop, args=(lane,), name=f"worker-{lane}", daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self, wait: float = 15.0) -> None:
        self._stop.set()
        self._wake.set()
        for t in self._threads:
            t.join(wait)
        self._threads = []

    def _loop(self, lane: str) -> None:
        while not self._stop.is_set():
            try:
                s = self.take(lane)
            except Exception:  # noqa: BLE001 - a bad row must not stop the lane
                traceback.print_exc()
                s = None
            if s is None:
                self._wake.wait(self.poll)
                self._wake.clear()
                continue
            self.execute(s, lane)

    def ctx(self, rid: str, game: int, stage: str, log: Path | None = None) -> S.Ctx:
        rec = self.db.recording(rid) or {}
        return S.Ctx(self.db, rid, game, stage, log or self.db.log_path(rid, game, stage, 0), mode=rec.get("mode", "stop"))

    def need_step(self, rid: str, game: int, need: str) -> dict | None:
        return self.db.step(rid, 0 if self.stages[need].scope == "recording" else game, need)

    def ready(self, s: dict) -> tuple[bool, str | None]:
        """(True, None) when every need is done; else (False, what it waits for)."""
        for need in self.stages[s["stage"]].needs:
            n = self.need_step(s["recording_id"], s["game"], need)
            if n is None or n["status"] not in DONE:
                state = {"queued": "차례 기다림", "running": "도는 중", "waiting": "확인 기다림", "failed": "실패",
                         None: "시작 안 함"}.get(n and n["status"], "멈춤")
                return False, f"{self.stages[need].label}: {state}"
        return True, None

    def tick(self) -> None:
        """Gates: a queued gate whose needs are done passes by itself or waits for a person."""
        for s in self.db.q("SELECT * FROM steps WHERE status IN ('queued', 'waiting')"):
            s = dict(s)
            gate = self.gates.get(s["stage"])
            if s["stage"] not in self.stages or self.stages[s["stage"]].device != "gate":
                continue
            ok, _ = self.ready(s)
            if not ok:
                if s["status"] == "waiting":
                    self.db.set_step(s["recording_id"], s["game"], s["stage"], status="queued", message=None)
                continue
            if gate is not None and gate(self.ctx(s["recording_id"], s["game"], s["stage"])):
                self.pass_gate(s["recording_id"], s["game"], s["stage"], "자동 통과")
            elif s["status"] != "waiting":
                self.db.set_step(s["recording_id"], s["game"], s["stage"], status="waiting", message="확인을 기다림")

    def pass_gate(self, rid: str, game: int, stage: str, message: str, author: str | None = None) -> None:
        with self._lock:
            self.db.set_step(rid, game, stage, status="done", finished=time.time(), progress=1.0, force=0,
                             message=message + (f" ({author})" if author else ""))
            if stage == "games_ok":
                self.plan_games(rid)
        self._wake.set()

    def take(self, lane: str) -> dict | None:
        with self._lock:
            self.tick()
            rows = sorted(self.db.queued(), key=lambda s: (s["queued"] or 0, s["recording_id"], s["game"],
                                                          self.order.index(s["stage"]) if s["stage"] in self.order else 99))
            for s in rows:
                st = self.stages.get(s["stage"])
                if st is None or st.device != lane:
                    continue
                ok, why = self.ready(s)
                if not ok:
                    if s["message"] != why:
                        self.db.set_step(s["recording_id"], s["game"], s["stage"], message=why)
                    continue
                return self.db.set_step(s["recording_id"], s["game"], s["stage"], status="running", started=time.time(),
                                        finished=None, attempt=s["attempt"] + 1, worker=f"{self.host}:{lane}",
                                        progress=0.0, message=None, error=None)
        return None

    def execute(self, s: dict, lane: str) -> None:
        rid, game, key = s["recording_id"], s["game"], s["stage"]
        st = self.stages[key]
        log = self.db.log_path(rid, game, key, s["attempt"])
        ctx = self.ctx(rid, game, key, log)
        ctx.cancel = lambda: (rid, game, key) in self._cancel or self._stop.is_set()
        last = [0.0]

        def progress(p: float | None, m: str | None) -> None:
            t = time.time()
            if t - last[0] < 2.0:
                return
            last[0] = t
            kw = {}
            if p is not None:
                kw["progress"] = round(float(p), 4)
            if m:
                kw["message"] = m[:300]
            if kw:
                self.db.set_step(rid, game, key, **kw)

        ctx.progress = progress
        ctx.say(f"# {st.label} ({key}) {rid} game {game}, attempt {s['attempt']}, {s['worker']}, "
                f"{time.strftime('%Y-%m-%d %H:%M:%S')}")
        try:
            if s.get("force"):
                self.clear(ctx, s)
            out = st.run(ctx) or {}
            self.db.set_step(rid, game, key, status="done", outputs=out, progress=1.0, finished=time.time(), message=None,
                             force=0)
            ctx.say(f"# done in {time.time() - s['started']:.0f} s")
        except S.Cancelled:
            ctx.say("# stopped")
            self.db.set_step(rid, game, key, status="queued" if self._stop.is_set() else "todo", message="멈춤",
                             finished=time.time(), progress=None)
        except Exception as e:  # noqa: BLE001 - the step fails, the worker goes on
            ctx.say(traceback.format_exc())
            self.db.set_step(rid, game, key, status="failed", error=(str(e) or type(e).__name__)[:500],
                             finished=time.time())
        finally:
            self._cancel.discard((rid, game, key))
            self._wake.set()

    def clear(self, ctx: S.Ctx, s: dict) -> None:
        """Before a rerun: the files of the step's last outputs that lie in the recording's own folder (never the
        uploads, the originals or the calibration folder)."""
        own = self.db.rec_dir(ctx.rid).resolve()
        todo = list((s.get("outputs") or {}).values())
        while todo:
            v = todo.pop()
            if isinstance(v, (list, tuple)):
                todo.extend(v)
            elif isinstance(v, str):
                p = Path(v)
                where = Path(os.path.realpath(p.parent)) / p.name      # the entry itself, a link not followed
                if (p.is_file() or p.is_symlink()) and own in where.parents:
                    p.unlink()                                          # a link to imported results: the link only
                    ctx.say(f"# removed {p}")

    # ---- what the pages ask for ----
    def plan(self, rid: str, mode: str | None = None) -> None:
        """Start or continue a recording: every recording stage that is not done (or stale) is queued in order;
        one whose results are already there is marked done."""
        with self._lock:
            if mode is not None:
                self.db.update_recording(rid, mode=mode)
            for key in self.order:
                if self.stages[key].scope == "recording":
                    self._plan_step(rid, 0, key)
            self.plan_games(rid)
        self._wake.set()

    def _plan_step(self, rid: str, game: int, key: str) -> None:
        s = self.db.step(rid, game, key)
        if s is not None and s["status"] in ("done", "queued", "running", "waiting", "skipped", "stale"):
            return
        st = self.stages[key]
        if st.done is not None and not (s and s["force"]):
            try:
                out = st.done(self.ctx(rid, game, key))
            except Exception:  # noqa: BLE001 - a check that cannot tell means: run it
                out = None
            if out is not None:
                self.db.set_step(rid, game, key, status="done", outputs=out, progress=1.0, finished=time.time(),
                                 message="이미 있음", error=None)
                return
        self.db.set_step(rid, game, key, status="queued", queued=time.time(), error=None, message=None, progress=None)

    def plan_games(self, rid: str) -> None:
        """Per-game steps, once the games are settled (games_ok done); steps of games that are gone are removed."""
        with self._lock:
            games = [g for g in self.db.games(rid) if g["kind"] == "game"]
            have = {g["n"] for g in games}
            for g in {s["game"] for s in self.db.steps(rid)} - have - {0}:
                if not any(s["status"] == "running" for s in self.db.steps(rid, g)):
                    self.db.delete_steps(rid, g)
            ok = self.db.step(rid, 0, "games_ok")
            if ok is None or ok["status"] not in DONE:
                return
            for g in games:
                for key in self.order:
                    if self.stages[key].scope == "game":
                        self._plan_step(rid, g["n"], key)

    def rerun(self, rid: str, game: int, key: str, follow: bool = False) -> None:
        """Queue one stage again. The stages after it become 'stale', or are queued too (follow)."""
        with self._lock:
            s = self.db.step(rid, game, key)
            if s is not None and s["status"] == "running":
                raise ValueError("돌고 있는 단계입니다. 멈춘 뒤에 다시 돌리십시오")
            self.db.set_step(rid, game, key, status="queued", queued=time.time(), force=1, error=None, message=None,
                             progress=None)
            for dep in self._dependents(key):
                rows = [d for d in self.db.steps(rid) if d["stage"] == dep and
                        (self.stages[dep].scope == "recording" or self.stages[key].scope == "recording" or d["game"] == game)]
                for d in rows:
                    if follow and d["status"] != "running":
                        self.db.set_step(rid, d["game"], dep, status="queued", queued=time.time(), force=1, error=None,
                                         message=None, progress=None)
                    elif d["status"] == "done":
                        self.db.set_step(rid, d["game"], dep, status="stale", message="앞 단계가 바뀜")
        self._wake.set()

    def stale(self, rid: str, game: int, key: str, why: str) -> None:
        """A stage's inputs changed: it and the done stages after it are marked 'stale' (results kept)."""
        with self._lock:
            for k in [key] + self._dependents(key):
                for d in self.db.steps(rid):
                    same = self.stages[k].scope == "recording" or self.stages[key].scope == "recording" or d["game"] == game
                    if d["stage"] == k and same and d["status"] == "done":
                        self.db.set_step(rid, d["game"], k, status="stale", message=why)

    def _dependents(self, key: str) -> list[str]:
        out, todo = [], [key]
        while todo:
            k = todo.pop()
            for s in self.stages.values():
                if k in s.needs and s.key not in out:
                    out.append(s.key)
                    todo.append(s.key)
        return sorted(out, key=self.order.index)

    def cancel(self, rid: str, game: int, key: str) -> str:
        with self._lock:
            s = self.db.step(rid, game, key)
            if s is None:
                raise KeyError(key)
            if s["status"] == "running":
                self._cancel.add((rid, game, key))
                return "stopping"
            if s["status"] in ("queued", "waiting"):
                self.db.set_step(rid, game, key, status="todo", message="멈춤")
                return "stopped"
            return s["status"]

    def cancel_recording(self, rid: str) -> None:
        for s in self.db.steps(rid):
            if s["status"] in ("queued", "waiting", "running"):
                self.cancel(rid, s["game"], s["stage"])


def recording_state(db, rid: str, stages: dict | None = None) -> dict:
    """What the list and the recording page show: one state word, its label, what needs a person, and each
    group's state (docs/service-spec.md 2.3)."""
    stages = stages or S.STAGES
    rec = db.recording(rid)
    steps = db.steps(rid)
    by = {(s["game"], s["stage"]): s for s in steps}
    groups = []
    for g in S.GROUPS:
        mine = [s for s in steps if s["stage"] in stages and stages[s["stage"]].group == g]
        st = "todo"
        for word in ("failed", "running", "waiting", "queued", "stale"):
            if any(s["status"] == word for s in mine):
                st = word
                break
        else:
            if mine and all(s["status"] in ("done", "skipped") for s in mine):
                st = "done"
        prog = [s["progress"] or 0.0 for s in mine if s["status"] == "running"]
        groups.append({"group": g, "status": st, "progress": prog[0] if prog else None,
                       "done": sum(s["status"] in ("done", "skipped") for s in mine), "all": len(mine)})
    videos = rec["videos"] if rec else {}
    complete = db.video_files(rid) is not None
    todo = None
    if not complete:
        state, label = "upload", "영상 올리는 중" if videos else "영상 없음"
    elif not steps:
        state, label = "new", "시작 전"
    elif any(s["status"] == "failed" for s in steps):
        s = next(s for s in steps if s["status"] == "failed")
        state, label = "failed", f"실패: {stages[s['stage']].label if s['stage'] in stages else s['stage']}"
        todo = "기록을 보고 다시 돌리기"
    elif (by.get((0, "mapping_ok")) or {}).get("status") == "waiting":
        state, label, todo = "mapping_wait", "매핑 확인 대기", "매핑 확인"
    elif (by.get((0, "games_ok")) or {}).get("status") == "waiting":
        state, label, todo = "games_wait", "경기 구간 확인 대기", "경기 구간 확인"
    elif any(s["status"] in ("running", "queued") for s in steps):
        s = next((s for s in steps if s["status"] == "running"), None)
        word = "처리 중" if s else "차례 기다림"
        s = s or next(s for s in steps if s["status"] == "queued")
        state, label = "running", f"{stages[s['stage']].group if s['stage'] in stages else ''} {word}".strip()
    else:
        games = [g for g in rec["games"] if g["kind"] == "game"]
        bundled = [g for g in games if (by.get((g["n"], "bundle")) or {}).get("status") in ("done", "stale")]
        if games and len(bundled) == len(games):
            if all(g["reviewed"] for g in games):
                state, label = "reviewed", "확인 끝"
            else:
                state, label, todo = "results", "결과 있음", "경기 확인"
        else:
            state, label = "stopped", "멈춤"
            todo = "처리 계속"
    return {"state": state, "label": label, "todo": todo, "groups": groups}
