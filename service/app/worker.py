"""Background jobs, one at a time (they share one GPU). Each writes its log to <store>/logs/<job>.log.

  calibrate  {approve, force, offset}   futsal.calib.auto_match.run: two-camera clock offset (sync.json) and the court
                                        calibration. approve=false only proposes (overlay pictures to check), true
                                        tracks the court over the whole match (CPU, about 7-12 min per camera)
  analyze    {start, duration, ...}     futsal.pipeline.analyze.analyze: one window -> tracks.json, summary.json, ...

The command-line tools do the same things (python -m futsal.calib.auto_match, python -m futsal.pipeline.analyze).
"""
from __future__ import annotations

import logging
import threading
import traceback

from service.app.store import Store

log = logging.getLogger("futsal.worker")


def calibrate(store: Store, mid: str, p: dict, say) -> dict:
    from futsal.calib import auto_match
    videos = store.video_files(mid)
    if videos is None:
        raise RuntimeError("두 카메라 영상이 다 올라오지 않았습니다")
    m = store.match(mid)
    approve = None if p.get("approve") else (lambda n, overlay: False)
    code = auto_match.run(videos, mid, approve=approve, force=bool(p.get("force")), court=m["court"],
                          offset=p.get("offset"), log=say)
    state = store.calibration_state(mid)
    if p.get("approve") and not state["ready"]:
        raise RuntimeError("보정을 끝내지 못했습니다 (로그 참고). 자동 인식이 안 되는 카메라는 클릭 보정"
                           "(python -m futsal.calib.calibrate)으로 data/matches/<경기>/ 에 만듭니다")
    return {"code": code, "calibration": state}


def analyze(store: Store, mid: str, p: dict, say) -> dict:
    from futsal.pipeline import analyze as pipeline
    videos = store.video_files(mid)
    if videos is None:
        raise RuntimeError("두 카메라 영상이 다 올라오지 않았습니다")
    opts = pipeline.Options(ids=p.get("ids", "v2"), ball_model="ball" if p.get("ball") else None,
                            video=bool(p.get("video", True)), court=store.match(mid)["court"])
    res = pipeline.analyze(videos, float(p["start"]), float(p["duration"]), opts=opts, log=say)
    return {k: res[k] for k in ("out", "files", "tracker", "ids", "ids_over_half", "events")}


JOBS = {"calibrate": calibrate, "analyze": analyze}


def run_job(store: Store, job: dict) -> dict:
    with open(store.log_path(job["id"]), "a", encoding="utf-8") as f:
        def say(msg: str) -> None:
            print(msg, file=f, flush=True)
        say(f"== {job['kind']} {job['payload']}")
        return JOBS[job["kind"]](store, job["match_id"], job["payload"], say)


def execute(store: Store, job: dict) -> None:
    try:
        store.finish_job(job["id"], run_job(store, job))
    except Exception as e:  # keep the worker alive; the error shows on the job and the match
        log.error("job %s failed: %s", job["id"], traceback.format_exc())
        with open(store.log_path(job["id"]), "a", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        store.finish_job(job["id"], error=f"{type(e).__name__}: {e}")


def drain(store: Store) -> int:
    """Run queued jobs until none are left (tests, single-threaded use)."""
    n = 0
    while (job := store.next_job()) is not None:
        execute(store, job)
        n += 1
    return n


class Worker(threading.Thread):
    def __init__(self, store: Store, poll_s: float = 1.0):
        super().__init__(daemon=True, name="futsal-worker")
        self.store, self.poll_s = store, poll_s
        self.wake = threading.Event()
        self.stopping = False

    def run(self) -> None:
        self.store.requeue_running()
        while not self.stopping:
            job = self.store.next_job()
            if job is None:
                self.wake.wait(self.poll_s)
                self.wake.clear()
                continue
            execute(self.store, job)
