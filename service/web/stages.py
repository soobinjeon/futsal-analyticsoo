"""The stages a recording goes through (docs/service-spec.md 2.4), and how each is run.

A stage belongs to the recording (game 0) or to one of its games; it runs on the CPU lane, the GPU lane, or waits
for a person (a gate). Most stages run the repository's own tools as programs (the same commands as by hand), so
a stage's log is the tool's own output:

  join        the camera's parts as one file (stream copy) and the frame-time table of each camera  (cpu)
  view        a copy for the browser: H.264, 720p, HDR tone-mapped, the same timestamps                (cpu)
  calib       clock offset by sound and the automatic court candidate (futsal.calib.auto_match)      (cpu)
  mapping_ok  a person approves the court candidates (passes by itself in 'auto' mode)              (gate)
  track       the court over the whole recording (auto_match, approved)                             (cpu)
  ball_detect the multi-frame ball model on every frame of both cameras (training.ball.seq.detect)  (gpu)
  ball_path   two-camera chain, labels, the 3D path (research/ball3d game.py, labels.py, path.py)  (cpu)
  games       games and breaks from the path (research/ball3d/games.py)                             (cpu)
  games_ok    a person confirms the games (passes by itself in 'auto' mode)                          (gate)
  people      per game: boxes, ReID, SAM 3 tracklets, joints (research/prelabel/clips.py)            (gpu)
  link        per game: the in-view linker and court places (research/inview look.py, game.py)      (cpu)
  bundle      per game: the result bundle, metrics and the places to look at (service/web/bundle.py)  (cpu)

The people stage still runs the pre-labelling teachers (SAM 3, RTMW-x): the path without them is not measured
yet (docs/service-plan.md, step 2). A stage whose outputs are all there when it is reached is marked done
without running (an imported recording, a stage someone ran by hand).
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from futsal import paths

REPO = paths.repo()
PY = sys.executable
FFMPEG_ENV = "FUTSAL_FFMPEG"


@dataclass
class Stage:
    key: str
    label: str
    scope: str                    # 'recording' | 'game'
    device: str                   # 'cpu' | 'gpu' | 'gate'
    needs: list
    group: str                    # the box of the recording page it is shown in
    run: Callable | None = None   # run(ctx) -> outputs dict
    done: Callable | None = None  # done(ctx) -> outputs dict when the stage's results are already there, else None


class Cancelled(RuntimeError):
    pass


@dataclass
class Ctx:
    db: object
    rid: str
    game: int
    stage: str
    log: Path
    mode: str = "stop"
    cancel: Callable[[], bool] = lambda: False
    progress: Callable[[float | None, str | None], None] = lambda p, m: None
    procs: list = field(default_factory=list)

    def say(self, msg: str) -> None:
        with open(self.log, "a", encoding="utf-8") as f:
            print(msg, file=f, flush=True)

    # ---- the recording's facts ----
    @property
    def rec(self) -> dict:
        return self.db.recording(self.rid)

    @property
    def folder(self) -> Path:
        d = self.db.rec_dir(self.rid)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def calib_dir(self) -> Path:
        return Path(self.rec.get("calib_dir") or (paths.matches() / self.rid))

    def video(self, cam: int) -> str:
        """The camera's one file: the joined copy when the camera has several parts."""
        parts = self.db.video_files(self.rid)
        if parts is None:
            raise RuntimeError("두 카메라의 영상이 다 올라오지 않았습니다")
        if len(parts[cam]) == 1:
            return parts[cam][0]
        return str(self.folder / "video" / f"{self.rid}_cam{cam}.mp4")   # a name no other recording has

    def pts(self, cam: int) -> Path:
        return self.folder / "view" / f"cam{cam}_pts.npy"

    def offset(self) -> float:
        return offset(self.db, self.rid)

    def court(self) -> str:
        v = self.db.venue(self.rec["venue_id"]) if self.rec.get("venue_id") else None
        return f"{v['length']:g}x{v['width']:g}" if v else "40x20"

    def game_row(self) -> dict:
        g = self.db.game(self.rid, self.game)
        if g is None:
            raise RuntimeError(f"경기 {self.game}이 없습니다")
        return g

    def game_dir(self) -> Path:
        d = self.folder / "games" / str(self.game)
        d.mkdir(parents=True, exist_ok=True)
        return d


def offset(db, rid: str) -> float:
    """cam1's clock less cam2's for the recording's own files: the recording's offset_s if set, else from sync.json
    (start-aligned copies *_sync.mp4: what is left after the cut; the original files: the whole difference)."""
    rec = db.recording(rid)
    if rec.get("offset_s") is not None:
        return float(rec["offset_s"])
    p = Path(rec.get("calib_dir") or (paths.matches() / rid)) / "sync.json"
    if not p.exists():
        return 0.0
    s = json.loads(p.read_text(encoding="utf-8"))
    names = [Path(f["file"]).name for parts in rec["videos"].values() for f in parts]
    if names and all(n.endswith("_sync.mp4") for n in names) and "output_a_minus_b_s" in s:
        return float(s["output_a_minus_b_s"])
    return float(s.get("offset_a_minus_b_s") or 0.0)


# ---- running programs ----
PROGRESS = (re.compile(r"(\d+)\s*(?:/|of)\s*(\d+)"),)


def run(ctx: Ctx, argv: list, cwd: Path = REPO, env: dict | None = None, share: tuple = (0.0, 1.0),
        parse: Callable[[str], float | None] | None = None, ok: tuple = (0,)) -> int:
    """Run a program (its own process group, no input), its output into the stage's log; progress from 'N of M' /
    'N/M' in its lines, scaled into `share` of the stage. `parse(line)` may read lines first: a number in [0, 1] is
    progress, a negative number drops the line, None logs it as usual. A watcher kills the program within a second
    of the stage being cancelled (Cancelled), output or not. Raises on an exit code not in `ok`; returns the code."""
    e = dict(os.environ)
    e.pop("PYTHONPATH", None)
    e.update(env or {})
    ctx.say("$ " + " ".join(str(a) for a in argv))
    p = subprocess.Popen([str(a) for a in argv], cwd=str(cwd), env=e, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
    ctx.procs.append(p)
    stopped = threading.Event()

    def watch():
        while p.poll() is None:
            if ctx.cancel():
                stopped.set()
                kill(p)
                return
            time.sleep(0.5)

    threading.Thread(target=watch, daemon=True).start()
    try:
        for line in p.stdout:
            for part in line.rstrip().split("\r"):
                if not part.strip():
                    continue
                if parse is not None:
                    v = parse(part)
                    if v is not None:
                        if v >= 0:
                            ctx.progress(share[0] + (share[1] - share[0]) * min(v, 1.0), None)
                        continue
                ctx.say(part)
                for rx in PROGRESS:
                    m = rx.search(part)
                    if m and int(m.group(2)) > 0:
                        ctx.progress(share[0] + (share[1] - share[0]) * min(int(m.group(1)) / int(m.group(2)), 1.0), part[:200])
        p.wait()
    finally:
        ctx.procs.remove(p)
    if stopped.is_set() or ctx.cancel():
        raise Cancelled("멈춤")
    if p.returncode not in ok:
        raise RuntimeError(f"{Path(str(argv[1] if len(argv) > 1 else argv[0])).name} 종료 코드 {p.returncode} (기록 참고)")
    return p.returncode


def kill(p: subprocess.Popen) -> None:
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(10)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def ffmpeg() -> str:
    if os.environ.get(FFMPEG_ENV):
        return os.environ[FFMPEG_ENV]
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


# ---- the stages ----
def run_join(ctx: Ctx) -> dict:
    out = {}
    parts = ctx.db.video_files(ctx.rid)
    if parts is None:
        raise RuntimeError("두 카메라의 영상이 다 올라오지 않았습니다")
    for cam in (1, 2):
        if len(parts[cam]) > 1:
            target = Path(ctx.video(cam))
            target.parent.mkdir(parents=True, exist_ok=True)
            listing = target.with_suffix(".txt")
            listing.write_text("".join(f"file '{p}'\n" for p in parts[cam]), encoding="utf-8")
            run(ctx, [ffmpeg(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing, "-c", "copy", target])
        out[f"cam{cam}"] = ctx.video(cam)
    for cam in (1, 2):
        if not ctx.pts(cam).exists():
            ctx.progress(0.5 * (cam - 1), f"cam{cam} 프레임 시각표")
            ctx.pts(cam).parent.mkdir(parents=True, exist_ok=True)
            run(ctx, [PY, "-c", "import sys, numpy as np; from futsal.ball.run import frame_times; "
                                "t = frame_times(sys.argv[1]); np.save(sys.argv[2], t); print(len(t), 'frames')",
                      out[f"cam{cam}"], ctx.pts(cam)])
        out[f"pts{cam}"] = str(ctx.pts(cam))
    return out


def done_join(ctx: Ctx) -> dict | None:
    try:
        files = {f"cam{c}": ctx.video(c) for c in (1, 2)}
    except RuntimeError:
        return None
    if all(Path(f).exists() for f in files.values()) and all(ctx.pts(c).exists() for c in (1, 2)):
        return {**files, **{f"pts{c}": str(ctx.pts(c)) for c in (1, 2)}}
    return None


VIEW_FILTER = ("zscale=w=1280:h=720:t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,"
               "zscale=t=bt709:m=bt709:r=tv,format=yuv420p")


def run_view(ctx: Ctx) -> dict:
    """Every frame at its own time: '-enc_time_base demux' keeps the source's time base (without it the encoder
    rounds each time to 1/30 s, 3 ms in 6 s on 12/3's 30.02 fps phone, seconds over a game)."""
    out = {}
    for cam in (1, 2):
        src = ctx.video(cam)
        target = ctx.folder / "view" / f"cam{cam}.mp4"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            hdr = probe_hdr(src)
            vf = VIEW_FILTER if hdr else "scale=1280:-2,format=yuv420p"
            tmp = target.with_suffix(".part.mp4")
            length = float(__import__("numpy").load(ctx.pts(cam))[-1]) if ctx.pts(cam).exists() else 0.0

            def parse(line: str, length=length) -> float | None:
                if line.startswith("out_time_us="):
                    return int(line.split("=")[1]) / 1e6 / length if length > 0 and line.split("=")[1].isdigit() else 0.0
                return -1.0 if re.match(r"^\w+=", line) else None

            run(ctx, [ffmpeg(), "-y", "-loglevel", "error", "-stats_period", "10", "-progress", "pipe:1", "-i", src, "-an",
                      "-vf", vf, "-fps_mode", "passthrough", "-enc_time_base", "demux", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                      "-g", "30", "-movflags", "+faststart", tmp], share=(0.5 * (cam - 1), 0.5 * cam), parse=parse)
            tmp.rename(target)
        out[f"cam{cam}"] = str(target)
    return out


def probe_hdr(video: str) -> bool:
    p = subprocess.run([ffmpeg(), "-hide_banner", "-i", video], capture_output=True, text=True)
    return bool(re.search(r"Video:.*(arib-std-b67|smpte2084|10le)", p.stderr))


def done_view(ctx: Ctx) -> dict | None:
    files = {f"cam{c}": ctx.folder / "view" / f"cam{c}.mp4" for c in (1, 2)}
    return {k: str(v) for k, v in files.items()} if all(v.exists() for v in files.values()) else None


def run_calib(ctx: Ctx) -> dict:
    """The clock offset and each camera's automatic candidate, not yet tracked (the gate looks at the overlays).
    futsal.calib.auto_match without --yes and without input proposes only (exit code 1: nothing approved yet)."""
    d = ctx.calib_dir()
    if all((d / f"calib_cam{c}.json").exists() for c in (1, 2)):
        return done_calib(ctx)
    run(ctx, [PY, "-m", "futsal.calib.auto_match", ctx.video(1), ctx.video(2), "--match", d.name, "--court", ctx.court()],
        ok=(0, 1), env={"FUTSAL_MATCHES": str(d.parent)})
    out = done_calib(ctx)
    if out is None:
        missing = [f"카메라 {c}의 자동 코트 후보" for c in (1, 2)
                   if not ((d / f"calib_cam{c}.json").exists() or (d / f"auto_overlay_cam{c}.jpg").exists())]
        if not (d / "sync.json").exists():
            missing.append("두 카메라의 시간 차 (소리)")
        raise RuntimeError(f"못 만든 것: {', '.join(missing)}. 수동 보정이나 시간 차 입력이 필요합니다")
    return out


def done_calib(ctx: Ctx) -> dict | None:
    d = ctx.calib_dir()
    have = [(d / f"calib_cam{c}.json").exists() or (d / f"auto_overlay_cam{c}.jpg").exists() for c in (1, 2)]
    if all(have) and (d / "sync.json").exists():
        return {"calib_dir": str(d), "sync": str(d / "sync.json")}
    return None


def gate_mapping(ctx: Ctx) -> bool:
    """True: passes without a person ('auto' mode, or already tracked)."""
    d = ctx.calib_dir()
    return ctx.mode == "auto" or all((d / f"calib_cam{c}.json").exists() for c in (1, 2))


def run_track(ctx: Ctx) -> dict:
    """The approved candidates tracked over the whole recording (auto_match --yes reuses the proposals)."""
    d = ctx.calib_dir()
    if not all((d / f"calib_cam{c}.json").exists() for c in (1, 2)):
        videos = [ctx.video(c) if not (d / f"calib_cam{c}.json").exists() else "-" for c in (1, 2)]
        run(ctx, [PY, "-m", "futsal.calib.auto_match", *videos, "--match", d.name, "--court", ctx.court(), "--yes",
                  "--no-sync"], env={"FUTSAL_MATCHES": str(d.parent)})
    out = done_track(ctx)
    if out is None:
        raise RuntimeError("코트를 따라가지 못한 카메라가 있습니다. 수동 보정이 필요합니다")
    return out


def done_track(ctx: Ctx) -> dict | None:
    d = ctx.calib_dir()
    if all((d / f"calib_cam{c}.json").exists() for c in (1, 2)):
        return {f"calib_cam{c}": str(d / f"calib_cam{c}.json") for c in (1, 2)}
    return None


def ball_model() -> str:
    from futsal import models
    return models.resolve("ball_seq")


def run_ball_detect(ctx: Ctx) -> dict:
    out = {}
    for cam in (1, 2):
        csv = ctx.folder / "ball" / f"cand_cam{cam}.csv"
        csv.parent.mkdir(parents=True, exist_ok=True)
        if not csv.exists():
            tmp = csv.with_suffix(".part.csv")
            run(ctx, [PY, "-m", "training.ball.seq.detect", ball_model(), ctx.video(cam), tmp], share=(0.5 * (cam - 1), 0.5 * cam))
            tmp.rename(csv)
        out[f"cam{cam}"] = str(csv)
    return out


def done_ball_detect(ctx: Ctx) -> dict | None:
    files = {f"cam{c}": ctx.folder / "ball" / f"cand_cam{c}.csv" for c in (1, 2)}
    return {k: str(v) for k, v in files.items()} if all(v.exists() for v in files.values()) else None


BALL_LOW = 0.3


def run_ball_path(ctx: Ctx) -> dict:
    b = ctx.folder / "ball"
    cand = done_ball_detect(ctx)
    common = [ctx.video(1), ctx.video(2), cand["cam1"], cand["cam2"], ctx.pts(1), ctx.pts(2)]
    chain, labels, path = b / "chain.npz", b / "labels.npz", b / "path.npz"
    run(ctx, [PY, "research/ball3d/game.py", *common, chain, "--shift", f"{ctx.offset():.4f}", "--low", BALL_LOW], share=(0, 0.4))
    run(ctx, [PY, "research/ball3d/labels.py", *common, chain, labels, "--low", BALL_LOW], share=(0.4, 0.6))
    run(ctx, [PY, "research/ball3d/path.py", *common, chain, labels, path, "--low", BALL_LOW], share=(0.6, 1.0))
    return {"chain": str(chain), "labels": str(labels), "path": str(path)}


def done_ball_path(ctx: Ctx) -> dict | None:
    b = ctx.folder / "ball"
    files = {k: b / f"{k}.npz" for k in ("chain", "labels", "path")}
    return {k: str(v) for k, v in files.items()} if files["path"].exists() else None


def run_games(ctx: Ctx) -> dict:
    """Games from the ball's path (stretches between breaks of 60 s or more without the ball's place), on cam1's
    clock. Proposed: a person confirms them (games_ok)."""
    import numpy as np
    sys.path.insert(0, str(REPO / "research" / "ball3d"))
    import games as finder
    path = np.load(done_ball_path(ctx)["path"])
    t2 = np.load(ctx.pts(2))
    placed = np.zeros(len(t2), bool)
    placed[path["frame"][np.isfinite(path["xyz"][:, 0])]] = True
    shift = float(path["shift"])
    found = finder.games(t2, placed)
    rows = [{"start_s": round(a + shift, 2), "end_s": round(b + shift, 2), "kind": "game", "source": f"공 경로 ({share:.0%})"}
            for a, b, share in found]
    ctx.say(f"{len(rows)} game(s): " + ", ".join(f"{r['start_s']:.0f}-{r['end_s']:.0f} s" for r in rows))
    ctx.db.set_games(ctx.rid, rows, confirmed=False, source="ball")
    return {"games": rows}


def done_games(ctx: Ctx) -> dict | None:
    rows = ctx.db.games(ctx.rid)
    return {"games": [{k: g[k] for k in ("n", "start_s", "end_s", "kind")} for g in rows]} if rows else None


def gate_games(ctx: Ctx) -> bool:
    return ctx.mode == "auto" or (bool(ctx.db.games(ctx.rid)) and all(g["confirmed"] for g in ctx.db.games(ctx.rid)))


CLIP_S = 120


def clips(start: float, end: float) -> list[str]:
    """The pre-label clips (research/prelabel/clips.py: <start>-<length>, cam1's clock) that cover a game."""
    out, t = [], int(start // CLIP_S * CLIP_S)
    while t < end:
        out.append(f"{t}-{CLIP_S}")
        t += CLIP_S
    return out


def run_people(ctx: Ctx) -> dict:
    g = ctx.game_row()
    a, b = int(g["start_s"] // CLIP_S * CLIP_S), int(-(-g["end_s"] // CLIP_S) * CLIP_S)
    run(ctx, [PY, "research/prelabel/clips.py", ctx.rid, a, b, "--videos", ctx.video(1), ctx.video(2)])
    return done_people(ctx) or {}


def done_people(ctx: Ctx) -> dict | None:
    g = ctx.db.game(ctx.rid, ctx.game)
    if g is None:
        return None
    have = [c for c in clips(g["start_s"], g["end_s"]) if (paths.data() / "prelabel" / f"{ctx.rid}_{c}.npz").exists()]
    return {"clips": have} if have and len(have) == len(clips(g["start_s"], g["end_s"])) else None


def run_link(ctx: Ctx) -> dict:
    g = ctx.game_row()
    P, R = paths.data() / "prelabel", paths.runs() / ctx.rid
    cl = [c for c in clips(g["start_s"], g["end_s"]) if (P / f"{ctx.rid}_{c}.npz").exists()]
    if not cl:
        raise RuntimeError("사람 관측(사전 라벨 클립)이 없습니다")
    d = ctx.game_dir() / "people"
    d.mkdir(parents=True, exist_ok=True)
    runs = [R / c for c in cl]
    nice = ["nice", "-n", "10"] if os.name == "posix" else []
    env = {"CUDA_VISIBLE_DEVICES": ""}
    run(ctx, nice + [PY, "research/inview/look.py", d / "head_a.npz", P / "bridge_model.json", *runs], env=env, share=(0, 0.3))
    run(ctx, nice + [PY, "research/inview/look.py", d / "head_b.npz", P / "bridge_model_g1b.json", *runs, "--head", d / "head_a.npz"],
        env=env, share=(0.3, 0.6))
    run(ctx, nice + [PY, "research/inview/game.py", P / "bridge_model_g1b.json", d / "head_b.npz", P, R, ctx.rid, d, *cl,
                     "--court", ctx.court()], env=env, share=(0.6, 1.0))
    return done_link(ctx) or {}


def done_link(ctx: Ctx) -> dict | None:
    d = ctx.folder / "games" / str(ctx.game) / "people"
    if (d / "tracks.json").exists() and (d / "joints.npz").exists():
        return {"tracks": str(d / "tracks.json"), "joints": str(d / "joints.npz")}
    return None


def run_bundle(ctx: Ctx) -> dict:
    from service.web import bundle
    return bundle.build(ctx)


def done_bundle(ctx: Ctx) -> dict | None:
    m = ctx.folder / "games" / str(ctx.game) / "manifest.json"
    return {"manifest": str(m)} if m.exists() else None


STAGES = {s.key: s for s in [
    Stage("join", "영상 확인", "recording", "cpu", [], "매핑", run_join, done_join),
    Stage("view", "보기용 영상", "recording", "cpu", ["join"], "매핑", run_view, done_view),
    Stage("calib", "시간 맞춤·보정 후보", "recording", "cpu", ["join"], "매핑", run_calib, done_calib),
    Stage("mapping_ok", "매핑 확인", "recording", "gate", ["calib"], "매핑"),
    Stage("track", "코트 따라가기", "recording", "cpu", ["mapping_ok"], "매핑", run_track, done_track),
    Stage("ball_detect", "공 후보", "recording", "gpu", ["join"], "공", run_ball_detect, done_ball_detect),
    Stage("ball_path", "공 경로", "recording", "cpu", ["ball_detect", "track"], "공", run_ball_path, done_ball_path),
    Stage("games", "경기 나누기", "recording", "cpu", ["ball_path"], "경기 구간", run_games, done_games),
    Stage("games_ok", "경기 구간 확인", "recording", "gate", ["games"], "경기 구간"),
    Stage("people", "사람 관측", "game", "gpu", ["games_ok"], "사람", run_people, done_people),
    Stage("link", "사람 연결", "game", "cpu", ["people"], "사람", run_link, done_link),
    Stage("bundle", "결과 묶음·지표", "game", "cpu", ["link", "ball_path"], "지표", run_bundle, done_bundle),
]}
GATES = {"mapping_ok": gate_mapping, "games_ok": gate_games}
RECORDING_STAGES = [k for k, s in STAGES.items() if s.scope == "recording"]
GAME_STAGES = [k for k, s in STAGES.items() if s.scope == "game"]
GROUPS = ["매핑", "공", "경기 구간", "사람", "지표"]


def dependents(key: str) -> list[str]:
    """Every stage that needs `key`, directly or not, in stage order."""
    out, todo = [], [key]
    while todo:
        k = todo.pop()
        for s in STAGES.values():
            if k in s.needs and s.key not in out:
                out.append(s.key)
                todo.append(s.key)
    order = list(STAGES)
    return sorted(out, key=order.index)


def now() -> float:
    return time.time()
