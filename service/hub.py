"""One page for everything there is to look at: jobs, results, the person's own checks, models and data, GPUs.

    python -m service.hub [--port 8100] [--config FILE]
    python -m service.hub add NAME LOG [--on REMOTE] [--done TEXT] [--what TEXT] [--config FILE]
    python -m service.hub init [--config FILE]

Opens on 127.0.0.1 only (no login). What it shows comes from the data folder (futsal.paths) and from a config
file outside the repository, FUTSAL_DATA/hub/hub.json, because that file names machines:

    {"remotes":   {"pod": {"exec": ["kubectl", "exec", "-n", "NS", "POD", "--"], "data": "/data/futsal"}},
     "jobs":      [{"name": "…", "what": "…", "log": "/path/x.log", "on": "pod", "done": "all done"}],
     "results":   ["~/dataset/futsal/prelabel"],
     "tasks":     [{"kind": "names", "file": "…/chains_X.json", "labels": "…/prelabel"},
                   {"kind": "joints", "file": "…/check.json", "labels": "…/prelabel", "match": "1008", "clips": ["360-120"]}],
     "prometheus": "http://HOST:PORT", "gpu_nodes": ["node"], "gpu_limits": {"node": {"power_w": 420, "temp_c": 80}}}

  jobs      a job is a log file, here or on a remote (reached with the remote's command prefix). No log yet:
            waiting. The text `done` in it: finished. A Python traceback or `fail` in its last lines: failed.
            Otherwise running, with how long ago it last wrote to the log or to one of the files in `watch` (for
            a job that writes a big file and no log lines). `add` puts a job on the list.
  results   every tracks.json under FUTSAL_RUNS and the `results` folders (two folders deep): opens in the 2D
            viewer, and the videos next to it play in the page.
  tasks     the checks only a person can do. The page shows how far each is and starts its tool
            (service.label.names, service.label.joints) on a free port when asked.
  models    configs/models.toml against the model folder; training results of FUTSAL_RUNS/train and of the
            remotes that have a `data` folder; the dataset folders.
  gpus      power, temperature, load and memory of the listed nodes' GPUs from Prometheus (DCGM exporter), red
            over the limits.
The pictures and videos show people: the page is for this machine.
"""
from __future__ import annotations

import argparse
import http.server
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

from futsal import models, paths

HERE = Path(__file__).resolve().parent
VIEWER = HERE / "viewer"
ROOT = HERE.parent
PERIOD = {"jobs": 20, "results": 60, "tasks": 15, "models": 300, "gpus": 15}
TAIL = 12
EXAMPLE = {"remotes": {}, "jobs": [], "results": [], "tasks": [], "prometheus": "", "gpu_nodes": [], "gpu_limits": {}}


def config_path() -> Path:
    return paths.data() / "hub" / "hub.json"


def load_config(file: Path) -> dict:
    return EXAMPLE | (json.loads(file.read_text(encoding="utf-8")) if file.exists() else {})


# ---------------------------------------------------------------- jobs

def job_script(jobs: list) -> str:
    """A shell script that prints, for every job's log: a marker, its last change (s), how often `done` is in it,
    and its last lines; then the machine's clock."""
    out = []
    for i, j in enumerate(jobs):
        f, done = shlex.quote(j["log"]), shlex.quote(j.get("done", "all done"))
        seen = " ".join(shlex.quote(x) for x in [j["log"], *j.get("watch", [])])
        out.append(f'echo "@@job {i}"; if [ -f {f} ]; then stat -c %Y {seen} 2>/dev/null | sort -n | tail -n 1; grep -c -F -- {done} {f}; '
                   f"tail -c 6000 {f} | tr '\\r' '\\n' | grep -v '^[[:space:]]*$' | tail -n {TAIL}; else echo missing; fi")
    return "; ".join(out + ['echo "@@now"; date +%s'])


def parse_jobs(jobs: list, text: str) -> list:
    """The state of every job from job_script's output: waiting / running / done / failed."""
    parts = re.split(r"^@@(job \d+|now)\n", text, flags=re.M)
    got = dict(zip(parts[1::2], parts[2::2]))
    now = float(got.get("now", "0").strip() or 0)
    out = []
    for i, j in enumerate(jobs):
        lines = got.get(f"job {i}", "missing").splitlines()
        row = {"name": j["name"], "what": j.get("what", ""), "on": j.get("on", ""), "log": j["log"], "tail": [], "idle_s": None}
        if lines[:1] == ["missing"] or len(lines) < 2:
            row["state"] = "waiting"
        else:
            row["tail"] = [x[:300] for x in lines[2:]]
            row["idle_s"] = max(now - float(lines[0]), 0.0)
            fail = j.get("fail")
            failed = any("Traceback (most recent call last)" in x or (fail and fail in x) for x in row["tail"])
            row["state"] = "done" if int(lines[1]) > 0 else "failed" if failed else "running"
        out.append(row)
    return out


def run(cmd: list, timeout: float = 20) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, errors="replace").stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def jobs_state(cfg: dict) -> list:
    out = [None] * len(cfg["jobs"])
    places = {}
    for i, j in enumerate(cfg["jobs"]):
        places.setdefault(j.get("on", ""), []).append(i)
    for on, idx in places.items():
        mine = [cfg["jobs"][i] for i in idx]
        prefix = cfg["remotes"].get(on, {}).get("exec", []) if on else []
        text = run([*prefix, "sh", "-c", job_script(mine)]) if (prefix or not on) else ""
        rows = parse_jobs(mine, text) if text else [{"name": j["name"], "what": j.get("what", ""), "on": on, "log": j["log"],
                                                     "tail": [], "idle_s": None, "state": "unreachable"} for j in mine]
        for i, r in zip(idx, rows):
            out[i] = r
    return out


# ---------------------------------------------------------------- results

_seen: dict = {}


def result_info(tracks: Path) -> dict:
    """What a tracks.json holds (read once per change of the file)."""
    st = tracks.stat()
    key = (str(tracks), st.st_mtime_ns)
    if key not in _seen:
        try:
            d = json.loads(tracks.read_text(encoding="utf-8"))
            _seen[key] = {"players": len(d.get("players", [])), "minutes": round(d.get("n_frames", 0) / max(d.get("fps", 10), 1) / 60, 1),
                          "ball": bool(d.get("ball")), "km": round(sum((p.get("stats") or {}).get("distance_m", 0) for p in d.get("players", [])) / 1000, 1)}
        except (ValueError, OSError):
            _seen[key] = {"players": 0, "minutes": 0, "ball": False, "km": 0}
    return _seen[key] | {"changed": st.st_mtime}


def results(roots: list) -> list:
    """Every tracks.json at most two folders below a root, newest first: [{id, name, folder, videos, ...}]."""
    out, seen = [], set()
    for root in roots:
        root = Path(root).expanduser()
        if not root.is_dir():
            continue
        for f in sorted([*root.glob("*/tracks.json"), *root.glob("*/*/tracks.json")]):
            if f.resolve() in seen or "train" in f.relative_to(root).parts[:1]:
                continue
            seen.add(f.resolve())
            out.append({"name": str(f.parent.relative_to(root)), "root": str(root), "folder": str(f.parent),
                        "videos": sorted(v.name for v in f.parent.glob("*.mp4"))} | result_info(f))
    out.sort(key=lambda r: -r["changed"])
    for i, r in enumerate(out):
        r["id"] = i
    return out


# ---------------------------------------------------------------- the person's checks

def task_progress(task: dict) -> dict:
    """How far a check is: {done, total, unit}; total None when the tool has not made its file yet."""
    f = Path(task["file"]).expanduser()
    if task["kind"] == "names":
        chains = json.loads(f.read_text(encoding="utf-8"))["chains"] if f.exists() else []
        names_file = f.with_name(f.stem + "_names.json")
        named = json.loads(names_file.read_text(encoding="utf-8"))["tracklets"] if names_file.exists() else {}
        done = sum(any(f"{t['clip']}/{t['camera']}/{t['track']}" in named for t in ch["tracklets"]) for ch in chains)
        return {"done": done, "total": len(chains) if f.exists() else None, "unit": "묶음"}
    if task["kind"] == "joints":
        items = json.loads(f.read_text(encoding="utf-8"))["items"] if f.exists() else []
        return {"done": sum(it.get("verdict") is not None for it in items), "total": len(items) if f.exists() else None, "unit": "명"}
    raise ValueError(f"unknown kind of task: {task['kind']}")


def task_command(task: dict, port: int) -> list:
    f, labels = str(Path(task["file"]).expanduser()), str(Path(task["labels"]).expanduser())
    if task["kind"] == "names":
        return [sys.executable, "-u", "-m", "service.label.names", f, labels, "--port", str(port)]
    cmd = [sys.executable, "-u", "-m", "service.label.joints", f, labels, task["match"], "--port", str(port)]
    return cmd + (["--clips", *task["clips"]] if task.get("clips") else [])


TITLE = {"names": "묶음에 선수 이름 붙이기 (긴 ID 정답)", "joints": "관절 표본 확인 (관절 정답)"}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------------------------------------------------------------- models and data

def model_rows() -> list:
    out = []
    for name, e in models.registry().items():
        f = paths.models() / e["file"]
        out.append({"name": name, "file": e["file"], "here": f.is_file(), "mb": round(f.stat().st_size / 1e6, 1) if f.is_file() else None,
                    "optional": bool(e.get("optional")), "note": e.get("note", ""), "source": e.get("source", "")})
    return out


def train_rows(root: Path, where: str = "") -> list:
    """Training results <root>/<area>/<version>: whether the weights are there, and metrics.json's numbers."""
    out = []
    for d in sorted(root.glob("*/*/")) if root.is_dir() else []:
        m, nums = d / "metrics.json", {}
        if m.is_file():
            try:
                nums = {k: v for k, v in json.loads(m.read_text(encoding="utf-8")).items() if isinstance(v, (int, float))}
            except ValueError:
                pass
        best = d / "weights" / "best.pt"
        out.append({"area": d.parent.name, "version": d.name, "where": where, "weights": best.is_file(),
                    "changed": (best if best.is_file() else d).stat().st_mtime, "metrics": nums})
    return out


REMOTE_TRAIN = ('cd {data}/runs/train 2>/dev/null && for d in */*/; do [ -d "$d" ] || continue; '
                'if [ -f "$d/weights/best.pt" ]; then echo "$d 1 $(stat -c %Y "$d/weights/best.pt")"; else echo "$d 0 $(stat -c %Y "$d")"; fi; done')


def remote_train_rows(cfg: dict) -> list:
    out = []
    for name, r in cfg["remotes"].items():
        if not r.get("data"):
            continue
        for line in run([*r["exec"], "sh", "-c", REMOTE_TRAIN.format(data=shlex.quote(r["data"]))]).splitlines():
            d, has, t = line.rsplit(" ", 2)
            area, version = d.strip("/").split("/")[:2]
            out.append({"area": area, "version": version, "where": name, "weights": has == "1", "changed": float(t), "metrics": {}})
    return out


def dataset_rows() -> list:
    out = []
    for d in sorted(paths.datasets().iterdir()) if paths.datasets().is_dir() else []:
        if not d.is_dir():
            continue
        n = size = 0
        for base, _, files in os.walk(d):
            for f in files:
                n += 1
                try:
                    size += os.lstat(os.path.join(base, f)).st_size
                except OSError:
                    pass
        out.append({"name": d.name, "files": n, "gb": round(size / 1e9, 2), "changed": d.stat().st_mtime})
    return out


# ---------------------------------------------------------------- GPUs

GPU_METRICS = {"power_w": "DCGM_FI_DEV_POWER_USAGE", "temp_c": "DCGM_FI_DEV_GPU_TEMP", "util": "DCGM_FI_DEV_GPU_UTIL",
               "mem_mb": "DCGM_FI_DEV_FB_USED"}


def gpu_rows(samples: dict, limits: dict) -> list:
    """samples {metric key: [({labels}, value)]} -> one row per GPU, with the limits it is over."""
    rows = {}
    for key, got in samples.items():
        for lab, v in got:
            rows.setdefault((lab.get("Hostname", "?"), str(lab.get("gpu", "?"))), {})[key] = float(v)
    out = []
    for (node, gpu), r in sorted(rows.items()):
        lim = limits.get(node, {})
        out.append({"node": node, "gpu": gpu, **r, "over": sorted(k for k, top in lim.items() if r.get(k, 0) > top), "limits": lim})
    return out


def gpus_state(cfg: dict) -> list:
    if not cfg["prometheus"] or not cfg["gpu_nodes"]:
        return []
    samples = {}
    for key, metric in GPU_METRICS.items():
        q = f'{metric}{{Hostname=~"{"|".join(cfg["gpu_nodes"])}"}}'
        url = cfg["prometheus"].rstrip("/") + "/api/v1/query?" + urllib.parse.urlencode({"query": q})
        try:
            with urllib.request.urlopen(url, timeout=6) as r:
                samples[key] = [(x["metric"], x["value"][1]) for x in json.load(r)["data"]["result"]]
        except (OSError, ValueError, KeyError):
            return [{"node": "Prometheus", "gpu": "-", "over": [], "limits": {}, "error": True}]
    return gpu_rows(samples, cfg["gpu_limits"])


# ---------------------------------------------------------------- the server

def byte_range(header: str | None, size: int) -> tuple[int, int] | None:
    """(first, last) of a `Range: bytes=a-b` header for a file of `size` bytes; None: the whole file."""
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", (header or "").strip())
    if not m or (not m.group(1) and not m.group(2)) or size == 0:
        return None
    if not m.group(1):
        return max(size - int(m.group(2)), 0), size - 1
    a, b = int(m.group(1)), int(m.group(2)) if m.group(2) else size - 1
    return (a, min(b, size - 1)) if a <= min(b, size - 1) else None


class Hub:
    def __init__(self, config: Path):
        self.config_file = config
        self.state = {k: [] for k in PERIOD}
        self.at = {k: 0.0 for k in PERIOD}
        self.busy = set()
        self.tools = {}                                      # task index -> (process, port)
        self.lock = threading.Lock()

    def cfg(self) -> dict:
        return load_config(self.config_file)

    def refresh(self, key: str):
        cfg = self.cfg()
        try:
            if key == "jobs":
                got = jobs_state(cfg)
            elif key == "results":
                got = results([paths.runs(), *cfg["results"]])
            elif key == "tasks":
                got = [{"kind": t["kind"], "title": t.get("title") or TITLE[t["kind"]], "file": t["file"]} | task_progress(t)
                       | {"url": self.tool_url(i)} for i, t in enumerate(cfg["tasks"])]
            elif key == "models":
                got = {"models": model_rows(), "train": train_rows(paths.runs() / "train") + remote_train_rows(cfg),
                       "datasets": dataset_rows()}
            else:
                got = gpus_state(cfg)
            self.state[key] = got
        finally:
            self.at[key] = time.time()
            self.busy.discard(key)

    def snapshot(self) -> dict:
        """What is known now; whatever is older than its period is read again in the background."""
        for key, period in PERIOD.items():
            with self.lock:
                due = time.time() - self.at[key] > period and key not in self.busy
                if due:
                    self.busy.add(key)
            if due:
                threading.Thread(target=self.refresh, args=(key,), daemon=True).start()
        return {**self.state, "read_at": dict(self.at), "now": time.time(), "config": str(self.config_file),
                "config_there": self.config_file.exists()}

    def tool_url(self, i: int) -> str | None:
        p = self.tools.get(i)
        return f"http://127.0.0.1:{p[1]}/" if p and p[0].poll() is None else None

    def open_tool(self, i: int) -> str:
        with self.lock:
            if not self.tool_url(i):
                port = free_port()
                env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
                self.tools[i] = (subprocess.Popen(task_command(self.cfg()["tasks"][i], port), cwd=ROOT, env=env,
                                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), port)
            return self.tool_url(i)

    def close(self):
        for p, _ in self.tools.values():
            if p.poll() is None:
                p.terminate()


KINDS = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".json": "application/json", ".mp4": "video/mp4", ".png": "image/png", ".jpg": "image/jpeg"}


def handler(hub: Hub):
    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def body(self, data: bytes, kind: str, code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def file(self, f: Path):
            if not f.is_file():
                return self.body(b"not found", "text/plain", 404)
            size, kind = f.stat().st_size, KINDS.get(f.suffix, "application/octet-stream")
            rng = byte_range(self.headers.get("Range"), size)
            a, b = rng or (0, size - 1)
            self.send_response(206 if rng else 200)
            self.send_header("Content-Type", kind)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(max(b - a + 1, 0)))
            if rng:
                self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
            self.end_headers()
            with open(f, "rb") as fh:
                fh.seek(a)
                left = b - a + 1
                while left > 0:
                    chunk = fh.read(min(1 << 20, left))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    left -= len(chunk)

        def do_GET(self):
            path = urllib.parse.unquote(self.path.split("?", 1)[0])
            if path == "/":
                return self.file(HERE / "hub.html")
            if path == "/api/state":
                return self.body(json.dumps(hub.snapshot(), ensure_ascii=False).encode(), "application/json")
            if path.startswith("/viewer/"):
                f = (VIEWER / (path[len("/viewer/"):] or "index.html")).resolve()
                return self.file(f) if VIEWER in f.parents else self.body(b"not found", "text/plain", 404)
            m = re.fullmatch(r"/r/(\d+)/([^/]+)", path)
            if m:                                             # only a listed result's tracks.json and its videos
                rows = [r for r in hub.state["results"] if r["id"] == int(m.group(1))]
                if rows and (m.group(2) == "tracks.json" or m.group(2) in rows[0]["videos"]):
                    return self.file(Path(rows[0]["folder"]) / m.group(2))
            self.body(b"not found", "text/plain", 404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b"{}"
            origin = self.headers.get("Origin")
            if origin and urllib.parse.urlsplit(origin).netloc != self.headers.get("Host"):
                return self.body(b"other origin", "text/plain", 403)
            if self.path == "/api/open":
                try:
                    url = hub.open_tool(int(json.loads(raw)["task"]))
                except (ValueError, KeyError, IndexError, OSError) as e:
                    return self.body(json.dumps({"error": str(e)}).encode(), "application/json", 400)
                hub.at["tasks"] = 0.0
                return self.body(json.dumps({"url": url}).encode(), "application/json")
            self.body(b"not found", "text/plain", 404)

        def log_message(self, *args):
            pass
    return H


def add_job(file: Path, name: str, log: str, on: str = "", done: str = "all done", what: str = "") -> dict:
    cfg = load_config(file)
    job = {"name": name, "what": what, "log": log, "on": on, "done": done}
    cfg["jobs"] = [j for j in cfg["jobs"] if j["name"] != name] + [job]
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(file)
    return job


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="python -m service.hub", description="작업·결과·확인할 일·모델·GPU를 한 화면에서 보기")
    ap.add_argument("--config", default=None, help="기본: FUTSAL_DATA/hub/hub.json")
    if argv[:1] == ["add"]:
        ap.add_argument("name")
        ap.add_argument("log")
        ap.add_argument("--on", default="")
        ap.add_argument("--done", default="all done")
        ap.add_argument("--what", default="")
        a = ap.parse_args(argv[1:])
        print(add_job(Path(a.config).expanduser() if a.config else config_path(), a.name, a.log, a.on, a.done, a.what))
        return
    if argv[:1] == ["init"]:
        a = ap.parse_args(argv[1:])
        file = Path(a.config).expanduser() if a.config else config_path()
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(json.dumps(EXAMPLE, ensure_ascii=False, indent=1), encoding="utf-8")
        print(file)
        return
    ap.add_argument("--port", type=int, default=8100)
    a = ap.parse_args(argv)
    hub = Hub(Path(a.config).expanduser() if a.config else config_path())
    server = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), handler(hub))
    print(f"설정: {hub.config_file}{'' if hub.config_file.exists() else ' (없음: python -m service.hub init)'}\n"
          f"→ http://127.0.0.1:{a.port}/   (끝내려면 Ctrl+C)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        hub.close()


if __name__ == "__main__":
    main()
