"""Pre-label a stretch of a recording, clip by clip (docs/redesign.md, data engine). Needs a GPU.

    python research/prelabel/clips.py MATCH START END [--clip 120] [--size 1008n] [--pose rtmw-x] [--videos CAM1 CAM2]

MATCH is the folder of the recording under FUTSAL_VIDEOS: its two *_sync.mp4, or where no start-aligned copies
were cut (12/1, 12/3) the two originals that data/matches/<MATCH>/sync.json names (analyze takes the clocks'
difference from that file); --videos names the two files instead (the web service). START and END are seconds on cam1's clock. Per clip of --clip seconds, each step in its own process (one model on the GPU at a time) and skipped when
its result is there:
  boxes    python -m futsal.pipeline.analyze --no-video     FUTSAL_RUNS/<match>/<start>-<length>
  tracks   research/sam3_teacher/run.py, both cameras       FUTSAL_DATA/prelabel/work/sam3
  joints   research/pose_teacher/infer.py                   FUTSAL_DATA/prelabel/work/pose
  file     research/prelabel/build.py                       FUTSAL_DATA/prelabel/<match>_<start>-<length>.npz, _review.csv
A step that fails stops that clip only; the line it printed last is shown, the rest is in the clip's .log.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from futsal import paths  # noqa: E402
from futsal.calib import nearfar  # noqa: E402


def match_videos(folder: Path) -> list[str]:
    """[cam1's video, cam2's] of a recording's folder: see the module docstring."""
    videos = sorted(str(p) for p in folder.glob("*_sync.mp4"))
    if len(videos) == 2:
        return videos
    found = {}
    for p in sorted(folder.glob("*.mp4")):
        f = nearfar.find_video(str(p))
        if f:
            found[f[1]] = str(p)
    assert sorted(found) == [1, 2], f"two *_sync.mp4, or the two videos of data/matches/{folder.name}/sync.json, expected in {folder}"
    return [found[1], found[2]]


def step(log: Path, *args: str) -> bool:
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(args)}\n")
        f.flush()
        return subprocess.run([sys.executable, *args], stdout=f, stderr=subprocess.STDOUT, cwd=ROOT).returncode == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("match")
    ap.add_argument("start", type=float)
    ap.add_argument("end", type=float)
    ap.add_argument("--clip", type=float, default=120.0)
    ap.add_argument("--size", default="1008n")
    ap.add_argument("--pose", default="rtmw-x")
    ap.add_argument("--videos", nargs=2, metavar=("CAM1", "CAM2"), help="the two videos (else found in FUTSAL_VIDEOS/MATCH)")
    a = ap.parse_args()
    videos = a.videos or match_videos(paths.videos() / a.match)
    out = paths.data() / "prelabel"
    sam, pose = out / "work" / "sam3", out / "work" / "pose"
    out.mkdir(parents=True, exist_ok=True)
    t = a.start
    while t < a.end:
        length = min(a.clip, a.end - t)
        name = f"{t:g}-{length:g}"
        run, key, t0 = paths.runs() / a.match / name, f"{a.match}_{name}", time.time()
        log = out / f"{key}.log"
        ok = True
        if not ((run / "summary.json").exists() and (run / "det_cam2.json").exists()):
            ok = step(log, "-m", "futsal.pipeline.analyze", "--video", *videos, "--start", f"{t:g}", "--duration",
                      f"{length:g}", "--no-video", "--out", str(run))
        need = [f"{run}:{c}" for c in ("cam1", "cam2") if not (sam / f"{key}_{c}_sam3_{a.size}.npz").exists()]
        if ok and need:
            ok = step(log, "research/sam3_teacher/run.py", str(sam), a.size, *need)
        if ok and not (pose / f"{key}_{a.pose}_cam2.npy").exists():
            ok = step(log, "research/pose_teacher/infer.py", str(pose), a.pose, str(run))
        if ok and not (out / f"{key}.npz").exists():
            ok = step(log, "research/prelabel/build.py", str(sam), a.size, str(pose), a.pose, str(out), str(run))
        last = [x for x in log.read_text().splitlines() if x.strip()][-5 if ok else -1:] if log.exists() else []
        print(f"{key}: {'done' if ok else 'FAILED'} in {time.time() - t0:.0f} s\n" + "\n".join(last), flush=True)
        t += length


if __name__ == "__main__":
    main()
