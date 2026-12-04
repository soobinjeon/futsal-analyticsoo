"""Game splitting (docs/redesign.md, step 0): person boxes once a second over a whole recording, both cameras, saved
as the pipeline's detection cache OUT_DIR/<match>_cam<N>.json. About 20 minutes for a 59-minute match (RTX 4060 Ti).

    python research/game_split/sweep.py OUT_DIR MATCH        (MATCH: folder under FUTSAL_VIDEOS with the _sync copies)
"""
import sys
from pathlib import Path

from futsal import models, paths
from futsal.detect import person as detect

out, match = Path(sys.argv[1]), sys.argv[2]
out.mkdir(parents=True, exist_ok=True)
vids = sorted(str(p) for p in (paths.videos() / match).glob("*_sync.mp4"))
det = detect.yolo_detector(models.resolve("person"), conf=0.1, imgsz=1280)
for i, v in enumerate(vids):
    f = out / f"{match}_cam{i + 1}.json"
    if f.exists():
        continue
    d, fps, n = detect.detect_video(v, det, rate_hz=1.0, progress=False)
    detect.save(d, str(f), video=Path(v).name, rate=1.0)
    print(match, f"cam{i + 1}", len(d), "boxes", fps, n, flush=True)
