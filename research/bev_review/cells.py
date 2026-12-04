"""BEV review (docs/bev-review.md): per 4 m cell of the court, the pairs, the measured median gap (cam2 - cam1), the
cubic field of the first window there, and how many confident boxes each camera has there.

    python research/bev_review/cells.py OUT_DIR RUN_DIR [...]     (OUT_DIR of measure.py; runs of one match)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from measure import CELL, NX, NY, cells, court, load_window, window_key  # noqa: E402
from futsal.track.align import _features  # noqa: E402

out = Path(sys.argv[1])
allP = [w for w in np.load(out / "pairs.npy", allow_pickle=True) if w["key"].split("/")[0] == Path(sys.argv[2]).parent.name]
rep = json.loads((out / "report.json").read_text())
runs = [Path(r) for r in sys.argv[2:]]

mid = np.concatenate([p["mid"] for p in allP])
d = np.concatenate([p["d"] for p in allP])
cx, cy = cells(mid)

# boxes per cell per camera (in court, conf >= 0.5), all windows
seen = {"cam1": np.zeros((NX, NY), int), "cam2": np.zeros((NX, NY), int)}
for run in runs:
    _, _, cams = load_window(run)
    for n, c in cams.items():
        m = court.contains(c.xy_raw, 0.0) & (c.conf >= 0.5)
        x, y = cells(c.xy_raw[m])
        np.add.at(seen[n], (x, y), 1)

W = np.array(rep[window_key(runs[0])]["coef"]["cam1"])
print(f"cell rows: y from {court.width:.0f} (top) to 0; x from 0 to {court.length:.0f}. Field from window {window_key(runs[0])}")
for title, fn in [
    ("pairs", lambda x, y, m: f"{m.sum():5d}"),
    ("measured |median gap| m", lambda x, y, m: f"{np.linalg.norm(np.median(d[m], 0)):5.2f}" if m.sum() >= 15 else "    ."),
    ("cubic field |cam1->cam2| m at cell centre", lambda x, y, m: f"{np.linalg.norm(_features(np.array([[(x + .5) * CELL, (y + .5) * CELL]]), court) @ W):5.2f}"),
    ("cam1 boxes", lambda x, y, m: f"{seen['cam1'][x, y]:5d}"),
    ("cam2 boxes", lambda x, y, m: f"{seen['cam2'][x, y]:5d}"),
]:
    print(title)
    for y in reversed(range(NY)):
        print("  " + " ".join(fn(x, y, (cx == x) & (cy == y)) for x in range(NX)))
