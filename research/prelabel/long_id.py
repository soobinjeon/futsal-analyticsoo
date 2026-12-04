"""Long-ID ground truth of a game from the named chains: every STEP seconds, who is where.

    python research/prelabel/long_id.py CHAINS.json LABEL_DIR OUT.json [--step 10]

CHAINS.json is chains.py's output and CHAINS_names.json, next to it, what a person chose in the naming page
(python -m service.label.names). Tracklets named as a player are used; "not a player", "two people in it" and
unnamed ones are not. Per sample time and player: the box in each camera that has the player in the frame nearest
to that time (within 0.06 s) and the foot point on the court (mean of the cameras). Prints how much of the game the
names cover: a player who is on the court but in no named tracklet at a sample time is simply missing there.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import CAMS, load  # noqa: E402


def main():
    a = sys.argv[1:]
    step = float(a[a.index("--step") + 1]) if "--step" in a else 10.0
    chains_file, labels, dst = Path(a[0]), Path(a[1]), Path(a[2])
    chains = json.loads(chains_file.read_text())
    names = json.loads(chains_file.with_name(chains_file.stem + "_names.json").read_text())
    clips = {}
    for p in sorted(labels.glob(f"{chains['match']}_*-*.npz")):
        meta, cams = load(p)
        clips[meta["window"]] = cams
    rows = defaultdict(list)                                       # player -> (camera, t, box, xy, on the court)
    used = defaultdict(int)
    for key, who in names["tracklets"].items():
        used[who if isinstance(who, str) else "player"] += 1
        if not isinstance(who, int):
            continue
        clip, cam, track = key.split("/")
        d = clips[clip][cam]
        for i in np.flatnonzero(d["track"] == int(track)):
            rows[who].append((cam, float(d["t"][i]), d["box"][i], d["xy"][i], bool(d["court"][i])))
    t0, t1 = chains["window_cam1_s"]
    samples, seen = [], defaultdict(int)
    for t in np.arange(t0, t1 + 1e-6, step):
        who = []
        for pid, rs in sorted(rows.items()):
            entry, xy = {"player": pid}, []
            for cam in CAMS:
                near = [r for r in rs if r[0] == cam and abs(r[1] - t) <= 0.06]
                if near:
                    r = min(near, key=lambda r: abs(r[1] - t))
                    entry[cam] = [round(float(v), 1) for v in r[2]]
                    if r[4]:
                        xy.append(r[3])
            if len(entry) > 1:
                entry["xy"] = [round(float(v), 2) for v in np.mean(xy, 0)] if xy else None
                who.append(entry)
                seen[pid] += 1
        samples.append({"t": round(float(t), 2), "who": who})
    dst.write_text(json.dumps({"match": chains["match"], "window_cam1_s": [t0, t1], "step_s": step,
                               "players": names["players"], "samples": samples}, ensure_ascii=False))
    n = len(samples)
    print(f"{chains['match']} {t0:g}-{t1:g} s: {n} sample times every {step:g} s, {len(rows)} players from {used['player']} named "
          f"tracklets ({used['none']} not a player, {used['mixed']} with two people)\n   players per sample time: median "
          f"{np.median([len(s['who']) for s in samples]):.0f}, min {min(len(s['who']) for s in samples)}\n   "
          + "  ".join(f"{next((p['name'] for p in names['players'] if p['id'] == pid), pid)} {k}/{n}" for pid, k in sorted(seen.items())))


if __name__ == "__main__":
    main()
