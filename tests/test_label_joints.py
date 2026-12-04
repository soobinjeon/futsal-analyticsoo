"""service/label/joints.py: the sample is spread over the groups, and the report counts what a person changed."""
import json

import numpy as np

from service.label import joints


def clip_file(path, n=60):
    rng = np.random.default_rng(0)
    out = {}
    for c in ("cam1", "cam2"):
        h = rng.choice([60, 100, 200], n)
        box = np.column_stack([np.full(n, 100.0), np.full(n, 100.0), np.full(n, 140.0), 100.0 + h])
        vis = np.ones((n, 23), np.int8)
        vis[::2, 15] = 0                                         # every other person has a hidden joint
        look = np.zeros(n, np.uint8)
        look[:10] = 2
        out |= {f"{c}_src": np.zeros(n, np.uint8), f"{c}_frame": np.arange(n, dtype=np.int32), f"{c}_t": np.arange(n) / 10,
                f"{c}_box": box.astype(np.float32), f"{c}_conf": np.ones(n, np.float32), f"{c}_court": np.ones(n, bool),
                f"{c}_xy": np.zeros((n, 2), np.float32), f"{c}_track": np.arange(n, dtype=np.int32) % 5,
                f"{c}_kp": rng.uniform(100, 200, (n, 23, 3)).astype(np.float32), f"{c}_vis": vis,
                f"{c}_pair": np.full(n, -1, np.int32), f"{c}_ray_cm": np.full(n, np.nan, np.float32), f"{c}_look": look,
                f"{c}_mbox": np.zeros((n, 4), np.int32), f"{c}_moff": np.zeros(n + 1, np.int64), f"{c}_mbits": np.zeros(0, np.uint8)}
    out["meta"] = np.array(json.dumps({"match": "m", "window": "0-6", "videos": {"cam1": "a.mp4", "cam2": "b.mp4"},
                                       "joints": [str(i) for i in range(23)]}))
    np.savez_compressed(path, **out)


def test_sample_is_spread_and_fixed(tmp_path):
    clip_file(tmp_path / "m_0-6.npz")
    a = joints.draw_sample(tmp_path, "m", 24, 6, None)
    b = joints.draw_sample(tmp_path, "m", 24, 6, None)
    assert a == b and len(a["items"]) == 30
    passed = [it for it in a["items"] if it["look"] == 0]
    assert len(passed) == 24 and sum(it["look"] != 0 for it in a["items"]) == 6
    groups = {(it["camera"], it["box"][3] - it["box"][1] < 80, 0 in it["vis"]) for it in passed}
    assert len(groups) == 8                                      # both cameras x small / not x hidden joint / none
    assert len({(it["clip"], it["camera"], it["row"]) for it in a["items"]}) == 30


def test_report_counts_changes(tmp_path):
    clip_file(tmp_path / "m_0-6.npz")
    d = joints.draw_sample(tmp_path, "m", 4, 0, None)
    its = d["items"]
    its[0]["verdict"] = "ok"
    its[1]["verdict"] = "fixed"
    its[1]["kp_fixed"] = [[x + (10.0 if j == 15 else 0.0), y] for j, (x, y) in enumerate(its[1]["kp"])]
    its[1]["vis_fixed"] = its[1]["vis"]
    its[2]["verdict"] = "unsure"
    text = joints.report(d)
    assert "2 people checked (1 unsure, 1 to do)" in text and "nothing changed 0.500" in text
    assert "발목 0.250" in text and "on the list: nothing checked yet" in text
