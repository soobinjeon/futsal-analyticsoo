"""research/inview/game.py: the people that are kept and their paths, from a table of boxes."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in ("research/bev_review", "research/inview"):
    sys.path.insert(0, str(ROOT / p))
import feet  # noqa: E402
import game  # noqa: E402

C = {"cam1": np.array([-1.0, -2.0, 2.6]), "cam2": np.array([42.0, 20.0, 2.6])}


def _floor(Cc, X):
    """Where the ray from Cc through the 3D points X comes down on the floor."""
    return Cc[:2] + (X[..., :2] - Cc[:2]) * (Cc[2] / (Cc[2] - X[..., 2]))[..., None]


def _table(people: dict, K: int) -> dict:
    """people: {number: (K, 2) place per grid frame, NaN where not seen}. Both cameras see everybody; the box bottom
    is the place itself, the foot joints stand 0.1 m to either side of it, 0.05 m above the floor."""
    tab = {}
    for c, Cc in C.items():
        rows = [(q, k, xy[k]) for q, xy in people.items() for k in range(K) if np.isfinite(xy[k]).all()]
        place = np.array([r[2] for r in rows])
        X = np.zeros((len(rows), 12, 3))
        X[:, :6] = np.concatenate([place, np.full((len(rows), 1), 0.9)], 1)[:, None]
        for j, dx in zip((feet.LEFT, feet.RIGHT), (-0.1, 0.1)):
            X[:, j] = np.concatenate([place + [dx, 0], np.full((len(rows), 1), 0.05)], 1)[:, None]
        away = place - Cc[:2]
        away /= np.linalg.norm(away, axis=1, keepdims=True)
        tab.update({c + "_person": np.array([r[0] for r in rows]), c + "_k": np.array([r[1] for r in rows]),
                    c + "_t": np.array([r[1] / 10 for r in rows]), c + "_conf": np.ones(len(rows), np.float32),
                    c + "_court": np.ones(len(rows), bool), c + "_xy": place.astype(np.float32), c + "_floor": _floor(Cc, X).astype(np.float32),
                    c + "_step": (away * 0.03).astype(np.float32), c + "_kp": np.ones((len(rows), 12, 3), np.float32),
                    c + "_vis": np.ones((len(rows), 12), np.int8), c + "_C": Cc})
    return tab


def _walk(K, start, speed):
    return np.asarray(start, float) + np.arange(K)[:, None] * np.asarray(speed, float) * 0.1


def test_people_inside_the_lines_long_enough_are_kept():
    K = 300
    player, short, bystander = _walk(K, (10, 5), (0.5, 0.2)), _walk(K, (20, 10), (0.2, 0)), _walk(K, (15, -0.7), (0.1, 0))
    short[100:] = np.nan                                               # 10 s only
    tab = _table({3: player, 8: short, 11: bystander}, K)
    assert game.lasting(tab, 20) == [3]
    assert game.lasting(tab, 5) == [3, 8]


def test_the_path_follows_the_person_and_bridges_only_short_gaps():
    K = 600
    true = _walk(K, (10, 5), (0.5, 0.2))
    seen = true.copy()
    seen[100:115] = np.nan                                             # 1.5 s hidden: bridged
    seen[300:340] = np.nan                                             # 4 s hidden: left open
    top, xy, fitted = game.paths(_table({3: seen, 5: _walk(K, (30, 15), (-0.3, -0.1))}, K), 20)
    assert top == [3, 5] and xy.shape == (2, K, 2)
    assert np.isfinite(xy[0, 100:115]).all() and np.isnan(xy[0, 300:340]).all() and np.isfinite(xy[0, 340:]).all()
    assert np.nanmax(np.linalg.norm(xy[0] - true, axis=1)) < 0.05
    assert fitted["box_moved_m_px"] == {"cam1": (0.0, 0.0), "cam2": (0.0, 0.0)} and fitted["both_cameras"] == 1.0


def test_tracks_file_has_one_row_per_person_and_no_team():
    K = 300
    top, xy, _ = game.paths(_table({3: _walk(K, (10, 5), (0.5, 0.2)), 5: _walk(K, (30, 15), (-0.3, -0.1))}, K), 20)
    d = game.trackset(top, xy, start=120.0).to_json()
    assert d["n_frames"] == K and d["fps"] == 10.0 and d["start"] == 120.0 and d["court"] == {"length": 40.0, "width": 20.0}
    assert [(p["id"], p["team"]) for p in d["players"]] == [(3, "?"), (5, "?")]
    assert abs(d["players"][0]["stats"]["distance_m"] - 0.1 * (K - 1) * np.hypot(0.5, 0.2)) < 0.3


def test_a_cut_keeps_the_clock():
    K = 300
    top, xy, _ = game.paths(_table({3: _walk(K, (10, 5), (0.5, 0.2))}, K), 20)
    part = game.cut(game.trackset(top, xy, start=120.0), 125.0, 130.0)
    assert part.n_frames == 50 and part.start == 125.0
    assert np.allclose(part.players[0].xy, xy[0, 50:100], equal_nan=True)
    assert game.cut(game.trackset(top, xy, start=120.0), 100.0, 121.0).start == 120.0      # before the stretch: from its start
