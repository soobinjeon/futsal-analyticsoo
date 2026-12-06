"""research/ball3d/lost.py: what the ball was doing where the path loses it, and who was there."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "ball3d"))
import lost  # noqa: E402


def test_the_nearest_player_is_found_at_the_balls_moment(tmp_path):
    tracks = {"fps": 10.0, "players": [{"x": [1.0, 2.0, 3.0], "y": [5.0, 5.0, 5.0]}, {"x": [None, 30.0, 30.0], "y": [None, 9.0, 9.0]}]}
    (tmp_path / "tracks.json").write_text(json.dumps(tracks))
    P, fps = lost.people(str(tmp_path / "tracks.json"))
    assert P.shape == (3, 2, 2) and fps == 10.0 and np.isnan(P[0, 1]).all()
    d, who = lost.nearest(P, fps, np.array([0.0, 0.1, 0.2]), np.array([[1.0, 6.0], [29.0, 9.0], [3.0, 5.0]]))
    assert np.allclose(d, [1.0, 1.0, 0.0]) and list(who) == [0, 1, 0]


def test_what_the_ball_was_doing_is_the_first_that_holds():
    assert lost.kind(z=0.8, flying=0.0, speed=9.0, player=0.5, edge=5.0) == "in the air"
    assert lost.kind(z=0.1, flying=0.5, speed=1.0, player=9.0, edge=5.0) == "in the air"
    assert lost.kind(z=0.1, flying=0.0, speed=9.0, player=0.5, edge=5.0) == "fast"
    assert lost.kind(z=0.1, flying=0.0, speed=2.0, player=0.5, edge=0.2) == "at a player"
    assert lost.kind(z=0.1, flying=0.0, speed=2.0, player=4.0, edge=0.2) == "at the lines"
    assert lost.kind(z=0.1, flying=0.0, speed=0.2, player=4.0, edge=5.0) == "lying"
    assert lost.kind(z=0.1, flying=0.0, speed=np.nan, player=4.0, edge=5.0) == "other"
