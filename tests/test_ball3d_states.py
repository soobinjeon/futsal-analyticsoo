"""research/ball3d/states.py: what the ball is doing in every frame, and who touches it."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "ball3d"))
import states  # noqa: E402


def test_the_state_of_a_frame_is_the_first_that_holds():
    nan = np.nan
    xyz = np.array([[nan, nan, nan], [nan, nan, nan], [5, 5, 1.2], [41, 5, 0.1], [41, 5, 0.9], [5, 5, 0.1], [5, 5, 0.1], [5, 5, 0.1], [40.2, 5, 0.1]])
    flying = np.array([0, 1, 0, 0, 0, 0, 0, 0, 0], bool)
    near = np.array([9, 9, 0.2, 0.2, 9, 0.8, 3.0, 3.0, 3.0])
    v = np.array([nan, nan, 5, 5, 5, 0.0, 4.0, nan, 4.0])
    got = [states.STATES[i] for i in states.state(xyz, flying, near, v)]
    assert got == ["unseen", "air", "air", "out", "air", "player", "rolling", "lying", "rolling"]
    assert np.allclose(states.outside(np.array([[5.0, 5.0], [-3.0, 24.0], [41.0, 5.0]])), [0, 5, 1])
    assert states.stretches(np.array([0, 1, 1, 0, 1], bool)).tolist() == [[1, 3], [4, 5]]


def _roll(n=90, kick=45, v0=(4.0, 0.0), v1=(0.0, 6.0)):
    t = np.arange(n) / 30.0
    xy = np.array([5.0, 5.0]) + np.outer(np.minimum(t, t[kick]), v0) + np.outer(np.maximum(t - t[kick], 0), v1)
    return t, xy


def test_a_kink_is_where_the_balls_way_changes_and_only_there():
    t, xy = _roll()
    (k, dv, a, b), = states.kinks(t, xy)
    assert abs(k - 45) <= 1 and abs(dv - np.hypot(4, 6)) < 0.5 and np.allclose(a, [4, 0], atol=0.3) and np.allclose(b, [0, 6], atol=0.3)
    assert states.kinks(*_roll(v1=(4.0, 0.0))) == []                     # straight on: no kink
    assert states.kinks(*_roll(v1=(5.5, 0.0))) == []                     # a change below DV
    xy[40:44] = np.nan                                                   # some frames before the kick not seen: still found
    assert len(states.kinks(t, xy)) == 1
    xy[30:44] = np.nan                                                   # too few placed frames before it
    assert states.kinks(t, xy) == []
    rng = np.random.default_rng(0)
    t, xy = _roll(v1=(4.0, 0.0))
    assert states.kinks(t, xy + rng.normal(0, 0.3, xy.shape)) == []      # places that jump about are no line: no kink


def test_a_touch_needs_a_player_in_reach_and_spells_join_one_players_touches():
    P = np.full((100, 2, 2), np.nan)                                     # 10 frames a second, two players
    P[:, 0] = [10.0, 10.0]
    P[:, 1] = np.column_stack([20.0 - np.arange(100) * 0.5, np.full(100, 5.0)])      # runs at 5 m/s towards x = 0
    assert states.touched(P, 10.0, 2.0, np.array([10.5, 10.0])) == (0, 0.5)
    who, near = states.touched(P, 10.0, 2.0, np.array([8.0, 5.0]))       # 2 m away now, 1 m away 0.2 s later
    assert who == 1 and abs(near - 2.0) < 1e-9
    assert states.touched(P, 10.0, 2.0, np.array([30.0, 15.0]))[0] == -1
    t = np.array([1.0, 2.0, 2.5, 4.0, 9.0, 9.5, 12.0])
    who = np.array([3, 3, -1, 3, 3, 7, 3])
    runs, moves = states.spells(t, who)
    assert runs == [(3, 0, 3, 3), (3, 4, 4, 1), (7, 5, 5, 1), (3, 6, 6, 1)]      # 5 s without a touch: a new spell
    assert moves == [(1, 2), (2, 3)]


def test_short_stretches_go_to_the_longer_neighbour_the_shortest_first():
    """30 frames a second, stretches under 0.3 s (9 frames) go: two frames of another state inside a long one
    vanish; a short one between two different states goes to the longer; short ones in a row go one by one (the
    shortest first), so what was one state around them is one stretch again; stretches long enough stay."""
    def run(*parts):
        s = np.concatenate([np.full(n, v) for v, n in parts])
        return states.settle(s, np.arange(len(s)) / 30.0).tolist()

    assert run((0, 10), (1, 2), (0, 10)) == [0] * 22
    assert run((0, 30), (1, 3), (2, 12)) == [0] * 33 + [2] * 12
    assert run((0, 20), (1, 4), (2, 5), (1, 4), (0, 20)) == [0] * 53
    assert run((0, 12), (1, 10), (2, 12)) == [0] * 12 + [1] * 10 + [2] * 12
    assert run((3, 4)) == [3] * 4                                  # one stretch stays, however short
    assert run((0, 5), (1, 3)) == [0] * 8
