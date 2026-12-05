"""research/ball3d/flight.py: a parabola under gravity through places from both cameras and one camera's rays."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "ball3d"))
_other = sys.modules.pop("game", None)                   # research/inview has a game.py too: flight needs ball3d's
import flight  # noqa: E402

sys.modules.pop("game", None)
if _other is not None:
    sys.modules["game"] = _other

C, F = np.array([0.0, -10.0, 5.0]), 1000.0
TS = np.arange(20) / 30.0
START = np.array([10.0, 5.0, 0.4, 6.0, -2.0, 3.0])       # a ball kicked up at 3 m/s


def _rays(P):
    d = P - C
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def test_a_free_fit_finds_gravity_in_a_flight_and_none_in_a_carried_ball():
    sol, rms = flight.free_fit(TS, flight.parabola(START, TS))
    assert abs(sol[2, 2] + 9.81) < 1e-6 and rms < 1e-9
    carried = np.column_stack([10 + 2 * TS, np.full(20, 5.0), np.full(20, 1.0)])
    assert abs(flight.free_fit(TS, carried)[0][2, 2]) < 1e-6


def test_stretches_off_the_floor_end_where_a_frame_is_missing():
    frames = np.array([0, 1, 2, 3, 5, 6, 7, 8])
    high = np.array([1, 1, 1, 0, 1, 1, 1, 1], bool)
    assert flight.runs(high, frames) == [(0, 3), (4, 8)]
    assert flight.runs(np.ones(8, bool), frames) == [(0, 4), (4, 8)]


def test_the_fit_goes_through_exact_anchors_and_rays():
    P = flight.parabola(START, TS)
    d = _rays(P)
    for anchor, ray, _ in flight.cases(len(TS)).values():
        sol = flight.fit(TS, [(i, P[i]) for i in anchor], [(i, d[i]) for i in ray], C, F)
        assert np.allclose(sol, START, atol=1e-5)


def test_anchors_at_both_ends_hold_the_flight_where_a_ray_is_a_little_off():
    P = flight.parabola(START, TS)
    d = _rays(P + [0.0, 0.0, 0.05])                                  # the camera sees the ball 5 cm too high
    n = len(TS)
    ends, mid = [0, 1, 2, n - 3, n - 2, n - 1], range(3, n - 3)
    sol = flight.fit(TS, [(i, P[i]) for i in ends], [(i, d[i]) for i in mid], C, F)
    assert np.linalg.norm(flight.parabola(sol, TS) - P, axis=1).max() < 0.1
    alone = flight.fit(TS, [], [(i, d[i]) for i in range(n)], C, F)  # with the rays only, the same 5 cm moves it more
    assert np.linalg.norm(flight.parabola(alone, TS) - P, axis=1).max() > np.linalg.norm(flight.parabola(sol, TS) - P, axis=1).max()
