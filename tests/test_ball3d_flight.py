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


def _seen(P, C):
    """Where the rays from C through the places P meet the floor (at a lying ball's height)."""
    return C + (P - C) * ((C[2] - flight.agree.BALL_R) / (C[2] - P[:, 2]))[:, None]


def _kick(n_air=24, n=60):
    """A ball that lies at frame 0, flies n_air frames and rolls on: (times, places)."""
    R, ts = flight.agree.BALL_R, np.arange(n) / 30.0
    T = n_air / 30.0
    P = np.column_stack([3 + 6 * ts, 8 + 1.5 * ts, np.full(n, R)])
    air = ts <= T
    P[air, 2] = R + 9.81 * T / 2 * ts[air] - 0.5 * 9.81 * ts[air] ** 2
    return ts, P


def test_the_arc_is_the_flight_between_two_places():
    ts, P = _kick()
    got = flight.arc(P[3], ts[3], P[24], ts[24], ts[:25])
    assert np.allclose(got, P[:25], atol=1e-9) and abs(flight.top(P[0], ts[0], P[24], ts[24]) - P[:25, 2].max()) < 0.01


def test_the_landing_is_found_where_one_camera_sees_the_ball_come_down():
    ts, P = _kick()
    C = np.array([10.0, -6.0, 5.0])
    F = _seen(P, C)
    end = 9                                                          # the chain ends here, 0.3 s into the flight
    a = np.arange(end - 1, end - 6, -1)
    r = np.arange(end + 1, 60)
    Cr, fr = np.tile(C, (len(r), 1)), np.full(len(r), 1400.0)
    b, cost = flight.landing(ts[end], P[end], ts[a], P[a], ts[r], F[r], Cr, fr)
    assert r[b] == 24 and cost < 0.01
    assert flight.landing(ts[end], P[end], ts[a], P[a] + [0, 0, 0.6], ts[r], F[r], Cr, fr)[0] is None      # the places are not of this flight
    still = np.tile(P[end], (len(r), 1))                             # a ball held at that height: no arc comes down to its rays
    assert flight.landing(ts[end], P[end], ts[a], np.tile(P[end], (5, 1)), ts[r], _seen(still, C), Cr, fr)[0] is None
    b, _ = flight.landing(ts[end], P[end], ts[a], P[a], ts[r[:5]], F[r[:5]], Cr[:5], fr[:5], last=(ts[20], P[20]))
    assert b == 5                                                    # the one camera stops: the flight goes on to the chain's next place


def test_a_bounce_is_an_arc_between_two_floor_contacts_and_a_roll_is_not():
    R, ts = flight.agree.BALL_R, np.arange(40) / 30.0
    C = np.array([10.0, -6.0, 5.0])
    roll = np.column_stack([3 + 5 * ts, 8 + ts, np.full(40, R)])
    hop = roll.copy()
    T = 12 / 30.0
    air = (ts >= ts[5]) & (ts <= ts[17])
    hop[air, 2] = R + 0.5 * 9.81 * (ts[air] - ts[5]) * (ts[17] - ts[air])           # 0.2 m high
    Cr, fr = np.tile(C, (40, 1)), np.full(40, 1400.0)
    assert flight.bounces(ts, _seen(hop, C), Cr, fr, 5, 0.8) == [(5, 17)]
    assert flight.bounces(ts, _seen(roll, C), Cr, fr, 5, 0.8) == []
    assert flight.bounces(ts, _seen(hop, C), Cr, fr, 5, 0.1) == [] and 9.81 * T * T / 8 > 0.8 * 0.1     # higher than the flight before: not its bounce
