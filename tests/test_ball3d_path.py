"""research/ball3d/path.py: the chain's place joined with one camera's followed ball."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "ball3d"))
_other = sys.modules.pop("game", None)                   # research/inview has a game.py too: path needs ball3d's
import path  # noqa: E402

sys.modules.pop("game", None)
if _other is not None:
    sys.modules["game"] = _other


class Cam:
    """A camera 4 m up at the origin whose 'pixels' are floor points already."""
    C, f = np.array([0.0, 0.0, 4.0]), 1000.0

    def floor(self, uv, t):
        return np.asarray(uv, float).reshape(-1, 2)


def test_one_camera_puts_the_ball_on_its_ray_at_a_lying_balls_height():
    far = np.linalg.norm(np.array([10.0, 0.0, 0.0]) - Cam.C)
    w = Cam.f * 2 * path.agree.BALL_R / far                          # as wide as a ball at the floor point (10, 0)
    B = np.array([[10 - w / 2, -w / 2, 10 + w / 2, w / 2, 0.8], [10 - w, -w, 10 + w, w, 0.8]])
    floor, size, wide = path.alone(Cam(), B, np.array([0.0, 0.0]))
    assert abs(floor[0, 2] - path.agree.BALL_R) < 1e-9 and 9.7 < floor[0, 0] < 10.0 and abs(floor[0, 1]) < 1e-9
    assert np.allclose(np.cross(floor[0] - Cam.C, np.array([10.0, 0.0, 0.0]) - Cam.C), 0, atol=1e-9)      # on the ray
    assert np.linalg.norm(size[0] - floor[0]) < 0.3 and 0.95 < wide[0] < 1.05
    assert abs(size[1, 2] - 2.0) < 0.05 and wide[1] > 1.9            # twice as wide: half as far, halfway up the ray


def test_frames_of_one_camera_next_to_a_flying_end_of_the_chain_get_no_place():
    t2 = np.arange(300) / 30.0
    frames = np.r_[0:60, 200:240]
    xyz = np.zeros((len(frames), 3))
    xyz[:, 0], xyz[:, 2] = frames * 0.1, 0.11
    xyz[50:60, 2] = np.linspace(0.3, 1.5, 10)                        # the first stretch ends with the ball going up
    chain = {"frame": frames, "xyz": xyz}
    after = np.arange(60, 120)                                       # cam2 goes on alone for 2 s
    before = np.arange(170, 200)                                     # cam1 alone before the second stretch, on the floor
    place = lambda k: np.c_[k * 0.1, np.zeros(len(k)), np.full(len(k), 0.105)]
    one = {"cam2": (t2[after], place(after), np.zeros(len(after), bool)),
           "cam1": (t2[before] + 0.02, place(before), np.zeros(len(before), bool))}
    P = path.joined(t2, chain, one, 0.02)
    assert (P["how"][frames] == 0).all() and (P["how"][120:170] == -1).all()
    assert (P["how"][60:88] == 4).all() and np.isnan(P["xyz"][60:88]).all()          # within a second of the flying end
    assert (P["how"][91:120] == 2).all() and np.isfinite(P["xyz"][91:120]).all()
    assert (P["how"][before] == 1).all() and np.allclose(P["xyz"][before, 0], before * 0.1)
    assert list(path.gaps(P["how"] >= 0, 30.0).round(2)) == [round(50 / 30, 2), 2.0]


def _boxes(uv, conf=0.8, size=10.0):
    return np.array([[u - size / 2, v - size / 2, u + size / 2, v + size / 2, conf] for u, v in uv]).reshape(-1, 5)


def test_candidates_of_one_camera_are_joined_into_tracklets_on_their_own():
    times = np.arange(60) / 30.0
    boxes = [_boxes([(100 + 6 * i, 300), (900, 500 - 5 * i)]) for i in range(60)]        # two things that move, far apart
    for i in range(20, 40):
        boxes[i] = boxes[i][:1]                                      # the second is not found for 0.67 s: two tracklets
    boxes[10] = np.concatenate([boxes[10], _boxes([(500, 100)], conf=0.9)])              # seen once: no tracklet
    T = path.tracklets(times, path.moving(times, boxes, set()))
    assert sorted(len(r) for r, _ in T) == [20, 20, 60]
    r, B = max(T, key=lambda x: len(x[0]))
    assert list(r) == list(range(60)) and np.allclose(path.agree.centre(B[:, :4])[:, 1], 300)


def test_tracklets_that_lie_still_or_are_weak_are_dropped():
    times = np.arange(60) / 30.0
    still = [_boxes([(400, 400)]) for _ in range(60)]
    weak = [_boxes([(100 + 6 * i, 300)], conf=0.35) for i in range(60)]
    assert path.tracklets(times, still) == [] and path.tracklets(times, weak) == []


def test_a_tracklet_gives_a_place_only_where_nothing_better_has_one():
    t2 = np.arange(90) / 30.0
    frames = np.arange(0, 30)
    chain = {"frame": frames, "xyz": np.column_stack([frames * 0.1, np.zeros(30), np.full(30, 0.11)])}
    place = lambda k: np.column_stack([k * 0.1, np.ones(len(k)), np.full(len(k), 0.105)])  # noqa: E731
    one = {"cam1": (np.zeros(0), np.zeros((0, 3)), np.zeros(0, bool)), "cam2": (t2[30:40], place(np.arange(30, 40)), np.zeros(10, bool))}
    more = {"cam1": (np.zeros(0), np.zeros((0, 3)), np.zeros(0, bool)), "cam2": (t2[20:70], place(np.arange(20, 70)) + [0, 1, 0], np.zeros(50, bool))}
    P = path.joined(t2, chain, one, 0.0, more)
    assert (P["how"][:30] == 0).all() and (P["how"][30:40] == 2).all() and (P["how"][40:70] == 6).all() and (P["how"][70:] == -1).all()
    assert np.allclose(P["xyz"][25, 1], 0) and np.allclose(P["xyz"][35, 1], 1) and np.allclose(P["xyz"][50, 1], 2)
    assert (path.joined(t2, chain, one, 0.0)["how"][40:] == -1).all()


def test_frames_between_a_flying_end_of_the_chain_and_the_landing_are_put_on_the_arc():
    R, n = path.agree.BALL_R, 90
    t2 = np.arange(n) / 30.0
    P = np.column_stack([3 + 6 * t2, 8 + 1.5 * t2, np.full(n, R)])
    air = (t2 >= t2[20]) & (t2 <= t2[44])                            # kicked at frame 20, down at frame 44
    P[air, 2] = R + 0.5 * 9.81 * (t2[air] - t2[20]) * (t2[44] - t2[air])
    C = np.array([10.0, -6.0, 5.0])
    frames = np.arange(30)                                           # both cameras see it until 0.3 s into the flight
    chain = {"frame": frames, "xyz": P[frames]}
    alone = np.arange(30, n)
    seen = C + (P[alone] - C) * ((C[2] - R) / (C[2] - P[alone, 2]))[:, None]
    one = {"cam1": (np.zeros(0), np.zeros((0, 3)), np.zeros(0, bool)), "cam2": (t2[alone], seen, np.zeros(len(alone), bool))}
    cams = {"cam1": (C, 1400.0), "cam2": (C, 1400.0)}
    got = path.joined(t2, chain, one, 0.0, cams=cams)
    assert (got["how"][30:44] == 7).all() and np.allclose(got["xyz"][30:44], P[30:44], atol=1e-6)
    assert (got["how"][44:] == 2).all() and np.allclose(got["xyz"][44:], P[44:], atol=1e-6)
    assert got["arcs"]["landed"] == 1
    flat = path.joined(t2, chain, one, 0.0)                          # without the flights: no place for a second
    assert (flat["how"][30:60] == 4).all() and (flat["how"][60:] == 2).all()


def test_an_island_is_taken_out_and_what_it_cut_off_stays():
    t = np.arange(300) / 30.0
    X = np.column_stack([5 + 0.1 * np.arange(300), np.full(300, 10.0), np.full(300, 0.11)])       # a ball rolling at 3 m/s
    X[100:106, :2] = [35.0, 2.0]                                     # six frames at another ball, 20 m away
    X[200:290, 1] += 12.0                                            # three seconds somewhere else: under ISLAND_S
    got = path.islands(t, X)
    assert got[100:106].all() and got[200:290].all() and got.sum() == 96
    X[200:, 1] = 22.0                                                # the path does not come back: not an island
    got = path.islands(t, X)
    assert got[100:106].all() and got.sum() == 6
    assert (path.outside(np.array([[5.0, 5.0], [-2.0, 5.0], [41.0, 23.5]])) == [0.0, 2.0, 3.5]).all()


def test_a_ground_truth_picture_is_scored_with_the_box_of_the_camera_the_place_is_from():
    """cam2's frames at 0, 0.1, ..., cam1 0.02 s later. Frame 1: both cameras (each picture its own box); frame 2:
    followed in cam2 alone (cam1 has a tracklet's box there too: it is not what placed the ball, so it does not
    count); frame 3: cam1 flying; frame 4: an island; a picture between two frames belongs to none."""
    t2 = np.arange(6) * 0.1
    times = {"cam1": np.r_[t2 + 0.02, 0.35 + 0.02], "cam2": t2}
    how = np.array([-1, 0, 2, 3, 9, -1])
    own = np.full((2, 6, 5), np.nan)
    for k in range(1, 5):
        own[0, k], own[1, k] = (10 * k, 0, 10 * k + 8, 8, 0.9), (20 * k, 0, 20 * k + 8, 8, 0.8)
    at = {"cam1_f1": 1, "cam2_f1": 1, "cam1_f2": 2, "cam2_f2": 2, "cam1_f3": 3, "cam2_f3": 3, "cam1_f4": 4, "cam1_f9": 6, "cam2_f0": 0}
    by = path.gt_boxes(at, times, t2, 0.02, how, own)
    assert by["both cameras"] == {"cam1_f1": [(10, 0, 18, 8, 0.9)], "cam2_f1": [(20, 0, 28, 8, 0.8)]}
    assert by["followed in one camera"] == {"cam2_f2": [(40, 0, 48, 8, 0.8)]}
    assert by["flying, no place"] == {"cam1_f3": [(30, 0, 38, 8, 0.9)]}
    assert not by["a tracklet of one camera"] and not by["on an arc"]


def test_a_false_box_of_a_pair_is_the_hidden_ball_where_the_other_pictures_truth_has_the_ball_there():
    """cam2's frames at 0, 0.1, ...; a pair in frames 1, 2, 3 and a ball followed in cam2 alone in frame 4. f1: cam1's
    truth has no ball, cam2's ball is on the pair's box there: hidden in cam1. f2: cam1's truth has no ball and cam2's
    ball is somewhere else: just false. f3: both pictures have their ball. f4: not a pair."""
    t2 = np.arange(6) * 0.1
    times = {"cam1": t2 + 0.02, "cam2": t2}
    how = np.array([-1, 0, 0, 0, 2, -1])
    own = np.full((2, 6, 5), np.nan)
    own[0, 1:5], own[1, 1:5] = (10, 10, 20, 20, 0.5), (50, 50, 60, 60, 0.9)
    at = {f"cam{c}_f{k}_t{k}.jpg": k for c in (1, 2) for k in (1, 2, 3, 4)}
    gt = {"cam2_f1_t1.jpg": (50, 50, 60, 60), "cam2_f2_t2.jpg": (200, 200, 210, 210),
          "cam1_f3_t3.jpg": (10, 10, 20, 20), "cam2_f3_t3.jpg": (50, 50, 60, 60), "cam2_f4_t4.jpg": (50, 50, 60, 60)}
    none, there = path.hidden(at, times, t2, 0.02, how, own, gt, {})
    assert none == ["cam1_f1_t1.jpg", "cam1_f2_t2.jpg"] and there == ["cam1_f1_t1.jpg"]


def test_a_gap_of_a_few_frames_is_filled_straight_between_and_a_longer_one_is_not():
    """30 frames a second, the ball rolls along x at 3 m/s. Three frames without a place (0.13 s from place to
    place) are filled on the line; twelve (0.43 s) are not; and a short gap whose ends no ball joins (20 m in
    0.1 s) stays empty."""
    t = np.arange(60) / 30.0
    X = np.stack([3.0 * t, np.full(60, 5.0), np.full(60, 0.1)], axis=1)
    true = X.copy()
    X[10:13], X[30:42] = np.nan, np.nan
    fill, out = path.between(t, X)
    assert fill[10:13].all() and fill.sum() == 3
    assert np.allclose(out[10:13], true[10:13]) and np.isnan(out[30:42]).all()
    X[50:] += (20.0, 0.0, 0.0)                                      # another thing, far away
    X[48:50] = np.nan
    fill, out = path.between(t, X)
    assert not fill[48:50].any() and np.isnan(out[48:50]).all()
