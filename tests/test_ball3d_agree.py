"""research/ball3d/agree.py: rays of one ball meet, one chain through the frames, how boxes are counted."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "ball3d"))
import agree  # noqa: E402

C1, C2 = np.array([-1.0, 21.0, 2.6]), np.array([40.5, -3.0, 2.6])


def floor(C, X):
    """Where the camera at C sees the point X on the floor plane."""
    X = np.asarray(X, float)
    return C[:2] + (X[:2] - C[:2]) * C[2] / (C[2] - X[2])


def test_pairs_are_the_candidates_whose_rays_meet_at_a_ball():
    ball, shoe, leaf = np.array([20.0, 10.0, 1.2]), np.array([12.0, 6.0, 0.1]), np.array([30.0, 4.0, 0.0])
    p1 = np.array([floor(C1, ball), floor(C1, shoe)])                      # cam1 sees the ball and a shoe
    p2 = np.array([floor(C2, leaf), floor(C2, ball)])                      # cam2 sees a leaf and the ball
    i, j, X, miss = agree.pairs(p1, p2, C1, C2, 0.5)
    assert i.tolist() == [0] and j.tolist() == [1]
    assert np.allclose(X[0], ball, atol=1e-6) and miss[0] < 1e-6
    assert len(agree.pairs(p1[:0], p2, C1, C2, 0.5)[0]) == 0
    under = np.array([floor(C1, [20.0, 10.0, 12.0])]), np.array([floor(C2, [20.0, 10.0, 12.0])])
    assert len(agree.pairs(*under, C1, C2, 0.5)[0]) == 0                   # too high to be a ball


def test_ball_px_falls_with_the_distance():
    near, far = agree.ball_px(C1, 1400.0, np.array([5.0, 18.0, 0.1])), agree.ball_px(C1, 1400.0, np.array([35.0, 2.0, 0.1]))
    assert 30 < near < 60 and 6 < far < 10


def test_follow_takes_the_ball_and_not_a_few_weak_pairs_elsewhere():
    frames = []
    for k in range(60):
        items = []
        if not 20 <= k < 26:                                                # the ball rolls at 6 m/s, hidden for 6 frames
            items.append((np.array([5.0 + 0.2 * k, 10.0, 0.1]), 0.6, "ball"))
        if 30 <= k < 33:                                                    # a white shoe both cameras take for a ball
            items.append((np.array([30.0, 3.0, 0.1]), 0.2, "shoe"))
        if k == 40:
            items.append((np.array([5.0, 2.0, 0.1]), 0.9, "blip"))          # one sure pair far from the ball: no chain of its own
        frames.append(items)
    chain = agree.follow(frames, 30.0)
    assert [frames[k][i][2] for k, i, _ in chain] == ["ball"] * 54
    assert sum(not link for _, _, link in chain) == 1                       # one stretch: the gap is bridged


def test_follow_starts_again_after_a_long_absence():
    frames = [[(np.array([5.0 + 0.2 * k, 10.0, 0.1]), 0.6, "a")] if k < 20 else [] for k in range(100)]
    frames += [[(np.array([30.0, 4.0, 0.1]), 0.6, "b")] for _ in range(20)]
    chain = agree.follow(frames, 30.0)
    assert len(chain) == 40 and [link for _, _, link in chain].count(False) == 2
    assert agree.follow([[] for _ in range(5)], 30.0) == []


def test_a_ball_lying_off_the_court_is_a_spare_one():
    frames = [[(np.array([42.1, 5.2, 0.1]), 0.5, None), (np.array([10.0 + 0.1 * k, 8.0, 0.1]), 0.5, None)] for k in range(150)]
    frames += [[(np.array([20.0, 21.5, 0.1]), 0.5, None)] for _ in range(30)]       # off the court, but only for a second
    places = agree.lying_places(frames, 30.0)
    assert len(places) == 1 and np.linalg.norm(places[0] - [42.1, 5.2]) < 0.5


def test_tally_counts_a_box_from_the_3d_place_apart_where_the_camera_has_no_ball():
    files = ["cam1_f00000_t000.000.jpg", "cam1_f00015_t000.500.jpg", "cam2_f00000_t000.000.jpg", "cam2_f00015_t000.500.jpg"]
    gt = {files[0]: (100, 100, 120, 120), files[2]: (500, 300, 516, 316)}
    pred = {files[0]: [(101, 101, 121, 121, 0.8), (700, 700, 720, 720, 0.3)],        # the ball and one false box
            files[1]: [(300, 300, 320, 320, 0.0)],                                    # put there from 3D, no ball in the truth: unseen
            files[2]: [(900, 300, 916, 316, 0.0)],                                    # put there from 3D, the ball is elsewhere: false
            files[3]: [(50, 50, 70, 70, 0.4)]}                                        # a detection where there is no ball: false
    t = agree.tally(pred, files, gt, {})
    assert (t["all"]["hit"], t["all"]["false"], t["all"]["unseen"], t["all"]["gt"]) == (1, 3, 1, 2)
    assert t["cam1"]["p"] == 0.5 and t["cam2"]["r"] == 0.0
