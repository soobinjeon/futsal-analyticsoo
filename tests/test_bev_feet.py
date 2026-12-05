"""research/bev_review/feet.py: the standing point from two cameras' foot rays, one camera's point, the filter."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "bev_review"))
import feet  # noqa: E402

C1, C2 = np.array([-1.0, -2.0, 2.6]), np.array([42.0, 20.0, 2.6])


def _floor(C, X):
    """Where the ray from C through the 3D points X comes down on the floor."""
    X = np.asarray(X, float)
    return C[:2] + (X[..., :2] - C[:2]) * (C[2] / (C[2] - X[..., 2]))[..., None]


def _legs(left, right):
    """(12, 3) points of LEGS: the three points of each foot at the given places, the rest above them."""
    X = np.zeros((12, 3))
    X[feet.LEFT], X[feet.RIGHT] = left, right
    X[:6] = [(left[0] + right[0]) / 2, (left[1] + right[1]) / 2, 0.9]
    return X


def test_standing_point_is_midway_between_the_feet_where_the_rays_meet():
    X = _legs((20.0, 10.0, 0.05), (20.4, 10.2, 0.30))                    # the right foot in the air
    ok = np.ones(12, bool)
    p = feet.standing(C1, _floor(C1, X), ok, C2, _floor(C2, X), ok)
    assert np.allclose(p, [20.2, 10.1, 0.175], atol=1e-6)


def test_no_standing_point_when_a_foot_is_hidden_in_one_camera_or_the_rays_do_not_meet():
    X = _legs((20.0, 10.0, 0.05), (20.4, 10.2, 0.05))
    ok, hidden = np.ones(12, bool), np.ones(12, bool)
    hidden[feet.RIGHT] = False
    assert np.isnan(feet.standing(C1, _floor(C1, X), ok, C2, _floor(C2, X), hidden)).all()
    off = _floor(C2, X) + [3.0, -6.0]                                    # the other camera points at somebody else
    assert np.isnan(feet.standing(C1, _floor(C1, X), ok, C2, off, ok)).all()


def test_foot_joints_cut_at_their_height_give_the_feet_and_a_lifted_foot_lands_behind():
    X = _legs((20.0, 10.0, 0.05), (20.4, 10.2, 0.05))
    ok = np.ones(12, bool)
    assert np.allclose(feet.foot_point(C1, _floor(C1, X), ok, 0.05), [20.2, 10.1], atol=1e-6)
    X[feet.RIGHT, 2] = 0.30
    p = feet.foot_point(C1, _floor(C1, X), ok, 0.05)
    along, across = feet.split(C1, p, np.array([20.2, 10.1]))
    assert along > 1.0 and abs(across) < 0.02                            # a metre farther from the camera, the same bearing


def test_no_foot_point_without_a_foot_joint():
    X = _legs((20.0, 10.0, 0.05), (20.4, 10.2, 0.05))
    assert np.isnan(feet.foot_point(C1, _floor(C1, X), np.zeros(12, bool), 0.05)).all()


def test_a_ray_above_the_horizon_does_not_count():
    box = np.array([20.0, 10.0])
    floor = np.tile(box, (12, 1))
    floor[3] = C1[:2] - (box - C1[:2])                                   # comes down behind the camera
    ok = feet.seen(np.ones(12, int), np.ones((12, 3)), floor, C1, box)
    assert not ok[3] and ok.sum() == 11
    assert not feet.seen(np.zeros(12, int), np.ones((12, 3)), floor, C1, box).any()      # hidden joints


def test_along_from_one_point_and_bearing_from_another():
    u = np.array([3.0, 4.0]) / 5
    v = np.array([-u[1], u[0]])
    a, b = C1[:2] + 20 * u + 0.5 * v, C1[:2] + 23 * u
    assert np.allclose(feet.along_across(C1, a, b), C1[:2] + 20 * u)
    assert np.allclose(feet.along_across(C1, a, np.full(2, np.nan)), a)  # no feet: the point as it is


def test_shift_of_the_box_bottom_is_found_again_in_metres_and_px():
    rng = np.random.default_rng(0)
    ref = rng.uniform((5, 2), (35, 18), (2000, 2))
    u = (ref - C1[:2]) / np.linalg.norm(ref - C1[:2], axis=1, keepdims=True)
    step = u * (np.linalg.norm(ref - C1[:2], axis=1, keepdims=True) ** 2 / (2.6 * 1600))      # 1 px up: away from the camera
    box = ref - 0.2 * u - 3.0 * step + rng.normal(0, 0.02, (2000, 2))    # the nearer foot, and a far side that is off
    assert feet.fit_shift(C1, box, step, ref) == (0.2, 3.0)
    assert np.abs(feet.away(C1, box, 0.2, 3.0, step) - ref).max() < 0.1
    assert feet.fit_px_only(C1, box, step, ref) > 3.5                    # px alone has to make up for the metres


def test_filter_follows_the_path_and_ignores_a_jump():
    rng = np.random.default_rng(1)
    K = 200
    truth = np.stack([10 + 0.3 * np.arange(K) * feet.DT * 10, np.full(K, 8.0)], 1)          # 3 m/s along x
    u = (truth - C1[:2]) / np.linalg.norm(truth - C1[:2], axis=1, keepdims=True)
    v = np.stack([-u[:, 1], u[:, 0]], 1)
    obs = truth + u * rng.normal(0, 0.3, (K, 1)) + v * rng.normal(0, 0.03, (K, 1))
    obs[100:104] += u[100:104] * 6.0                                     # the box bottom at the waist for 0.4 s
    obs[:5], obs[150:160] = np.nan, np.nan
    R = feet.noise(C1, obs, np.full(K, 0.18), np.ones(K, bool))
    p = feet.smooth(obs[:, None], R[:, None])
    assert np.isnan(p[:5]).all() and np.isfinite(p[5:]).all()            # nothing before the first point, the hole is bridged
    e = np.linalg.norm(p[5:] - truth[5:], axis=1)
    assert np.median(e) < 0.1 and e.max() < 0.6
    assert np.linalg.norm(np.diff(p[5:], axis=0), axis=1).max() < 0.6    # no step of over 6 m/s
    assert np.nanmedian(np.linalg.norm(obs - truth, axis=1)) > 2 * np.median(e)


def test_two_cameras_in_one_filter_take_the_finer_one():
    K = 50
    truth = np.tile([30.0, 15.0], (K, 1))
    near, far = truth + [0.05, 0.0], truth + [1.0, 0.5]                  # the far camera is a metre off along its view
    R = np.stack([feet.noise(C2, near, np.full(K, 0.03), np.ones(K, bool)), feet.noise(C1, far, np.full(K, 0.6), np.ones(K, bool))], 1)
    p = feet.smooth(np.stack([near, far], 1), R)
    assert np.linalg.norm(p - truth, axis=1).max() < 0.2


def test_path_takes_the_camera_that_sees_the_feet_and_names_its_source():
    has = np.array([[True, True, True, False]])
    cam = lambda has_, ok_, px: {"has": has_, "box": np.zeros((1, 4, 2)), "px": np.full((1, 4), px),  # noqa: E731
                                 "ok": np.repeat(np.array(ok_)[None, :, None], 12, 2)}
    g = {"cam1": cam(has, [True, False, True, False], 0.3), "cam2": cam(np.array([[True, True, False, True]]), [True, True, False, True], 0.1)}
    est = {"cam1": np.full((1, 4, 2), 1.0), "cam2": np.full((1, 4, 2), 2.0)}
    p, src = feet.path(g, est, "best")
    assert src.tolist() == [[2, 2, 1, 1]]
    assert np.allclose(p[0, 0], 1.9)                                     # both: weights 1 / px^2 = 1 : 9
    assert np.allclose(p[0, 1], 2.0)                                     # cam1's feet hidden: cam2 alone
    assert np.allclose(p[0, 2], 1.0) and np.allclose(p[0, 3], 2.0)
    met = np.full((1, 4, 2), np.nan)
    met[0, 0] = 5.0
    p, src = feet.path(g, est, "best", met)
    assert src.tolist() == [[3, 2, 1, 1]] and np.allclose(p[0, 0], 5.0)


def test_far_side_is_moved_to_the_other_camera_and_the_near_side_is_left():
    rng = np.random.default_rng(2)
    truth = rng.uniform((2, 1), (38, 19), (4000, 2))
    px1 = np.linalg.norm(truth - C1[:2], axis=1) ** 2 / (2.6 * 1600)     # ground pixel of each camera
    px2 = np.linalg.norm(truth - C2[:2], axis=1) ** 2 / (2.6 * 1600)
    wrong = np.stack([0.3 + 0.2 * (truth[:, 0] - 20) / 20, -0.2 * (truth[:, 1] - 10) / 10], 1)      # cam1's far side is off
    r = np.clip((px1 - feet.FAR[0]) / (feet.FAR[1] - feet.FAR[0]), 0, 1)
    p1, p2 = truth + wrong * r[:, None] + rng.normal(0, 0.02, truth.shape), truth + rng.normal(0, 0.02, truth.shape)
    W = feet.far_fit(p1, px1, p2, px2)
    fixed = p1 - feet.far_basis(p1, px1) @ W
    far, near = px1 > 0.25, px1 < feet.FAR[0]
    assert np.median(np.linalg.norm(p1 - truth, axis=1)[far]) > 0.25
    assert np.median(np.linalg.norm(fixed - truth, axis=1)[far]) < 0.05
    assert np.allclose(fixed[near], p1[near])                            # where its own pixel is fine nothing moves
