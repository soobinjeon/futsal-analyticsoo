"""research/ball3d/centres.py: the cameras' heights from the balls on the floor, and the measured centre in use."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "ball3d"))
_other = sys.modules.pop("game", None)                   # research/inview has a game.py too: centres needs ball3d's
import centres  # noqa: E402

sys.modules.pop("game", None)
if _other is not None:
    sys.modules["game"] = _other

R = centres.agree.BALL_R


def floor_points(C, X):
    """The floor points of the rays from C through the balls X (n, 3)."""
    return C[:2] + (X[:, :2] - C[:2]) * (C[2] / (C[2] - X[:, 2]))[:, None]


def scene(n=600):
    rng = np.random.default_rng(5)
    X = np.c_[rng.uniform(3, 37, n), rng.uniform(2, 18, n), np.full(n, R)]
    X[:40, 2] = rng.uniform(0.5, 2.5, 40)                              # a few in the air
    C1, C2 = np.array([1.0, 19.0, 1.45]), np.array([39.0, 4.0, 1.25])
    return C1, C2, floor_points(C1, X) + rng.normal(0, 0.02, (n, 2)), floor_points(C2, X) + rng.normal(0, 0.02, (n, 2)), X


def test_a_floor_ball_is_put_where_it_lies():
    C1, C2, p1, p2, X = scene()
    assert np.abs(centres.places(C1, p1)[40:] - X[40:, :2]).max() < 0.1
    assert centres.gap(C1, p1, C2, p2) < 0.05


def test_the_heights_are_found_from_cameras_thought_too_high():
    C1, C2, p1, p2, X = scene()
    W1, W2 = np.r_[C1[:2], 2.5], np.r_[C2[:2], 2.45]                  # what the homography said on 12/1
    assert centres.gap(W1, p1, W2, p2) > 0.8                           # each camera puts the other's near balls beyond
    z1, z2, best, spread = centres.heights(W1, p1, W2, p2)
    assert abs(z1 - 1.45) < 0.06 and abs(z2 - 1.25) < 0.06 and best < 0.05
    assert spread[0][0] - 0.1 <= 1.45 <= spread[0][1] + 0.1 and spread[0][1] - spread[0][0] < 0.5   # on the grid of STEP


def test_a_measured_centre_in_the_calibration_is_used():
    import cv2

    rays = centres.agree.rays

    class Cal:
        centre = (20.0, 10.0)

        def __init__(self, team):
            C, look = np.array([-1.0, -1.5, 2.4]), np.array([18.0, 9.0, 0.0])
            z = (look - C) / np.linalg.norm(look - C)
            x = np.cross(z, [0, 0, 1.0])
            x /= np.linalg.norm(x)
            K = np.array([[1100.0, 0, 960], [0, 1100.0, 540], [0, 0, 1]])
            Rm = np.stack([x, np.cross(z, x), z])
            self.G, self.team = (K @ np.c_[Rm, -Rm @ C])[:, [0, 1, 3]], team

        def to_image(self, xy):
            return cv2.perspectiveTransform(np.asarray(xy, float).reshape(-1, 1, 2), self.G)[:, 0]

    C, f = rays.centre_from_calibration(Cal({}))
    assert np.abs(C - [-1.0, -1.5, 2.4]).max() < 0.05 and abs(f - 1100) < 15
    own = {"camera": {"centre": [-21.0, -11.5, 1.4]}}
    C2, f2 = rays.centre_from_calibration(Cal(own))
    assert np.allclose(C2, [-1.0, -1.5, 1.4]) and abs(f2 - f) < 1e-6
    assert np.abs(rays.centre_from_calibration(Cal(own), measured=False)[0] - C).max() < 1e-9
