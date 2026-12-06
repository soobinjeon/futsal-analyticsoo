"""research/ball3d/clock.py: the two cameras' clock difference from where the ball's rays meet."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "ball3d"))
_other = sys.modules.pop("game", None)                   # research/inview has a game.py too: clock needs ball3d's
import clock  # noqa: E402

sys.modules.pop("game", None)
if _other is not None:
    sys.modules["game"] = _other

PX = 40.0                                                # the cameras' "pixels" are floor points, 40 to a metre


class Cam:
    f = 1000.0

    def __init__(self, C):
        self.C = np.array(C, float)

    def floor(self, uv, t):
        return np.asarray(uv, float).reshape(-1, 2) / PX

    def box(self, X):
        """The candidate box of a ball at X: around the floor point of its ray, as wide as a ball there."""
        p = self.C[:2] + (X[:2] - self.C[:2]) * self.C[2] / (self.C[2] - X[2])
        r = self.f * clock.agree.BALL_R / np.linalg.norm(X - self.C)
        return np.array([[p[0] * PX - r, p[1] * PX - r, p[0] * PX + r, p[1] * PX + r, 0.9]])


def ball(t):
    """A ball kicked across the court at 12 m/s, a metre up."""
    return np.array([8.0 + 12.0 * (t % 2.0), 4.0 + 5.0 * (t % 2.0), 1.0])


def test_the_shift_at_which_a_flying_balls_rays_meet():
    cams = {"cam1": Cam([-1.0, -1.0, 2.5]), "cam2": Cam([41.0, 21.0, 2.5])}
    off = 0.15                                           # cam1's clock is 0.15 s ahead of cam2's
    t2 = np.arange(0, 20, 1 / 30)
    t1 = np.arange(0, 20, 1 / 30) + 0.011 + off
    b2 = [cams["cam2"].box(ball(t)) for t in t2]
    b1 = [cams["cam1"].box(ball(t - off)) for t in t1]
    rows = clock.scan(cams, t1, b1, t2, b2, 0, len(t2), np.arange(-0.1, 0.4001, 0.05), 0.5)
    best = max(rows, key=lambda r: (r[2], -r[3]))
    assert abs(best[0] - off) < 1e-6 and best[3] < 0.05
    wrong = next(r for r in rows if abs(r[0] - 0.0) < 1e-6)
    assert wrong[2] < 0.5 * best[2] or wrong[3] > 5 * best[3]
