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
