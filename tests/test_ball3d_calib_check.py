"""research/ball3d/calib_check.py: a stretch of one camera's calibration that is beside the court, told by the ball."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "ball3d"))
_other = sys.modules.pop("game", None)                   # research/inview has a game.py too: calib_check needs ball3d's
import calib_check  # noqa: E402

sys.modules.pop("game", None)
if _other is not None:
    sys.modules["game"] = _other

PX = 40.0                                                # the cameras' "pixels" are floor points, 40 to a metre


class Cal:
    resolved = True

    def __init__(self, t0, t1, off=(0.0, 0.0), resolved=True):
        self.team, self.off, self.resolved = {"segment_s": [t0, t1], "source": "tracked"}, np.array(off, float), resolved

    def to_pitch(self, uv):
        return (np.asarray(uv, float).reshape(-1, 2) + self.off) / PX


class Cam:
    def __init__(self, C, cals):
        self.C = np.array(C, float)
        self.starts, self.cals = np.array([c.team["segment_s"][0] for c in cals], float), cals

    def sees(self, X):
        """The picture points of the balls X (n, 3): the floor points of their rays."""
        return (self.C[:2] + (X[:, :2] - self.C[:2]) * (self.C[2] / (self.C[2] - X[:, 2]))[:, None]) * PX


def scene(shift=0.0):
    rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(0, 100, 900))
    X = np.c_[rng.uniform(4, 36, 900), rng.uniform(2, 18, 900), np.full(900, 0.105)]
    cams = {"cam1": Cam([-1.0, -1.0, 2.0], [Cal(shift, 100 + shift)]),
            "cam2": Cam([41.0, 21.0, 2.1], [Cal(0, 30), Cal(0, 30), Cal(30, 60, (20.0, 0.0)), Cal(60, 80, resolved=False), Cal(80, 100)])}
    cams["cam2"].starts = np.array([0.0, 15.0, 30.0, 60.0, 80.0])       # the first stretch in two entries (its slow slide)
    return cams, t, cams["cam1"].sees(X), cams["cam2"].sees(X)


def test_the_stretches_of_a_calibration():
    cams, *_ = scene()
    assert [(a, b) for a, b, _ in calib_check.stretches(cams["cam2"])] == [(0.0, 30.0), (30.0, 60.0), (80.0, np.inf)]
    parts = calib_check.stretches(Cam([0, 0, 2], [Cal(0, 100)]), every=30.0)
    assert [a for a, _, _ in parts] == [0.0] and calib_check.stretches(cams["cam2"], every=10.0)[0][:2] == (0.0, 10.0)


def test_the_stretch_whose_court_is_beside_it_is_found():
    cams, t, u1, u2 = scene()
    table = calib_check.check(cams, t, u1, u2, 0.0, least=50)
    first, off, last = table["cam2"]
    assert first[4] < 0.001 and (first[5], first[6]) == (0.0, 0.0) and not first[8]
    assert off[4] > 0.06 and (off[5], off[6]) == (-20.0, 0.0) and off[7] < 0.001 and off[8]
    assert last[4] < 0.001 and not last[8]
    whole = table["cam1"][0]                                         # cam1's one stretch holds good and bad times: no push of it mends both
    assert not whole[8]


def test_cam1s_stretches_are_on_its_own_clock():
    cams, t, u1, u2 = scene(shift=140.0)
    table = calib_check.check(cams, t, u1, u2, 140.0, least=50)
    assert table["cam1"][0][3] == len(t) and table["cam2"][1][8]


def test_a_stretch_with_few_rows_gets_no_verdict():
    cams, t, u1, u2 = scene()
    table = calib_check.check(cams, t, u1, u2, 0.0, least=400)
    assert all(len(r) == 4 for r in table["cam2"]) and len(table["cam1"][0]) == 9
