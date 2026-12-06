"""futsal.calib.chain: a calibration carried over to the stretches where the camera was turned on its spot."""
import cv2
import numpy as np
import pytest

from futsal.calib import chain, line_anchor
from futsal.calib.refine import project
from tests.test_line_anchor import scene  # noqa: F401  (the fixture: a court seen from its corner)

SIZE = (1920, 1080)


def turned(pan: float, tilt: float, f: float = 900.0, zoom: float = 1.0) -> np.ndarray:
    """Picture -> picture of a camera (focal length f px) turned by pan and tilt degrees and zoomed."""
    K = np.array([[f, 0, SIZE[0] / 2], [0, f, SIZE[1] / 2], [0, 0, 1.0]])
    R = cv2.Rodrigues(np.radians([tilt, pan, 0.0]))[0]
    return K @ np.diag([zoom, zoom, 1.0]) @ R @ np.linalg.inv(K)


def with_town(im: np.ndarray, G: np.ndarray, spec) -> np.ndarray:
    """The picture with things to recognise beyond the court (blocks of all greys above its far lines)."""
    out, rng = im.copy(), np.random.default_rng(3)
    top = int(project(G, np.array([[spec.length / 2, -spec.width / 2], [spec.length / 2, spec.width / 2], [0.0, spec.width / 2]]))[0][:, 1].min()) - 25
    for _ in range(260):
        x, y, w, h = rng.integers(0, SIZE[0]), rng.integers(0, top), rng.integers(8, 60), rng.integers(8, 40)
        cv2.rectangle(out, (int(x), int(y)), (int(x + w), int(min(y + h, top))), tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    return out


class Turned:
    """A recording whose camera is turned at the second 100."""
    duration = 200.0

    def __init__(self, im, M):
        self.a, self.b = im, cv2.warpPerspective(im, M, SIZE, borderValue=(60, 120, 50))

    def frame_at(self, t):
        return self.a if t < 100 else self.b


def test_the_turn_of_a_camera_is_found_from_matched_points():
    rng = np.random.default_rng(0)
    pa = np.c_[rng.uniform(0, 1920, 300), rng.uniform(0, 400, 300)]          # the top of the picture only
    M = turned(6.0, -1.5, 900.0, 1.1)
    pb = cv2.perspectiveTransform(pa[None], M)[0] + rng.normal(0, 0.5, (300, 2))
    pb[:30] += rng.uniform(40, 200, (30, 2))                                 # people who walked
    got, n, rms = chain.turn(pa.astype(np.float32), pb.astype(np.float32), SIZE)
    low = np.array([[200.0, 1000.0], [960.0, 800.0], [1700.0, 1050.0]])      # the bottom, where the court is
    err = np.linalg.norm(cv2.perspectiveTransform(low[None], got)[0] - cv2.perspectiveTransform(low[None], M)[0], axis=1)
    assert n >= 250 and rms < 1.0 and err.max() < 6.0
    assert chain.turn(pa[:20].astype(np.float32), pb[:20].astype(np.float32), SIZE) is None


def test_the_nearest_stretches_with_a_court():
    segs = [{"t0": 0, "t1": 100, "source": "manual"}, {"t0": 100, "t1": 400, "source": "unresolved"}, {"t0": 400, "t1": 500, "source": "tracked"},
            {"t0": 500, "t1": 900, "source": "tracked"}]
    assert [s["t0"] for s in chain.nearest(segs, 350.0, 2)] == [400, 500]
    assert [s["t0"] for s in chain.nearest(segs, 120.0, 1)] == [0]


@pytest.fixture(scope="module")
def recording(scene):  # noqa: F811
    spec, G, im, cfg = scene
    M = turned(4.0, 1.0)
    cal, _ = line_anchor.anchor(cfg, im, 1, log=lambda *_: None)
    lost = {"source": "unresolved", "H_near": None, "H_far": None, "score": 0.0}
    result = {**cal, "version": 2, "segments": [{"t0": 0.0, "t1": 100.0, "source": "manual", "H_near": cal["H_near"], "H_far": cal["H_far"], "score": 0.9},
                                                {**lost, "t0": 100.0, "t1": 200.0}]}
    return spec, G, M, Turned(with_town(im, G, spec), M), result


def test_placements_are_the_runs_where_the_camera_stands_still(recording):
    spec, G, M, src, result = recording
    got = chain.placements(src, 0.0, 200.0, 20.0)
    assert len(got) == 2 and got[0][0] == 0.0 and got[1][1] == 199.5
    assert 99.0 <= got[0][1] < 100.0 <= got[1][0] <= 101.0               # the turn at the second 100, found to a second


def test_a_turned_camera_gets_its_court_from_the_stretch_before(recording):
    spec, G, M, src, result = recording
    out = chain.chain(src, {**result, "segments": [dict(s) for s in result["segments"]]}, 20.0, log=lambda *_: None)
    new = [s for s in out["segments"] if s.get("via") == "features"]
    assert len(new) == 1 and 100.0 <= new[0]["t0"] <= 101.0 and new[0]["t1"] == 199.5 and new[0]["source"] == "tracked"
    assert sum(s["t1"] - s["t0"] for s in out["segments"] if s["source"] == "unresolved") < 2.0
    pts = np.array([[-17.0, -8.0], [-12.0, 0.0], [-5.0, 6.0], [-1.0, -5.0]])
    px = cv2.perspectiveTransform(project(G, pts)[0][None], M)
    assert np.linalg.norm(cv2.perspectiveTransform(px, np.array(new[0]["H_near"]))[0] - pts, axis=1).max() < 0.2
    far = np.array([[15.0, -6.0], [10.0, 5.0]])
    px = cv2.perspectiveTransform(project(G, far)[0][None], M)
    assert np.linalg.norm(cv2.perspectiveTransform(px, np.array(new[0]["H_far"]))[0] - far, axis=1).max() < 1.0


def test_a_camera_carried_to_another_spot_is_left_for_an_anchor_by_hand(recording):
    """The court moves in the picture but the town does not (as for a camera moved sideways): the turn that the
    background shows is none, the white lines are not where it says, and the stretch stays without a court."""
    spec, G, M, src, result = recording
    town = src.a.copy()
    shift = cv2.warpAffine(src.a, np.float32([[1, 0, 70], [0, 1, 0]]), SIZE, borderValue=(60, 120, 50))
    top = int(project(G, np.array([[spec.length / 2, spec.width / 2]]))[0][0, 1]) - 30
    shift[:top] = town[:top]

    class Carried(Turned):
        def __init__(self):
            self.a, self.b = town, shift
    out = chain.chain(Carried(), {**result, "segments": [dict(s) for s in result["segments"]]}, 20.0, log=lambda *_: None)
    assert [s["source"] for s in out["segments"]] == ["manual", "unresolved"]


def test_a_stretch_that_is_redone_loses_its_court_and_gets_the_neighbours(recording):
    """--redo: the second stretch has a court that is 12 px beside its place; forgotten, it is carried over again."""
    spec, G, M, src, result = recording
    good = np.linalg.inv(M @ np.linalg.inv(np.array(result["segments"][0]["H_near"])))
    aside = good @ np.array([[1.0, 0, -12.0], [0, 1, 0], [0, 0, 1]])
    res = {**result, "segments": [dict(result["segments"][0]), {"t0": 100.0, "t1": 200.0, "source": "manual", "H_near": aside.tolist(),
                                                               "H_far": aside.tolist(), "score": 0.5, "shift": [0.0, 0.0], "drift": [[150.0, 0.0, 0.0]]}]}
    gone = chain.forget(res, [150.0])
    assert len(gone) == 1 and gone[0] is res["segments"][1] and gone[0]["source"] == "unresolved" and gone[0]["H_near"] is None
    assert "drift" not in gone[0] and chain.forget(res, [150.0]) == [] and res["segments"][0]["source"] == "manual"
    out = chain.chain(src, res, 20.0, log=lambda *_: None)
    new = [s for s in out["segments"] if s.get("via") == "features"]
    pts = np.array([[-17.0, -8.0], [-12.0, 0.0], [-5.0, 6.0], [-1.0, -5.0]])
    px = cv2.perspectiveTransform(project(G, pts)[0][None], M)
    assert len(new) == 1 and np.linalg.norm(cv2.perspectiveTransform(px, np.array(new[0]["H_near"]))[0] - pts, axis=1).max() < 0.2
