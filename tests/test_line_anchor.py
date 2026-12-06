"""futsal.calib.line_anchor: a camera's anchor calibration from the court's straight lines."""
import cv2
import numpy as np
import pytest

from futsal.calib import line_anchor
from futsal.calib.core import front_facing
from futsal.calib.court import CourtSpec, court_lines
from futsal.calib.refine import project, ridge_map


def camera(spec: CourtSpec, f: float = 900.0, size=(1920, 1080)) -> np.ndarray:
    """Court (x, y, 1) -> pixel for a phone 2.5 m up just outside the corner (-L/2, -W/2), looking across the court:
    the goal line runs to the picture's left, the sideline to its right (not mirrored, cam1)."""
    C = np.array([-spec.length / 2 - 1.5, -spec.width / 2 - 1.5, 2.5])
    look = np.array([-spec.length / 2 + 14.0, 2.0, 0.0]) - C
    z = look / np.linalg.norm(look)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])
    P = K @ np.c_[R, -R @ C]
    return P[:, [0, 1, 3]]


def picture(G: np.ndarray, spec: CourtSpec, size=(1920, 1080)) -> np.ndarray:
    im = np.full((size[1], size[0], 3), (60, 120, 50), np.uint8)
    for line in court_lines(spec):
        dense = np.concatenate([np.linspace(a, b, 60, endpoint=False) for a, b in zip(line[:-1], line[1:])] + [line[-1:]])
        px, depth = project(G, dense)
        for run in np.split(np.arange(len(dense)), np.where(depth <= 0.5)[0]):
            run = run[depth[run] > 0.5]
            if len(run) > 1:
                cv2.polylines(im, [np.round(px[run] * 8).astype(np.int32)], False, (245, 245, 245), 3, cv2.LINE_AA, 3)
    return cv2.GaussianBlur(im, (0, 0), 0.8)


def seeds(G: np.ndarray, a, b, cut=(0.15, 0.85)) -> list:
    """Two rough points on the picture of the court segment a-b, a few pixels off the line."""
    p = project(G, np.array([np.add(a, np.multiply(np.subtract(b, a), t)) for t in cut], float))[0]
    return [(p[0] + [3, -2]).tolist(), (p[1] + [-2, 3]).tolist(), 10]


@pytest.fixture(scope="module")
def scene():
    spec = CourtSpec(36.0, 18.0)
    G = camera(spec)
    L2, W2 = spec.length / 2, spec.width / 2
    cfg = {"video": "none.mp4", "t": 0.0, "mirror": False, "court": [36.0, 18.0],
           "lines": {"goal": seeds(G, (-L2, -W2), (-L2, -1.0), (0.3, 0.9)), "side": seeds(G, (-L2, -W2), (0, -W2), (0.3, 0.95)),
                     "half": seeds(G, (0, -W2), (0, W2)), "left": seeds(G, (-L2, W2), (0, W2), (0.5, 0.95))},
           "cross": {"corner_near_r": ["goal", "side"], "hw_r": ["side", "half"], "hw_l": ["half", "left"], "corner_near_l": ["goal", "left"]},
           "far": {k: project(G, np.array([line_anchor.east(k, spec)], float))[0][0].tolist() for k in ("corner_far_r", "corner_far_l", "far_pa_goal_r")}}
    return spec, G, picture(G, spec), cfg


def test_a_line_is_fitted_from_rough_points(scene):
    spec, G, im, cfg = scene
    a, b, hw = cfg["lines"]["side"]
    n, c, m = line_anchor.fit_line(ridge_map(im), a, b, hw)
    on = project(G, np.array([[-10.0, -spec.width / 2], [-3.0, -spec.width / 2]]))[0]
    assert m > 200 and np.abs(on @ n - c).max() < 1.0             # within a pixel of the true line


def test_the_near_half_comes_from_the_crossings_and_the_far_half_from_the_far_marks(scene):
    spec, G, im, cfg = scene
    cal, found = line_anchor.anchor(cfg, im, 1, log=lambda *_: None)
    assert cal["half"] == "east" and cal["spec"]["length"] == 36.0 and set(found["points"]) == set(cfg["cross"])
    near = np.array([[-17.0, -8.0], [-12.0, 0.0], [-18.0, 6.0], [-5.0, -3.0], [-1.0, 5.0]])
    got = cv2.perspectiveTransform(project(G, near)[0][None], np.array(cal["H_near"]))[0]
    assert np.linalg.norm(got - near, axis=1).max() < 0.15
    far = np.array([[17.0, -8.0], [12.0, 0.0], [18.0, 6.0]])
    got = cv2.perspectiveTransform(project(G, far)[0][None], np.array(cal["H_far"]))[0]
    assert np.linalg.norm(got - far, axis=1).max() < 0.5
    hw = np.array([[0.0, -6.0], [0.0, 4.0]])                         # both halves agree on the halfway line
    px = project(G, hw)[0][None]
    assert np.allclose(cv2.perspectiveTransform(px, np.array(cal["H_near"])), cv2.perspectiveTransform(px, np.array(cal["H_far"])), atol=1e-3)


def test_the_courts_size_is_read_off_the_near_penalty_area(scene):
    spec, G, im, cfg = scene
    cal, found = line_anchor.anchor(cfg, im, 1, log=lambda *_: None)
    names = list(found["points"])
    img = np.array([found["points"][k] for k in names])
    D = line_anchor.distance_map(ridge_map(im))
    best, table = line_anchor.court_size(D, names, img, "east", False, (np.arange(30.0, 42.01, 2.0), np.arange(15.0, 21.01, 1.0)))
    assert best == (36.0, 18.0) and table[(40.0, 20.0)] > 3 * table[best]


def test_a_mirrored_camera_and_the_west_half(scene):
    """The same picture flipped left-right is a camera with its sideline at the picture's left (mirror); as cam2 the
    court is turned half round."""
    spec, G, im, cfg = scene
    w = im.shape[1]
    flip = np.array([[-1.0, 0, w - 1], [0, 1, 0], [0, 0, 1]])
    c2 = dict(cfg, mirror=True, lines={k: [[w - 1 - a[0], a[1]], [w - 1 - b[0], b[1]], hw] for k, (a, b, hw) in cfg["lines"].items()},
              far={k: [w - 1 - v[0], v[1]] for k, v in cfg["far"].items()})
    cal, _ = line_anchor.anchor(c2, im[:, ::-1].copy(), 2, log=lambda *_: None)
    east = np.array([[-17.0, -8.0], [-12.0, 0.0], [-5.0, 6.0]])      # as the unflipped cam1 sees them
    px = project(flip @ G, east)[0]
    got = cv2.perspectiveTransform(px[None], np.array(cal["H_near"]))[0]
    want = -(east * [1.0, -1.0])                                     # mirrored: y turned; west: the court turned half round
    assert cal["half"] == "west" and np.linalg.norm(got - want, axis=1).max() < 0.15


def test_refine_moves_a_poor_near_half_onto_the_white_lines(scene):
    """A goal line that is hardly in the picture: its seeds are 12 px off at one end; with refine the near penalty
    area is back on the white lines while the halfway line's ends stay."""
    spec, G, im, cfg = scene
    a, b, hw = cfg["lines"]["goal"]
    bad = dict(cfg, points={"corner_near_l": (project(G, np.array([[-18.0, 9.0]]))[0][0] + [0, 14]).tolist()},
               cross={k: v for k, v in cfg["cross"].items() if k != "corner_near_l"})
    D = line_anchor.distance_map(ridge_map(im))
    plain, _ = line_anchor.anchor(bad, im, 1, log=lambda *_: None)
    fixed, _ = line_anchor.anchor(dict(bad, refine={"anchors": ["hw_r", "hw_l"], "weight": 1.0}), im, 1, log=lambda *_: None)
    cost = [line_anchor.area_cost(D, front_facing(np.linalg.inv(np.array(c["H_near"]))), spec, "east")[0] for c in (plain, fixed)]
    assert cost[1] < 0.5 * cost[0] and cost[1] < 2.0


def test_an_anchor_fills_a_stretch_without_a_court():
    lost = {"source": "unresolved", "H_near": None, "H_far": None, "score": 0.0}
    segs = [{"t0": 0.0, "t1": 100.0, "source": "manual"}, {**lost, "t0": 100.0, "t1": 500.0}, {"t0": 500.0, "t1": 600.0, "source": "tracked"}]
    assert line_anchor.gap_at(segs, 250.0) == 1 and line_anchor.gap_at(segs, 50.0) is None
    new = [{"t0": 200.0, "t1": 300.0, "source": "manual", "anchor_t": 250.0}, {**lost, "t0": 300.0, "t1": 350.0}]
    out = line_anchor.fill(segs, 1, new)
    assert [(s["t0"], s["t1"], s["source"]) for s in out] == [(0.0, 100.0, "manual"), (100.0, 200.0, "unresolved"), (200.0, 300.0, "manual"),
                                                              (300.0, 500.0, "unresolved"), (500.0, 600.0, "tracked")]
    whole = line_anchor.fill(segs, 1, [{"t0": 100.0, "t1": 500.0, "source": "manual"}])
    assert [s["source"] for s in whole] == ["manual", "manual", "tracked"]


class Moved:
    """A recording whose camera stands elsewhere from the second 100 on (the picture 30 px to the right, 12 down)."""
    duration = 200.0

    def __init__(self, im):
        self.a, self.b = im, cv2.warpAffine(im, np.float32([[1, 0, 30], [0, 1, 12]]), im.shape[1::-1], borderValue=(60, 120, 50))

    def frame_at(self, t):
        return self.a if t < 100 else self.b


def test_an_anchor_is_followed_through_its_own_stretch_only(scene):
    spec, G, im, cfg = scene
    src = Moved(im)
    move = lambda p: [p[0] + 30, p[1] + 12]
    c2 = dict(cfg, t=150.0, lines={k: [move(a), move(b), hw] for k, (a, b, hw) in cfg["lines"].items()}, far={k: move(v) for k, v in cfg["far"].items()})
    cal, _ = line_anchor.anchor(c2, src.frame_at(150.0), 1, log=lambda *_: None)
    segs = line_anchor.follow(src, cal, 100.0, 200.0)
    assert [(s["t0"], s["t1"], s["source"], s["anchor_t"]) for s in segs] == [(100.0, 200.0, "manual", 150.0)]
    assert all(100.0 <= t <= 200.0 for t, _, _ in segs[0]["drift"])
    near = np.array([[-12.0, 0.0], [-5.0, -3.0]])
    px = project(G, near)[0] + [30, 12]
    assert np.linalg.norm(cv2.perspectiveTransform(px[None], np.array(segs[0]["H_near"]))[0] - near, axis=1).max() < 0.15
