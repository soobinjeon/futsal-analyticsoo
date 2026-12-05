"""research/inview/xview.py: chains of one camera joined through the other camera's chains."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "inview"))
import xview  # noqa: E402


def _camera(people: dict):
    """people: {chain: (x on the court, frames)}; one box per chain and frame, all on the court at y = 5."""
    k, xy, ids = [], [], []
    for chain, (x, frames) in people.items():
        for f in frames:
            k.append(f), xy.append([x, 5.0]), ids.append(chain)
    k = np.array(k)
    by_k = {int(f): np.flatnonzero(k == f) for f in np.unique(k)}
    return SimpleNamespace(k=k, xy=np.array(xy, float), in_court=np.ones(len(k), bool), by_k=by_k), np.array(ids)


def test_two_pieces_of_one_camera_join_through_the_other():
    # cam1 lost the player at x = 3 for ten frames (chains 0 and 1); cam2 saw him throughout (chain 7)
    c1, i1 = _camera({0: (3.0, range(0, 40)), 1: (3.1, range(50, 90)), 2: (12.0, range(0, 90))})
    c2, i2 = _camera({7: (3.2, range(0, 90)), 8: (12.3, range(0, 90))})
    group, made, refused = xview.join({"cam1": c1, "cam2": c2}, {"cam1": i1, "cam2": i2})
    g = {int(i1[j]): int(group["cam1"][j]) for j in range(len(i1))}
    assert made == 3 and refused == 0 and g[0] == g[1] != g[2]
    assert group["cam2"][i2 == 7][0] == g[0] and group["cam2"][i2 == 8][0] == g[2]


def _two_stretches(first, second):
    """A cam2 chain 7 that is at x = 3.2 in the frames `first` and at x = 12.2 in the frames `second`."""
    a, ia = _camera({7: (3.2, first)})
    b, ib = _camera({7: (12.2, second)})
    return SimpleNamespace(k=np.r_[a.k, b.k], xy=np.r_[a.xy, b.xy], in_court=np.r_[a.in_court, b.in_court],
                           by_k={**a.by_k, **{f: v + len(ia) for f, v in b.by_k.items()}}), np.r_[ia, ib]


def test_a_chain_matched_to_two_people_who_exist_all_along_joins_neither():
    # the cam2 chain changes person half way; each cam1 chain has it for only half of the frames it is matched in
    c1, i1 = _camera({0: (3.0, range(0, 90)), 1: (12.0, range(0, 90))})
    c2, i2 = _two_stretches(range(0, 40), range(50, 90))
    group, made, refused = xview.join({"cam1": c1, "cam2": c2}, {"cam1": i1, "cam2": i2})
    assert made == 0 and group["cam1"][i1 == 0][0] != group["cam1"][i1 == 1][0]


def test_two_chains_that_exist_together_are_not_joined_through_one_chain():
    # here each cam1 chain has the cam2 chain whenever it is matched, but the two cam1 chains overlap for 5 frames
    c1, i1 = _camera({0: (3.0, range(0, 45)), 1: (12.0, range(40, 90))})
    c2, i2 = _two_stretches(range(0, 40), range(50, 90))
    group, made, refused = xview.join({"cam1": c1, "cam2": c2}, {"cam1": i1, "cam2": i2})
    assert made == 1 and refused == 1
    assert group["cam1"][i1 == 0][0] != group["cam1"][i1 == 1][0]


def test_no_match_when_two_people_are_about_as_near():
    c1, i1 = _camera({0: (3.0, range(0, 50)), 1: (3.2, range(0, 50))})
    c2, i2 = _camera({7: (3.1, range(0, 50))})
    assert xview.join({"cam1": c1, "cam2": c2}, {"cam1": i1, "cam2": i2})[1] == 0


def test_consecutive_runs_become_one_stretch():
    from futsal.track.boxes import CamBoxes

    def boxes(k):
        n, z = len(k), np.zeros
        return CamBoxes("cam1", fid=np.arange(n), t=np.asarray(k, float) / 10, k=np.asarray(k), xyxy=z((n, 4)), conf=np.ones(n), reid=z((n, 2)),
                        color=None, foot=z((n, 2)), h=z(n), w=z(n), xy=z((n, 2)), xy_raw=z((n, 2)), sigma=z(n), in_court=np.ones(n, bool),
                        team=np.array([""] * n), cal=None, by_k={})
    a, b = boxes([0, 0, 1, -1]), boxes([0, 1, 1])
    c = xview.joined([(360.0, {"cam1": a}), (480.0, {"cam1": b})])["cam1"]
    assert c.k.tolist() == [0, 0, 1, -1, 1200, 1201, 1201] and len(c.conf) == 7
    assert {k: v.tolist() for k, v in c.by_k.items()} == {0: [0, 1], 1: [2], 1200: [4], 1201: [5, 6]}
    assert a.k.tolist() == [0, 0, 1, -1]                                     # the runs themselves are left as they were


def _looks(ids, look: dict):
    """One vector per box: the look of its chain."""
    return np.array([look[int(i)] for i in ids], float)


def test_chains_that_look_unlike_are_not_joined():
    # cam1 lost the player at x = 3 and found somebody else there: the place says one person, the look says two
    c1, i1 = _camera({0: (3.0, range(0, 40)), 1: (3.1, range(50, 90))})
    c2, i2 = _camera({7: (3.2, range(0, 90))})
    cams, ids = {"cam1": c1, "cam2": c2}, {"cam1": i1, "cam2": i2}
    red, blue = [1.0, 0.0], [0.0, 1.0]
    vec = {"cam1": _looks(i1, {0: red, 1: blue}), "cam2": _looks(i2, {7: red})}
    group, made, refused = xview.join(cams, ids, vec)
    assert made == 1 and refused == 1 and group["cam1"][0] == group["cam2"][0] != group["cam1"][-1]
    vec["cam1"] = _looks(i1, {0: red, 1: red})
    assert xview.join(cams, ids, vec)[1:] == (2, 0)
    vec["cam1"] = _looks(i1, {0: red, 1: blue}) * (np.arange(len(i1)) < 40 + xview.LOOK_MIN_N - 1)[:, None]
    assert xview.join(cams, ids, vec)[1:] == (2, 0)                          # too few clean boxes to have a look: the place decides


def test_a_group_whose_look_changes_is_reported():
    red, blue = [1.0, 0.0], [0.0, 1.0]
    c1, i1 = _camera({0: (3.0, range(0, 600)), 1: (12.0, range(0, 600))})
    cams, group = {"cam1": c1}, {"cam1": i1}
    vec = {"cam1": np.array([blue if i == 1 and k >= 300 else red for i, k in zip(i1, c1.k)], float)}
    found = xview.impure(cams, group, vec, least=500)
    assert [g for g, _, _ in found] == [1] and found[0][1] < 0.1
    assert [round(x) for _, x in found[0][2]] == [1, 1, 1, 0, 0, 0]          # bins of 10 s against the first
    assert xview.impure(cams, group, vec, least=700) == []                   # too small a group to be looked at


def test_vectors_are_the_heads_and_only_of_clean_boxes(monkeypatch):
    # four boxes of one frame: a good one, a weak one, a small one, and two that overlap (the good one's twin)
    box = np.array([[0, 0, 40, 100], [100, 0, 140, 100], [200, 0, 220, 30], [300, 0, 340, 100], [305, 0, 345, 100]], float)
    c = SimpleNamespace(conf=np.array([0.9, 0.3, 0.9, 0.9, 0.9]), h=box[:, 3] - box[:, 1], xyxy=box, reid=np.tile([3.0, 4.0], (5, 1)),
                        by_k={0: np.arange(5)})
    assert xview.vectors({"cam1": c}) is None                               # without a head there is no look to compare
    monkeypatch.setattr(xview.bridge, "HEAD", {"w1": np.eye(2), "b1": np.zeros(2), "w2": np.eye(2), "b2": np.zeros(2)})
    v = xview.vectors({"cam1": c})["cam1"]
    assert np.allclose(v[0], [0.6, 0.8]) and not v[1:].any()
