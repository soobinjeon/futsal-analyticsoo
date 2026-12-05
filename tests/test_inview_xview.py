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
