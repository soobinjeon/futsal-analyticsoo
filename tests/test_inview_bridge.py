"""research/inview/bridge.py: which tracklets are paired, and when a pair is linked."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "inview"))
import bridge  # noqa: E402


def _atom(k0, n, x, look, clean=True):
    """A person standing at x for n frames from k0, with ReID vector `look`."""
    ks = np.arange(k0, k0 + n)
    box = np.tile(np.array([x, 100.0, x + 40, 200.0]), (n, 1))
    return bridge.atom(ks, ks, box, np.tile(np.asarray(look, float), (n, 1)), np.full(n, clean))


def test_pairs_are_solid_atoms_within_reach_and_gap():
    red, blue = [1.0, 0.0], [0.0, 1.0]
    T = [_atom(0, 20, 100, red), _atom(23, 20, 110, red),                    # 0 -> 1: the same place 3 frames later
         _atom(23, 3, 100, red),                                             # 2: a scrap of 3 frames
         _atom(23, 20, 100, red, clean=False),                               # 3: no clean box
         _atom(23, 20, 900, blue),                                           # 4: 8 heights away after 3 frames
         _atom(20 + bridge.MAX_GAP + 5, 20, 100, red)]                       # 5: too late for 0
    P, X = bridge.pairs(T)
    # 0 has 1 only; 5 comes 83 frames after 1 and 4, in which time a person can cross the picture
    assert {(a, b) for a, b, _ in P.tolist()} == {(0, 1), (1, 5), (4, 5)}
    assert X.shape == (len(P), len(bridge.FEATURES))
    i = P.tolist().index([0, 1, 4])
    assert X[i, 0] < 1e-6 and X[i, 1] < 1e-6                                 # the same look at the ends and overall


def test_a_later_piece_of_the_same_chain_is_no_rival():
    T = [_atom(0, 10, 100, [1, 0]), _atom(12, 10, 100, [1, 0]), _atom(25, 10, 100, [1, 0])]
    P = np.array([[0, 1, 3], [0, 2, 16], [1, 2, 4]])
    chain, made = bridge.link(T, P, np.array([0.97, 0.97, 0.97]))
    assert chain.tolist() == [0, 0, 0] and sorted(made) == [0, 2]            # 0-1 and 1-2; 0-2 was never needed


def test_two_possible_owners_of_one_piece_link_nothing():
    # two players cross: the piece after the crossing (2) starts right after 0 ends, but 1 ended a few frames before
    T = [_atom(0, 50, 100, [1, 0]), _atom(40, 8, 100, [1, 0]), _atom(51, 30, 100, [1, 0])]
    P = np.array([[0, 2, 1], [1, 2, 4]])
    chain, made = bridge.link(T, P, np.array([0.96, 0.94]))
    assert made == [] and chain.tolist() == [0, 1, 2]
    chain, made = bridge.link(T, P, np.array([0.999, 0.6]))                  # one owner is clearly likelier
    assert made == [0] and chain.tolist() == [0, 1, 0]
    chain, made = bridge.link(T, P[:1], np.array([0.8]))                     # alone, but not likely enough
    assert made == []


def test_logistic_fit_separates_and_round_trips():
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0.1, 0.05, (200, 2)), rng.normal(0.5, 0.05, (2000, 2))]
    y = np.r_[np.ones(200), np.zeros(2000)]
    model = bridge.fit_logistic(X, y)
    p = bridge.prob(model, X)
    assert p[:200].min() > 0.9 and p[200:].max() < 0.1


def test_pre_labels_judge_only_tracks_that_exist_together():
    P = np.array([[0, 1, 2], [0, 2, 2], [0, 3, 2], [0, 4, 2]])
    who = [7, 7, 8, 9, None]
    y = bridge.truth_of(P, who, lambda a, b: {a, b} == {7, 8})
    assert y.tolist() == [1, 0, -1, -1]                                      # same track, met, never met, unknown atom


def test_which_track_holds_two_people():
    # atom 0 (track 7) ends at 3.0 s, atom 1 (track 8) starts at 3.5 s, and the linker joined them
    T = [{"idx": np.arange(0, 10)}, {"idx": np.arange(10, 20)}]
    t = np.r_[np.arange(2.1, 3.05, 0.1), np.arange(3.5, 4.45, 0.1)]
    P, y, who = np.array([[0, 1, 5]]), np.array([0]), [7, 8]

    def found(span):
        return bridge.suspects(T, P, [0], y, who, t, span)[0]["suspects"]
    assert found({7: (0.0, 9.0), 8: (3.5, 9.0)}) == [7]                      # 7 goes on after the link: on someone else
    assert found({7: (0.0, 3.0), 8: (1.0, 9.0)}) == [8]                      # 8 was there before: on someone else then
    assert found({7: (0.0, 9.0), 8: (1.0, 9.0)}) == [7, 8]
    # they only overlap for a moment around the link: a second track on the same person, nothing to list
    assert bridge.suspects(T, P, [0], y, who, t, {7: (0.0, 4.0), 8: (2.5, 9.0)}) == []
    assert bridge.suspects(T, P, [0], np.array([1]), who, t, {}) == []       # a link on one track is no finding
    T[1]["idx"] = T[1]["idx"][:5]                                            # too short an atom to accuse a track
    assert bridge.suspects(T, P, [0], y, who, t, {7: (0.0, 9.0), 8: (3.5, 9.0)}) == []


def test_a_chain_that_walks_from_one_person_to_another_is_cut():
    red, blue, both = [1.0, 0.0], [0.0, 1.0], [0.8, 0.6]
    # two pieces of red, a piece that holds parts of both, two pieces of blue: every link looks fine by itself
    T = [_atom(0, 20, 100, red), _atom(22, 20, 100, red), _atom(44, 6, 100, both), _atom(52, 20, 100, blue), _atom(74, 20, 100, blue)]
    P = np.array([[0, 1, 2], [1, 2, 2], [2, 3, 2], [3, 4, 2]])
    chain, kept = bridge.cut(T, P, [0, 1, 2, 3], most=0.3)
    assert chain.tolist() == [0, 0, 0, 3, 3] and sorted(kept) == [0, 1, 3]   # cut where the two sides are most unlike
    chain, kept = bridge.cut(T[:2] + T[:2], np.array([[0, 1, 2], [1, 2, 2], [2, 3, 2]]), [0, 1, 2], most=0.3)
    assert chain.tolist() == [0, 0, 0, 0] and sorted(kept) == [0, 1, 2]      # one person: nothing is cut
    # a side with too few clean boxes to have a look is not cut off
    T = [_atom(0, 20, 100, red), _atom(22, bridge.LOOK_MIN_N - 1, 100, blue)]
    assert bridge.cut(T, np.array([[0, 1, 2]]), [0], most=0.3)[0].tolist() == [0, 0]
    T = [_atom(0, 20, 100, red), _atom(22, bridge.LOOK_MIN_N, 100, blue)]
    assert bridge.cut(T, np.array([[0, 1, 2]]), [0], most=0.3)[0].tolist() == [0, 1]


def test_chains_are_cut_only_with_a_head(monkeypatch):
    T = [_atom(0, 20, 100, [1.0, 0.0]), _atom(22, 20, 100, [0.0, 1.0])]
    P, p = np.array([[0, 1, 2]]), np.array([0.99])
    assert bridge.chains(T, P, p)[0].tolist() == [0, 0]                      # the pipeline's vectors are not trusted that far
    monkeypatch.setattr(bridge, "HEAD", {})
    assert bridge.chains(T, P, p)[0].tolist() == [0, 1]


def test_after_a_cut_the_freed_end_goes_to_its_own_piece(monkeypatch):
    red, blue = [1.0, 0.0], [0.0, 1.0]
    # red's second piece (2) was taken by blue's first (1), the surer pair; red's first piece (0) was left without
    T = [_atom(0, 20, 100, red), _atom(0, 20, 300, blue), _atom(24, 20, 100, red)]
    P, p = np.array([[0, 2, 4], [1, 2, 4]]), np.array([0.95, 0.9999])
    assert bridge.chains(T, P, p)[0].tolist() == [0, 1, 1]                   # without a head the surer pair stands
    monkeypatch.setattr(bridge, "HEAD", {})
    chain, made = bridge.chains(T, P, p)
    assert chain.tolist() == [0, 1, 0] and made == [0]


def test_a_tracklet_whose_look_changes_is_cut_there():
    red, blue = [1.0, 0.0], [0.0, 1.0]
    # 12 boxes of red, 3 boxes in which the two overlap (not clean), 9 boxes of blue
    vec = np.array([red] * 12 + [[0.7, 0.7]] * 3 + [blue] * 9)
    clean = np.array([True] * 12 + [False] * 3 + [True] * 9)
    got = bridge.parts(vec, clean, most=0.3)
    assert [r.tolist() for r in got] == [list(range(12)), [12, 13, 14], list(range(15, 24))]
    assert [r.tolist() for r in bridge.parts(vec[:12], clean[:12], most=0.3)] == [list(range(12))]      # one look: one part
    assert [r.tolist() for r in bridge.parts(vec[:3], np.zeros(3, bool), most=0.3)] == [[0, 1, 2]]        # no clean box at all
    # two boxes of another look at the end are too few to tell: a side needs LOOK_MIN_N boxes
    assert len(bridge.parts(np.array([red] * 12 + [blue] * 2), np.ones(14, bool), most=0.3)) == 1
    three = bridge.parts(np.array([red] * 8 + [blue] * 8 + [[-1.0, 0.0]] * 8), np.ones(24, bool), most=0.3)
    assert [r.tolist() for r in three] == [list(range(8)), list(range(8, 16)), list(range(16, 24))]


def test_sides_that_look_alike_after_all_are_put_together_again():
    red, blue = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    # A A B with a slightly odd first piece: the largest distance is A | A B, the second cut is A | B
    look = np.array([[0.9, -0.44]] * 6 + [red] * 6 + [blue] * 30)
    assert bridge.breaks(look, np.ones(len(look), int), most=0.3) == [12]
    assert bridge.breaks(look[:12], np.ones(12, int), most=0.3) == []
    assert bridge.breaks(np.array([red * 20, red * 3, blue * 8]), np.array([20, 3, 8]), most=0.3) == [2]   # pieces of many boxes
    assert bridge.breaks(np.array([red * 20, blue * 4]), np.array([20, 4]), most=0.3) == []            # a side of 4 boxes
