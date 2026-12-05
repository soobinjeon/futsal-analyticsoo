"""research/ball3d/labels.py: the ball followed in one camera from the frames with a known place."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "ball3d"))
_other = sys.modules.pop("game", None)                   # research/inview has a game.py too: labels needs ball3d's
import labels  # noqa: E402

sys.modules.pop("game", None)
if _other is not None:
    sys.modules["game"] = _other


def box(x, y, conf=0.8, size=12.0):
    return [x - size / 2, y - size / 2, x + size / 2, y + size / 2, conf]


def rolling(n=40, extra=None):
    """A ball rolling 6 px a frame to the right, 30 frames a second; extra {frame: [boxes]} besides."""
    times = np.arange(n) / 30.0
    boxes = [np.array([box(100 + 6 * i, 500)] + (extra or {}).get(i, []), float) for i in range(n)]
    return times, boxes


def labelled(boxes, known):
    """camera_labels' result with the ball's place known at the results `known`."""
    rows = [(i, *boxes[i][0], 1) for i in known]
    r = np.array(rows, float)
    return {"result": r[:, 0].astype(int), "box": r[:, 1:6], "kind": r[:, 6].astype(int), "known": np.array(known)}


def places(n, known):
    p = np.full((n, 3), np.nan)
    p[known] = 0.0
    return p


def test_the_ball_is_followed_on_from_the_last_known_frame_and_back_from_the_first():
    times, boxes = rolling()
    known = [10, 11, 12]
    F = labels.followed(times, boxes, labelled(boxes, known), places(len(times), known))
    assert set(range(13, 40)) <= set(F) and set(range(0, 10)) <= set(F) and not set(known) & set(F)
    assert all(np.array_equal(F[i], boxes[i][0]) for i in F)


def test_following_ends_after_max_s_and_at_a_gap():
    times, boxes = rolling(120)
    known = [0, 1]
    F = labels.followed(times, boxes, labelled(boxes, known), places(len(times), known))
    assert max(F) == int(labels.FOLLOW["max_s"] * 30) + 1
    for i in range(20, 26):                                              # 0.2 s without the ball
        boxes[i] = np.zeros((0, 5))
    F = labels.followed(times, boxes, labelled(boxes, known), places(len(times), known))
    assert max(F) == 19


def test_a_frame_with_a_second_candidate_beside_the_ball_is_left_out():
    times, boxes = rolling(extra={15: [box(100 + 6 * 15 + 30, 505, conf=0.7)]})
    known = [10, 11, 12]
    F = labels.followed(times, boxes, labelled(boxes, known), places(len(times), known))
    assert 14 in F and 15 not in F and 16 in F                           # it goes on after the unclear frame
    far = rolling(extra={15: [box(900, 200, conf=0.9)]})                 # something far away does not matter
    assert 15 in labels.followed(far[0], far[1], labelled(far[1], known), places(len(times), known))


def test_following_stops_where_the_chain_knows_the_ball_again():
    times, boxes = rolling()
    known = [10, 11, 12, 20, 21]
    P = places(len(times), known)
    P[30:] = 0.0                                                         # the chain has the ball outside this picture
    F = labels.followed(times, boxes, labelled(boxes, known), P)
    assert set(range(13, 20)) <= set(F) and set(range(22, 30)) <= set(F) and max(F) == 29


def test_followed_rows_are_added_with_the_other_candidates_ignored():
    times, boxes = rolling(extra={14: [box(900, 200, conf=0.9)]})
    known = [10, 11, 12]
    L = labelled(boxes, known)
    F = {14: boxes[14][0]}
    out = labels.with_followed(L, boxes, F)
    new = out["result"] == 14
    assert sorted(out["kind"][new].tolist()) == [-1, 3] and out["followed"].tolist() == [14]
    assert np.array_equal(out["box"][new][out["kind"][new] == 3][0], boxes[14][0])
    assert len(out["result"]) == len(L["result"]) + 2 and out["known"].tolist() == known


def test_a_pair_with_a_box_where_candidates_stay_is_left_out():
    """A spare ball by the fence is in cam2's candidates all the time; the game's ball rolls through cam1 and cam2."""
    game = labels.game
    n = 90
    times = np.arange(n) / 30.0
    b1 = [np.array([box(100 + 6 * i, 500)], float) for i in range(n)]
    b2 = [np.array([box(900, 300, 0.9)] + ([box(200 + 5 * i, 600)] if i % 2 else []), float) for i in range(n)]   # the ball is seen in every other frame
    stay1, stay2 = game.staying(b1, times), game.staying(b2, times)
    assert not stay1 and {c[1:] for c in stay2} == {(900 // 12, 300 // 12)}
    assert game.stays(stay2, 1.0, np.array([905.0, 310.0])) and not game.stays(stay2, 1.0, np.array([400.0, 600.0]))
    X = np.zeros(3)
    found = [[(X, 0.5, (b1[i][0], b2[i][0], 0.1))] + ([(X, 0.5, (b1[i][0], b2[i][1], 0.1))] if i % 2 else []) for i in range(n)]
    kept = game.moving_pairs(found, times, 0.0, stay1, stay2)
    assert [len(f) for f in kept] == [i % 2 for i in range(n)]
    assert all(it[2][1][0] != b2[0][0][0] for f in kept for it in f)
