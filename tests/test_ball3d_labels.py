"""research/ball3d/labels.py: the ball followed in one camera from the frames with a known place."""
import sys
from pathlib import Path

import numpy as np
import pytest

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


def test_pairs_that_stay_at_one_place_in_the_air_are_left_out_for_that_time():
    """Two lamps give a pair 2.6 m up for 3 s; a ball flies through the same place a minute later."""
    game = labels.game
    lamp, n = np.array([17.1, 6.2, 2.6]), 2400
    found = [[] for _ in range(n)]
    for k in range(300, 390):
        found[k] = [(lamp + 0.01 * (k % 3), 0.5, None)] if k % 4 else []           # not in every frame
    for k in range(n):                                                             # the game's ball rolls on the floor
        found[k].append((np.array([5.0 + 0.01 * k, 10.0, 0.11]), 0.6, None))
    found[2200].append((lamp.copy(), 0.6, None))                                   # a shot passes the place
    hang = game.hanging(found, 30.0)
    assert len(hang) == 1 and np.linalg.norm(hang[0][0] - lamp) < 0.5 and 300 <= hang[0][1] <= 310 and 380 <= hang[0][2] <= 389
    chain, _, kept, _ = game.chain_of(found, 30.0)
    assert all(it[0][2] < 0.5 for f in kept[280:410] for it in f) and len(kept[2200]) == 2
    assert len(chain) == n


def test_a_still_thing_under_the_pairing_threshold_half_of_the_time_still_stays(tmp_path):
    """A lamp with conf around 0.3 is over 0.3 in one frame of three; told from 0.1 on, it stays."""
    game = labels.game
    n = 90
    rows = ["t,x1,y1,x2,y2,conf"]
    for i in range(n):
        x1, y1, x2, y2, _ = box(900, 300)
        rows.append(f"{i / 30:.3f},{x1},{y1},{x2},{y2},{0.32 if i % 3 == 0 else 0.25}")
        x1, y1, x2, y2, _ = box(100 + 6 * i, 500)
        rows.append(f"{i / 30:.3f},{x1},{y1},{x2},{y2},0.8")
    (tmp_path / "c.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    pts = np.arange(n) / 30.0
    times, boxes = game.results([str(tmp_path / "c.csv")], pts, 0.3)
    assert not game.staying(boxes, times)                                  # as it was: seen in a third of the frames
    times, boxes, still = game.results_and_still([str(tmp_path / "c.csv")], pts, 0.3)
    assert {c[1:] for c in still} == {(900 // 12, 300 // 12)}
    assert [len(B) for B in boxes] == [2 if i % 3 == 0 else 1 for i in range(n)]      # the boxes are still those of 0.3 or more


def test_games_are_the_stretches_between_long_times_without_the_ball():
    """Ten minutes of frames: the ball's place from 10 to 200 s with holes of a few seconds, nothing for 100 s, a
    kick-about of 20 s, nothing for 80 s, and a second game from 400 to 590 s."""
    import games
    t = np.arange(0, 600, 0.1)
    placed = ((t >= 10) & (t < 200)) | ((t >= 300) & (t < 320)) | ((t >= 400) & (t < 590))
    placed &= ~((t >= 50) & (t < 75)) & ~((t >= 450) & (t < 455))                # holes inside the games
    found = games.games(t, placed)
    assert len(found) == 2
    assert found[0][0] == pytest.approx(10) and found[0][1] == pytest.approx(199.9) and found[0][2] == pytest.approx(165 / 190, abs=0.01)
    assert found[1][0] == pytest.approx(400) and found[1][1] == pytest.approx(589.9)
    cut = games.games(t, placed, gap_s=20.0, least_s=30.0)                        # the hole of 25 s cuts the first game
    assert [round(g[0]) for g in cut] == [10, 75, 400]                            # (and the kick-about is still too short)
    assert games.games(t, np.zeros(len(t), bool)) == []


def test_the_chains_own_box_says_where_the_ball_is_in_the_picture_not_the_place_put_back():
    """A camera whose calibration puts the 3D place 60 px beside its own box of the ball: with the
    chain's own boxes the candidate is the ball, in the rows and between two rows; without them a box is placed
    beside the ball."""
    class Cam:
        C, f = np.array([0.0, 0.0, 2.0]), 1000.0

        def pixel(self, X, t):
            return np.array([[100 + 180 * t + 60, 500.0]])               # 6 px a frame, and 60 px off

    times, boxes = rolling(10)
    rows = [2, 3, 5, 6]                                                  # the chain's rows: frame 4 lies between two
    chain = {"t": times[rows], "linked": np.array([False, True, True, True]),
             "xyz": np.tile([10.0, 5.0, 0.1], (4, 1)), "box2": np.array([boxes[i][0] for i in rows])}
    places = labels.place_at(chain, times)
    assert np.isfinite(places[:, 0]).nonzero()[0].tolist() == [2, 3, 4, 5, 6]
    own = labels.own_at(chain, times, 1)
    assert np.allclose(own[4], [100 + 6 * 4, 500]) and np.isnan(own[0, 0])
    size = float(labels.agree.ball_px(Cam.C, Cam.f, places[2]))
    assert 60 > labels.NEAR * size + labels.MIN_PX                       # the place put back is too far from the ball
    old = labels.camera_labels(Cam(), times, boxes, places, still=set())
    new = labels.camera_labels(Cam(), times, boxes, places, still=set(), own=own)
    assert (old["kind"] == 2).sum() == 5 and (old["kind"] == 1).sum() == 0
    assert (new["kind"] == 1).sum() == 5 and (new["kind"] == 2).sum() == 0 and new["known"].tolist() == [2, 3, 4, 5, 6]
    boxes[4] = np.zeros((0, 5))                                          # the camera has nothing in the frame between
    hidden = labels.camera_labels(Cam(), times, boxes, places, still=set(), own=own)
    at = hidden["box"][hidden["kind"] == 2]
    assert len(at) == 1 and np.allclose(labels.agree.centre(at[0, :4]), [124, 500])    # placed where its own boxes say
