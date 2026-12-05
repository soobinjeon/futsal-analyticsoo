"""research/inview/ident.py: the groups of one person that are never seen at the same time become one person."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "inview"))
import ident  # noqa: E402

RED, BLUE, REDDISH = (1.0, 0.0), (0.0, 1.0), (0.98, 0.2)          # REDDISH is 0.02 from RED


def _game(groups: dict):
    """groups: {group: (camera, x on the court, frames, head vector, ReID vector)}; one clean box per frame, y = 5."""
    rows = {"cam1": [], "cam2": []}
    for g, (cam, x, frames, look, reid) in groups.items():
        rows[cam] += [(f, x, g, look, reid) for f in frames]
    cams, group, vec = {}, {}, {}
    for cam, r in rows.items():
        cams[cam] = SimpleNamespace(k=np.array([q[0] for q in r], int), xy=np.array([(q[1], 5.0) for q in r], float).reshape(-1, 2),
                                    in_court=np.ones(len(r), bool), reid=np.array([q[4] for q in r], float).reshape(-1, 2))
        group[cam] = np.array([q[2] for q in r], int)
        vec[cam] = np.array([q[3] for q in r], float).reshape(-1, 2)
    return cams, group, vec


def _who(groups: dict):
    cams, group, vec = _game(groups)
    person, made = ident.people(cams, group, vec)
    return {g: int(person[groups[g][0]][group[groups[g][0]] == g][0]) for g in groups}, made


def test_a_person_who_comes_back_is_one_person():
    who, made = _who({0: ("cam1", 3.0, range(0, 40), RED, RED), 1: ("cam1", 9.0, range(100, 140), RED, RED),
                      2: ("cam1", 12.0, range(0, 140), BLUE, BLUE)})
    assert who[0] == who[1] == 0 and who[2] == 2
    assert [(a, b) for a, b, *_ in made] == [(0, 1)]


def test_three_pieces_of_one_person_become_one():
    who, made = _who({0: ("cam1", 3.0, range(0, 40), RED, RED), 1: ("cam2", 9.0, range(100, 140), RED, RED),
                      2: ("cam1", 5.0, range(200, 240), REDDISH, RED), 3: ("cam1", 12.0, range(0, 240), BLUE, BLUE)})
    assert who[0] == who[1] == who[2] != who[3] and len(made) == 2


def test_two_groups_in_one_camera_at_the_same_time_stay_two():
    who, made = _who({0: ("cam1", 3.0, range(0, 40), RED, RED), 1: ("cam1", 3.5, range(40 - ident.CLASH, 80), RED, RED)})
    assert who[0] != who[1] and not made
    who, _ = _who({0: ("cam1", 3.0, range(0, 40), RED, RED), 1: ("cam1", 3.5, range(41 - ident.CLASH, 80), RED, RED)})
    assert who[0] == who[1]                                        # a few frames of overlap are the tracker's doing


def test_two_groups_far_apart_at_the_same_time_stay_two():
    # one in each camera in the same frames: over APART metres from each other they are two people, near they can be one
    who, _ = _who({0: ("cam1", 3.0, range(0, 40), RED, RED), 1: ("cam2", 3.0 + ident.APART + 1, range(0, 40), RED, RED)})
    assert who[0] != who[1]
    who, _ = _who({0: ("cam1", 3.0, range(0, 40), RED, RED), 1: ("cam2", 4.0, range(0, 40), RED, RED)})
    assert who[0] == who[1]


def test_the_reid_vectors_can_say_two():
    # the head was never taught these two apart and puts them on one spot; the pipeline's ReID vectors differ
    who, made = _who({0: ("cam1", 3.0, range(0, 40), RED, RED), 1: ("cam1", 9.0, range(100, 140), RED, BLUE)})
    assert who[0] != who[1] and not made


def test_no_merge_when_somebody_who_is_surely_another_person_is_as_alike():
    # 1 and 2 are seen together, so they are two people, and both look like 0: whose earlier piece 0 is cannot be told
    who, made = _who({0: ("cam1", 3.0, range(0, 40), RED, RED), 1: ("cam1", 9.0, range(100, 140), RED, RED),
                      2: ("cam1", 15.0, range(100, 140), REDDISH, RED)})
    assert len(set(who.values())) == 3 and not made
    who, _ = _who({0: ("cam1", 3.0, range(0, 40), RED, RED), 1: ("cam1", 9.0, range(100, 140), RED, RED),
                   2: ("cam1", 15.0, range(100, 140), BLUE, BLUE)})
    assert who[0] == who[1] != who[2]


def test_groups_with_few_clean_boxes_are_left_alone():
    who, made = _who({0: ("cam1", 3.0, range(0, 40), RED, RED), 1: ("cam1", 9.0, range(100, 100 + ident.MIN_N - 1), RED, RED)})
    assert who[0] != who[1] and not made


def test_frames_together_are_counted_per_piece_and_not_summed_over_a_person():
    # 2 overlaps each of the two earlier pieces for three frames (one tracklet handing over to the next, twice)
    who, made = _who({0: ("cam1", 3.0, range(0, 41), RED, RED), 1: ("cam1", 3.0, range(41, 81), RED, RED),
                      2: ("cam1", 3.2, [*range(38, 44), *range(100, 120)], RED, RED)})
    assert who[0] == who[1] == who[2] and len(made) == 2


def test_a_merged_person_is_another_person_than_whoever_a_part_was_seen_with():
    # 0 and 1 are one person; 2 was seen together with 1, so it is not that person although it never met 0
    who, made = _who({0: ("cam1", 3.0, range(0, 40), RED, RED), 1: ("cam1", 3.0, range(100, 140), RED, RED),
                      2: ("cam1", 15.0, range(100, 140), BLUE, BLUE), 3: ("cam1", 9.0, range(200, 240), BLUE, BLUE)})
    assert who[0] == who[1] and who[2] == who[3] and who[0] != who[2]
