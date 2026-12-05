"""research/inview/suggest.py: the pre-labels' SAM 3 tracklets against the in-view linker's people."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "inview"))
import suggest  # noqa: E402


def test_a_run_box_gets_the_track_of_the_same_detector_box_in_the_clip_file():
    # the clip file holds the run's detector boxes (src 0) and SAM 3's own boxes (src 1): only the first are looked up
    d = {"t": np.array([1.0, 1.0, 1.1, 1.1]), "box": np.array([[10, 20, 30, 80], [50, 20, 70, 80], [11, 20, 31, 80], [90, 20, 99, 80]], float),
         "src": np.array([0, 0, 0, 1]), "track": np.array([7000, -1, 7000, 8000])}
    run_t, run_box = np.array([1.0, 1.0, 1.1, 1.2]), np.array([[10, 20, 30, 80], [50, 20, 70, 80], [11, 20, 31, 80], [90, 20, 99, 80]], float)
    assert suggest.on_tracks(run_t, run_box, d).tolist() == [7000, -1, 7000, -1]


def test_boxes_in_no_person_or_on_no_track_are_not_counted():
    n = suggest.tracklet_people(np.array([5, 5, 5, -1, 6]), np.array([2, 2, -1, 2, 3]))
    assert n == {5: Counter({2: 2}), 6: Counter({3: 1})}


def test_a_tracklet_gets_the_person_most_of_its_boxes_belong_to():
    assert suggest.suggestion(Counter({2: 95, 3: 5})) == 2
    assert suggest.suggestion(Counter({2: 80, 3: 20})) is None          # under SHARE: two people, or a link is wrong
    assert suggest.suggestion(Counter({2: suggest.MIN_BOXES - 1})) is None


def test_a_second_person_is_one_with_enough_boxes_whatever_its_share():
    # SAM 3 followed the goalkeeper for 840 boxes and another player for the last 59: 6 % of the track, and a swap
    total = Counter({6: 9000, 4: 9000})
    assert suggest.second(Counter({6: 840, 4: 59}), total) == [(4, 59)]
    assert suggest.second(Counter({6: 840, 4: suggest.SECOND - 1}), total) == []


def test_a_piece_of_the_same_person_is_not_a_second_person():
    # the linker left 23 boxes of the goalkeeper bending down as a group of their own: it exists on this tracklet only
    assert suggest.second(Counter({48: 359, 5054: 23}), Counter({48: 9000, 5054: 24})) == []
    assert suggest.second(Counter({48: 359, 5054: 23}), Counter({48: 9000, 5054: 46})) == [(5054, 23)]


def test_people_of_a_few_boxes_count_as_nobody():
    person = {"cam1": np.array([1] * 15 + [2] * 3 + [-1]), "cam2": np.array([1] * 5 + [2] * 3)}
    big = suggest.big_people(person)
    assert set(big["cam1"].tolist()) == {1, -1} and set(big["cam2"].tolist()) == {1, -1}   # 1 has 20 boxes over both cameras
