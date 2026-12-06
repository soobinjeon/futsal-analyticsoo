"""research/ball3d/colour.py: the chain's stretches that have the ball's colour."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "ball3d"))
import colour  # noqa: E402

YELLOW = (20, 36)


def patch(hsv, size=12):
    return cv2.cvtColor(np.full((size, size, 3), hsv, np.uint8), cv2.COLOR_HSV2BGR)


def test_a_yellow_box_is_coloured_and_a_white_one_is_not():
    assert colour.coloured(patch((28, 200, 220)), YELLOW) == 1.0
    assert colour.coloured(patch((28, 20, 240)), YELLOW) == 0.0          # white: no saturation
    assert colour.coloured(patch((60, 200, 200)), YELLOW) == 0.0         # grass
    assert colour.coloured(np.zeros((0, 4, 3), np.uint8), YELLOW) == 0.0


def test_rows_of_the_colour_are_kept_and_still_follow_within_a_stretch():
    #          ball: blurred once   | a shoe, yellow once      | another stretch
    is_ball = np.array([1, 1, 0, 1,   0, 0, 1, 0, 0, 0,          1, 1], bool)
    linked = np.array([0, 1, 1, 1,    0, 1, 1, 1, 1, 1,          0, 1], bool)
    k, follows = colour.keep(is_ball, linked)
    assert k.tolist() == is_ball.tolist()
    assert follows.tolist() == [False, True, True, False, False, True]


def test_shares_reads_the_boxes_of_the_right_frames(tmp_path):
    path = str(tmp_path / "v.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for k in range(6):
        frame = np.full((48, 64, 3), (40, 120, 40), np.uint8)
        if k == 4:
            frame[10:22, 20:32] = patch((28, 220, 230))[0, 0]
        out.write(frame)
    out.release()
    boxes = np.array([[20, 10, 31, 21, 0.4]] * 2, float)
    got = colour.shares(path, np.array([2, 4]), boxes, YELLOW)
    assert got[0] == 0.0 and got[1] > 0.8
