"""research/ball3d/show.py: the video to look at the ball's path."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "ball3d"))
import show  # noqa: E402


def test_a_cameras_box_is_coloured_by_where_the_place_comes_from():
    assert show.mark(0, 0) == show.mark(0, 1) == "both"
    assert show.mark(1, 0) == "followed" and show.mark(1, 1) == "unused"         # followed in cam1: cam2's box is not used
    assert show.mark(6, 1) == "tracklet" and show.mark(6, 0) == "unused"
    assert show.mark(4, 1) == "flying" and show.mark(7, 0) == show.mark(8, 1) == "arc" and show.mark(9, 0) == "island"
    assert set(show.KIND.values()) | {"unused"} == set(show.MARKS)


def test_the_nearest_time_and_none_when_it_is_too_far():
    pts = np.array([0.0, 0.033, 0.067, 0.1, 0.5])
    assert show.frame_of(pts, 0.06) == 2 and show.frame_of(pts, -1.0) == 0 and show.frame_of(pts, 9.0) == 4
    assert show.frame_of(pts, 0.3, within=0.005) is None and show.frame_of(pts, 0.101, within=0.005) == 3


def test_frames_are_read_in_order_by_number_and_the_ball_is_cut_out_large(tmp_path):
    path = str(tmp_path / "count.mp4")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (192, 108))
    for i in range(10):
        vw.write(np.full((108, 192, 3), 20 * i, np.uint8))
    vw.release()
    r = show.Reader(path)
    assert [int(round(r.frame(k).mean() / 20)) for k in (0, 3, 3, 4, 8)] == [0, 3, 3, 4, 8]
    img = np.zeros((1080, 1920, 3), np.uint8)
    img[500:520, 1000:1020] = 255
    out, big = show.panel(img, np.array([1000.0, 500, 1020, 520, 0.9]), "both", "cam1")
    assert out.shape == (show.PANEL[1], show.PANEL[0], 3) and big.shape[0] == 2 * show.CUT * show.ZOOM
    mid = big.shape[0] // 2
    assert big[mid, mid].min() > 200 and big[mid, 20].max() < 50                  # the ball in the middle of the cut
    assert show.panel(img, np.full(5, np.nan), None, "cam1")[1].max() == 255 and show.panel(img, np.full(5, np.nan), None, "cam1")[1][mid, mid].max() == 0
