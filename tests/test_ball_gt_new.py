"""training/ball/gt_new.py: pictures for more ball ground truth, the page's answer, and what eval.load_gt counts."""
import json

import numpy as np

from training.ball import eval as score
from training.ball import gt_new


def test_picture_names_read_as_the_other_tools_read_them():
    f = gt_new.picture("cam1", 2760.5)
    assert f == "cam1_f082815_t2760.500.jpg"
    assert int(f.split("_")[1][1:]) == 82815                         # game.picture_results, score.cut_frames
    assert float(f.rsplit("_t", 1)[1][:-4]) == 2760.5                # gt_more, gt_new merge
    assert gt_new.stretches("2760-2910,3450-3600") == [(2760.0, 2910.0), (3450.0, 3600.0)]


def test_nearest_frame():
    t = np.array([0.0, 0.033, 0.067, 0.1])
    assert [gt_new.nearest(t, x) for x in (-1.0, 0.02, 0.056, 0.09, 5.0)] == [0, 1, 2, 3, 3]


def test_a_clicked_ball_is_sized_like_the_balls_at_that_height():
    y = np.linspace(200, 1000, 50)
    s = 6 + 0.02 * y
    boxes = np.stack([np.full(50, 500.0) - s / 2, y - s / 2, np.full(50, 500.0) + s / 2, y + s / 2, np.ones(50)], 1)
    a, b = gt_new.size_line(boxes)
    assert abs(a - 6) < 1e-6 and abs(b - 0.02) < 1e-6
    assert gt_new.size_line(boxes[:5])[1] == 0.0                     # too few: one size


def test_cells_where_candidates_stay():
    still = np.array([[100, 100, 110, 110, 0.5]])
    cands = {k: np.vstack([still, [[20 * k, 300, 20 * k + 10, 310, 0.6]]]) for k in range(10)}
    cands[3] = np.zeros((0, 5))                                      # gone in one frame: still most of them
    cells = gt_new.staying(cands, list(range(10)))
    assert len(cells) == 1 and abs(cells[0][0] - 102) <= 6 and abs(cells[0][1] - 102) <= 6


def test_candidates_are_read_by_result_number(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text("t,x1,y1,x2,y2,conf\n0.0,,,,,\n0.0333,1,2,3,4,0.5\n0.0333,5,6,7,8,0.05\n0.0667,9,9,19,19,0.9\n", encoding="utf-8")
    got = gt_new.read_candidates(str(p), {1, 2}, 0.1)
    assert sorted(got) == [1, 2] and got[1].tolist() == [[1, 2, 3, 4, 0.5]] and got[2][0, 4] == 0.9


def test_the_answer_and_what_is_counted(tmp_path):
    (tmp_path / "images").mkdir()
    names = [gt_new.picture(c, t) for c in ("cam1", "cam2") for t in (10.0, 10.5)]
    for f in names:
        (tmp_path / "images" / f).write_bytes(b"")
    answer = [
        {"file": names[0], "seen": True, "ball": [100, 100, 116, 116], "how": "경로(두 카메라)", "unclear": False},
        {"file": names[1], "seen": True, "ball": None, "how": "공 없음", "unclear": False},
        {"file": names[2], "seen": True, "ball": None, "how": "직접 클릭", "unclear": True},
        {"file": names[3], "seen": False, "ball": [5, 5, 15, 15], "how": "경로(cam2만)", "unclear": False},
    ]
    (tmp_path / "a.json").write_text(json.dumps(answer), encoding="utf-8")
    gt_new.merge([str(tmp_path), str(tmp_path / "a.json")])
    assert not (tmp_path / "gt.csv").exists()                        # without --write nothing is written
    gt_new.merge([str(tmp_path), str(tmp_path / "a.json"), "--write"])
    files, gt = score.load_gt(tmp_path)
    assert files == [names[0], names[1]]                             # unclear and not looked at are left out
    assert gt == {names[0]: (100.0, 100.0, 116.0, 116.0)}


def test_pages_are_written_again_from_their_data(tmp_path):
    pages = [{"file": "label_10.html", "meta": {"title": "x 10-20 s", "name": "label_x_10", "size": {"cam1": [10, 0], "cam2": [10, 0]},
                                                "w": 1920, "h": 1080, "static": []},
              "data": [{"f": gt_new.picture("cam1", 10.0), "cam": "cam1", "t": 10.0, "pb": None, "src": "", "c": []}]}]
    (tmp_path / gt_new.PAGES).write_text(json.dumps(pages), encoding="utf-8")
    gt_new.write_pages(tmp_path)
    html = (tmp_path / "label_10.html").read_text(encoding="utf-8")
    assert "__DATA__" not in html and "__META__" not in html and "label_x_10" in html and "cam1_f000300_t0010.000.jpg" in html


def test_the_paths_box_goes_onto_the_candidate_of_the_pictures_own_frame():
    pb = [100.0, 100.0, 116.0, 116.0]
    C = np.array([[108, 102, 124, 118, 0.4], [104, 100, 120, 116, 0.7], [300, 300, 316, 316, 0.9]], float)
    assert gt_new.snap(pb, C) == ([104.0, 100.0, 120.0, 116.0], True)       # the best near one, not the far one
    assert gt_new.snap(pb, C[2:]) == (pb, False)
    assert gt_new.snap(pb, np.zeros((0, 5))) == (pb, False)
    assert gt_new.snap(pb, np.array([[100.5, 100, 116.5, 116, 0.5]])) == ([100.5, 100.0, 116.5, 116.0], False)  # its own box
