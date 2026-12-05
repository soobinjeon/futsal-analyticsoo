"""training/ball/gt_more.py: boxes of newer models that the ball ground truth does not have, and the person's answer."""
from training.ball import gt_more

F = ["cam1_f00000_t000.000.jpg", "cam1_f00015_t000.500.jpg", "cam2_f00000_t000.000.jpg", "cam2_f00015_t000.500.jpg"]
GT = {F[0]: (100.0, 100.0, 120.0, 120.0), F[2]: (500.0, 300.0, 516.0, 316.0)}


def test_only_boxes_that_are_not_the_pictures_ball_are_shown():
    models = {"v5": {F[0]: [(101, 101, 121, 121, 0.9), (700, 700, 716, 716, 0.6)], F[1]: [(300, 300, 316, 316, 0.3)]},
              "v6": {F[0]: [(702, 701, 718, 717, 0.8)], F[1]: [(300, 300, 316, 316, 0.7)], F[3]: [(50, 50, 66, 66, 0.9)]}}
    parked = {"cam2": [(58.0, 58.0)]}
    data = gt_more.candidates(models, F, GT, parked, 0.4)
    assert [d["f"] for d in data] == [F[0], F[1]]                    # F[3]'s box is on a parked ball
    first = data[0]["c"]
    assert [c["init"] for c in first] == ["ball", "?"] and first[0]["src"] == gt_more.OLD
    assert first[1]["src"] == "v5 0.60 v6 0.80"                      # the two models' boxes are one
    assert [c["src"] for c in data[1]["c"]] == ["v6 0.70"]           # v5's box there is under the floor


def review(file, cands, added=()):
    return {"file": file, "seen": True, "cands": cands, "added": [list(p) for p in added]}


def cand(i, box, label):
    return {"id": i, "box": list(box), "src": "", "label": label}


def test_the_answer_changes_one_ball_a_picture():
    new = (300.0, 300.0, 316.0, 316.0)
    answers = [
        review(F[1], [cand(1001, new, "ball")]),                                               # no ball before: added
        review(F[0], [cand(1, GT[F[0]], "ball"), cand(1002, (700, 700, 716, 716), "ball")]),   # the old one stays
        review(F[2], [cand(1, GT[F[2]], "not"), cand(1003, (40, 40, 56, 56), "?")]),           # taken out, one left open
        review(F[3], [cand(1004, (10, 10, 20, 20), "not")], added=[(900, 500)]),               # a click: sized like the balls near it
    ]
    change, notes = gt_more.merged(answers, GT)
    assert change[F[1]] == (new, gt_more.HOW) and F[0] not in change and change[F[2]] == (None, "")
    box, how = change[F[3]]
    assert how == "추가(크기 추정)" and abs((box[0] + box[2]) / 2 - 900) < 1e-6 and abs((box[2] - box[0]) - 16) < 1e-6
    assert len(notes) == 2 and any("'?'" in n for n in notes) and any("stays" in n for n in notes)
