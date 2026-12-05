"""training/person/dataset.py on pre-label rows: who is a person, what is painted."""
import numpy as np

from training.person.dataset import GREY, frame_labels, paint


def test_only_what_both_labellers_have_is_a_person():
    box = np.array([[0, 0, 10, 20], [20, 0, 30, 20], [40, 0, 50, 20], [60, 0, 70, 20], [80, 0, 90, 20]], np.float32)
    d = {"src": np.array([0, 0, 2, 1, 0]), "track": np.array([5000, -1, 7000, 8000, 9000]), "box": box,
         "low_box": np.array([[100, 0, 110, 20], [200, 0, 210, 20]], np.float32)}
    people, others = frame_labels(d, [0, 1, 2, 3], [1])
    assert people.tolist() == box[[0, 2]].tolist()                 # a sure box with a SAM 3 person, a weak box with one
    assert others.tolist() == [*box[[1, 3]].tolist(), [200, 0, 210, 20]]       # box alone, SAM 3 alone, weak box alone
    people, others = frame_labels(d, [4], [])
    assert len(people) == 1 and others.shape == (0, 4)


def test_paint_leaves_the_people_alone():
    img = np.zeros((100, 100, 3), np.uint8)
    share = paint(img, np.array([[30, 30, 60, 60]], float), np.array([[10, 10, 50, 50]], float))
    assert (img[20, 20] == GREY).all() and (img[40, 40] == 0).all() and (img[70, 70] == 0).all()
    assert abs(share - (40 * 40 - 20 * 20) / 100 ** 2) < 1e-9
    assert paint(img, np.zeros((0, 4)), np.zeros((0, 4))) == 0.0
