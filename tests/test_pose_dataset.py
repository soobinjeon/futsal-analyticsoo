"""training/pose: the picture around a box, its label line, and the scoring arithmetic."""
import numpy as np

from training.pose import dataset, eval as pose_eval


def test_crop_keeps_the_person_centred_and_whole():
    box = [100.0, 200.0, 140.0, 300.0]                           # 40 x 100 px
    M = dataset.crop_matrix(box)
    corners = np.array([[100, 200], [140, 300]]) * M[0, 0] + M[:, 2]
    assert np.allclose(corners.mean(0), [dataset.W / 2, dataset.H / 2])
    assert np.isclose(corners[1, 1] - corners[0, 1], dataset.H / dataset.PAD)      # the height fills the picture / PAD
    assert corners.min() >= 0 and corners[1, 0] <= dataset.W


def test_label_line_drops_hidden_joints():
    box = [100.0, 200.0, 140.0, 300.0]
    M = dataset.crop_matrix(box)
    kp = np.column_stack([np.full(23, 120.0), np.linspace(205, 295, 23), np.ones(23)])
    vis = np.ones(23, int)
    vis[[9, 15]] = 0                                             # hidden: outside the mask
    vis[3] = -1
    v = np.array(dataset.label_line(box, kp, vis, M).split(), float)
    assert len(v) == 5 + 23 * 3 and v[0] == 0
    k = v[5:].reshape(23, 3)
    assert (k[[3, 9, 15]] == 0).all() and (k[[0, 1, 22], 2] == 2).all()
    assert np.allclose(k[0, :2] * [dataset.W, dataset.H], kp[0, :2] * M[0, 0] + M[:, 2], atol=1e-3)
    assert len(dataset.FLIP) == 23 and sorted(dataset.FLIP) == list(range(23))
    assert all(dataset.FLIP[dataset.FLIP[j]] == j for j in range(23))


def test_score_uses_seen_joints_only():
    ref = np.zeros((2, 23, 2))
    ref[:, :, 1] = np.arange(23) * 10
    pred = np.concatenate([ref, np.ones((2, 23, 1))], 2).astype(np.float32)
    seen = np.ones((2, 23), bool)
    seen[:, 15] = False
    pred[:, 15, :2] += 500                                       # far off, but the reference does not see it
    pred[:, 15, 2] = 0.1
    pred[0, 0, 0] += 20                                          # the nose of the first person: 0.1 box heights
    m = pose_eval.score(pred, ref, seen, np.array([200.0, 200.0]))
    assert m["no_person"] == 0 and m["groups"]["ankles"]["joints"] == 2 and m["groups"]["ankles"]["median"] == 0
    assert m["groups"]["head"]["median"] == 0 and m["groups"]["head"]["within_0.05"] == 0.9
    assert m["seen_auc"] == 1.0
    pred[1] = np.nan
    assert pose_eval.score(pred, ref, seen, np.array([200.0, 200.0]))["no_person"] == 0.5
