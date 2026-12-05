"""research/inview/look.py: the recording's appearance head."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "inview"))
import look  # noqa: E402


def _run(rng, n=60):
    """Three people in every frame of one camera. The first 4 numbers of their vectors are the same loud noise for
    all; a quiet fifth to seventh number says who it is."""
    reid, group, k = [], [], []
    for f in range(n):
        for g in range(3):
            v = np.r_[rng.normal(0, 1.0, 4), np.eye(3)[g] * 0.5 + rng.normal(0, 0.05, 3)]
            reid.append(v / np.linalg.norm(v)), group.append(g), k.append(f)
    m = len(k)
    return {"reid": np.array(reid, np.float32), "group": np.array(group), "cam": np.zeros(m, int), "k": np.array(k),
            "clean": np.ones(m, bool), "team": np.zeros(m, int)}


def test_moments_need_two_groups_with_enough_clean_boxes():
    d = _run(np.random.default_rng(0), n=10)
    assert look.moments(d) == [[0, 1, 2]] * 10
    d["clean"][d["group"] == 2] = False
    assert look.moments(d) == [[0, 1]] * 10
    d["clean"][d["group"] == 1] = False
    assert look.moments(d) == []


def test_auc_and_apply():
    assert look.auc(np.array([0.9, 0.8]), np.array([0.1, 0.2, 0.3])) == 1.0
    assert look.auc(np.array([0.1]), np.array([0.9])) == 0.0
    head = {"w1": np.eye(3, dtype=np.float32), "b1": np.zeros(3, np.float32), "w2": np.eye(3, dtype=np.float32), "b2": np.zeros(3, np.float32)}
    out = look.apply(head, np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(out, [[0.6, 0.8, 0.0], [0.0, 0.0, 0.0]])              # unit length; no vector stays no vector


def test_the_head_learns_what_tells_the_people_of_one_moment_apart(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(look, "STEPS", 300)
    rng = np.random.default_rng(0)
    d, held = _run(rng), _run(rng)
    head = look.train([d], log=lambda *_: None)
    before = look.tell_apart(held, held["reid"], np.random.default_rng(1), n=2000)[0]
    after = look.tell_apart(held, look.apply(head, held["reid"]), np.random.default_rng(1), n=2000)[0]
    assert before < 0.8 and after > 0.97
