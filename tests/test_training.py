"""training/: the model registry writer, registering a model, the scorers' counting and the ball dataset builder."""
import shutil
import tomllib

import cv2
import numpy as np
import pytest

from futsal import models, paths


@pytest.fixture
def registry_copy(tmp_path, monkeypatch):
    reg = tmp_path / "models.toml"
    shutil.copy(paths.repo() / "configs" / "models.toml", reg)
    monkeypatch.setenv("FUTSAL_MODEL_REGISTRY", str(reg))
    monkeypatch.setenv("FUTSAL_MODELS", str(tmp_path / "models"))
    return reg


def test_write_registry_round_trips_and_keeps_the_header(registry_copy):
    from training.common import write_registry
    before = registry_copy.read_text(encoding="utf-8")
    write_registry(models.registry())
    after = registry_copy.read_text(encoding="utf-8")
    assert tomllib.loads(after) == tomllib.loads(before)
    assert after.split("\n[")[0] == before.split("\n[")[0]          # the comment block on top


def test_register_copies_the_weights_and_points_the_entry_at_them(registry_copy, tmp_path):
    from training.common import register
    run = tmp_path / "run" / "weights"
    run.mkdir(parents=True)
    (run / "best.pt").write_bytes(b"weights")
    (tmp_path / "run" / "results.csv").write_text("epoch\n1\n")
    dest = register("ball_test", run / "best.pt", "ball", "ball_t1", "학습 run", "note", {"f1": 0.9},
                    extra_files=[tmp_path / "run" / "results.csv", tmp_path / "run" / "missing.toml"], log=lambda m: None)
    assert dest == tmp_path / "models" / "ball" / "ball_t1" / "best.pt" and dest.read_bytes() == b"weights"
    assert (dest.parent / "results.csv").exists() and (dest.parent / "metrics.json").exists()
    e = models.registry()["ball_test"]
    assert e["file"] == "ball/ball_t1/best.pt" and e["sha256"] == models.sha256(dest) and e["note"] == "note"
    assert e["source"].startswith("학습 run (")
    assert models.resolve("ball_test") == str(dest)
    assert "ball" in models.registry()                                # other entries kept


def test_ball_score_counts_like_result_v3s():
    from training.ball.eval import drop_parked, score
    files = ["cam1_a.jpg", "cam1_b.jpg", "cam2_c.jpg"]
    gt = {"cam1_a.jpg": (100, 100, 120, 120), "cam2_c.jpg": (50, 50, 70, 70)}
    preds = {"cam1_a.jpg": [(101, 101, 121, 121, 0.9), (102, 100, 122, 120, 0.8), (400, 400, 420, 420, 0.2)],
             "cam1_b.jpg": [(10, 10, 30, 30, 0.5)],                    # a frame without a ball: false
             "cam2_c.jpg": [(500, 500, 520, 520, 0.7)]}               # misses the ball
    s = score(files, gt, preds)
    assert (s["gt"], s["matched"], s["missed"], s["false"]) == (2, 1, 1, 3)    # the 0.2 box is below 0.25
    parked = {"cam2": [(510.0, 510.0)]}                               # a spare ball off the court is no error
    assert score(files, gt, drop_parked(preds, parked))["false"] == 2


def test_person_marks_ignore_boxes_on_nonplayers():
    from training.person.eval import mark, summarize
    gt = [(0, 0, 10, 20, 1, 1), (100, 0, 110, 20, 2, 1), (200, 0, 210, 20, 11, 2)]   # two players, one nonplayer
    preds = np.array([[0, 0, 10, 20, 0.9], [0, 1, 10, 21, 0.8], [200, 0, 210, 20, 0.7], [300, 0, 310, 20, 0.05]])
    marks = mark(preds, gt)
    assert [k for _, k in marks] == ["tp", "fp", "ignore", "fp"]
    s = summarize(marks, 2)
    assert s["conf0.1"] == {"tp": 1, "fp": 1, "missed": 1, "precision": 0.5, "recall": 0.5, "f1": 0.5}


def test_ball_dataset_repeats_ours_and_resizes_public_frames(tmp_path, monkeypatch):
    from training.ball.dataset import build
    monkeypatch.setenv("FUTSAL_DATA", str(tmp_path))
    ours, rf = tmp_path / "datasets" / "ball" / "sources" / "ours", tmp_path / "datasets" / "rf"
    for split in ("train", "val"):
        (ours / "images" / split).mkdir(parents=True)
        (ours / "labels" / split).mkdir(parents=True)
        cv2.imwrite(str(ours / "images" / split / "f1.jpg"), np.zeros((72, 128, 3), np.uint8))
        (ours / "labels" / split / "f1.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    for split in ("train", "valid"):
        (rf / split / "images").mkdir(parents=True)
        (rf / split / "labels").mkdir(parents=True)
        cv2.imwrite(str(rf / split / "images" / "x.jpg"), np.zeros((128, 128, 3), np.uint8))
        (rf / split / "labels" / "x.txt").write_text("0 0.2 0.2 0.1 0.1\n")
    cfg = {"dataset": {"name": "t", "sources": [
        {"path": "ball/sources/ours", "prefix": "ours", "repeat_train": 3},
        {"path": str(rf), "layout": "roboflow", "prefix": "rf", "resize": [128, 72]}]}}
    data = build(cfg, log=lambda m: None)
    out = data.parent
    assert sorted(p.name for p in (out / "images" / "train").iterdir()) == ["ours_f1_r0.jpg", "ours_f1_r1.jpg", "ours_f1_r2.jpg", "rf_x.jpg"]
    assert sorted(p.name for p in (out / "images" / "val").iterdir()) == ["ours_f1.jpg", "rf_x.jpg"]
    assert cv2.imread(str(out / "images" / "train" / "rf_x.jpg")).shape[:2] == (72, 128)
    assert (out / "labels" / "train" / "rf_x.txt").read_text() == "0 0.2 0.2 0.1 0.1\n"
    assert "nc: 1" in data.read_text()
    with pytest.raises(FileNotFoundError, match="원본"):
        build({"dataset": {"name": "t", "sources": [{"path": "nowhere", "prefix": "n"}]}}, log=lambda m: None)
