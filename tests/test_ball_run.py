"""analyze --ball-model: the ball chain on each whole video (futsal.ball.run)."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from futsal.pipeline import analyze
from futsal.pipeline import match
from futsal.ball import run as ball_run


def test_retime_uses_the_frame_ultralytics_read():
    """His t = i * stride / fps; Ultralytics' vid_stride keeps frame i * s, whose own timestamp counts. A variable
    frame rate (here frames 0.04 s apart after frame 4) makes the index time drift; the timestamp does not."""
    pts = np.array([0.0, 1, 2, 3, 4, 4.04, 4.08, 4.12, 4.16, 4.2]) / 1.0
    fps, s = 25.0, 2
    t = np.array([0, 1, 2, 3, 4]) * s / fps                      # results 0..4
    assert np.allclose(ball_run.retime(t, fps, s, pts), pts[[0, 2, 4, 6, 8]])
    assert ball_run.stride_for(60.02) == 2 and ball_run.stride_for(30.0) == 1


def test_the_installed_ultralytics_reads_the_frames_retime_takes_it_to_read(tmp_path):
    """Which frames vid_stride keeps is Ultralytics' own business: the installed one keeps 0, stride, 2 * stride, ...
    retime, research/ball3d and training/ball/seq count on that (they took it for stride - 1, 2 * stride - 1, ...
    until 2026-12-06): a ball at 10 m/s is 17 cm further one frame of a 60 fps video later."""
    loaders = pytest.importorskip("ultralytics.data.loaders")
    path = str(tmp_path / "count.mp4")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 64))
    for i in range(12):
        vw.write(np.full((64, 64, 3), 20 * i, np.uint8))             # the picture's grey is the frame's number
    vw.release()
    for stride in (1, 2, 3):
        read = [int(round(float(np.mean(ims[0])) / 20)) for _, ims, _ in loaders.LoadImagesAndVideos(path, vid_stride=stride)]
        assert read == list(range(0, 12, stride))


def test_chain_runs_once_per_video_and_is_re_timed(tmp_path, monkeypatch):
    """Stand-ins for the four steps (same arguments, same CSV columns): detection at 1280 and 1920, merge, the static
    filter for cam2 only, the Kalman track; the track comes back on frame timestamps; a second call reads the cache
    and runs nothing; a cache from before retime took the right frame is re-timed without running a step; a change
    in a step's code runs the chain again."""
    ran = []

    def fake_detect(video, out, offset_s=0.0, stride=1, imgsz=1280, weights="ball", **kw):
        ran.append(("detect", offset_s, stride, imgsz))
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "x1", "y1", "x2", "y2", "conf"])
            for i in range(5):
                w.writerow([round(offset_s + i * stride / 30.0, 4), 10, 10, 20, 20, 0.9])

    def copier(name, track=False):
        def step(*args, **kw):
            ran.append((name,))
            with open(args[0], newline="") as f:
                rows = list(csv.DictReader(f))
            cols = ["t", "status", "x1", "y1", "x2", "y2", "conf", "track_id"] if track else ["t", "x1", "y1", "x2", "y2", "conf"]
            with open(args[-1], "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for r in rows:
                    w.writerow({**r, "status": "detected", "track_id": 1} if track else r)
        return step

    monkeypatch.setattr(ball_run.detect, "detect_video", fake_detect)
    monkeypatch.setattr(ball_run.merge, "merge", copier("merge"))
    monkeypatch.setattr(ball_run.static, "filter_static", copier("static"))
    monkeypatch.setattr(ball_run.kalman, "track_ball", copier("kalman", track=True))
    video = str(tmp_path / "cam2.mp4")
    vw = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
    for _ in range(12):
        vw.write(np.zeros((48, 64, 3), np.uint8))
    vw.release()
    model = tmp_path / "best.pt"
    model.write_bytes(b"weights")
    out = ball_run.ball_track_csv(video, "cam2", str(model), str(tmp_path / "out"))
    assert [r[0] for r in ran] == ["detect", "detect", "merge", "static", "kalman"]
    assert ran[0][1:] == (0.0, 1, 1280) and ran[1][3] == 1920
    with open(out, newline="") as f:
        t = [float(r["t"]) for r in csv.DictReader(f)]
    pts = ball_run.frame_times(video)
    assert np.allclose(t, pts[:5], atol=1e-4)                    # stride 1 at 30 fps: frames 0..4
    ran.clear()
    assert ball_run.ball_track_csv(video, "cam2", str(model), str(tmp_path / "out")) == out
    assert ran == []                                             # cached: nothing ran
    meta = Path(out).parent / "meta.json"
    old = json.loads(meta.read_text(encoding="utf-8"))
    meta.write_text(json.dumps({k: v for k, v in old.items() if k != "retime"}), encoding="utf-8")
    Path(out).write_text("t\n", encoding="utf-8")                # a cache from before retime took the right frame
    assert ball_run.ball_track_csv(video, "cam2", str(model), str(tmp_path / "out")) == out
    with open(out, newline="") as f:
        assert np.allclose([float(r["t"]) for r in csv.DictReader(f)], pts[:5], atol=1e-4)
    assert ran == [] and json.loads(meta.read_text(encoding="utf-8")) == old     # re-timed only: no step ran
    monkeypatch.setattr(ball_run, "STEPS", ball_run.STEPS[:-1] + (ball_run,))     # a step's code changed
    ball_run.ball_track_csv(video, "cam2", str(model), str(tmp_path / "out"))
    assert ("kalman",) in ran
    ran.clear()
    ball_run.ball_track_csv(video, "cam1", str(model), str(tmp_path / "out"))
    assert ("static",) not in ran                                # the static filter is for cam2 only


def test_offsets_come_from_sync_json_for_known_matches(monkeypatch, tmp_path, capsys):
    """Without --offset, two videos of one calibrated match get the offset sync.json implies (the start-aligned copies
    share a clock): 10/8 originals 145.3047 - 21.0476 s, copies 0, an original with a copy the cut of the original;
    unknown videos or the wrong order stay None (0, as before). --offset given wins."""
    assert match.sync_offsets(["20261008_170919.mp4", "20261008_171122.mp4"]) == [0.0, 124.2571]
    assert match.sync_offsets(["20261008_170919_sync.mp4", "20261008_171122_sync.mp4"]) == [0.0, 0.0]
    assert match.sync_offsets(["20261008_170919.mp4", "20261008_171122_sync.mp4"]) == [0.0, 145.3047]
    assert match.sync_offsets(["a.mp4", "b.mp4"]) is None
    assert match.sync_offsets(["20261008_171122.mp4", "20261008_170919.mp4"]) is None
    from futsal.detect import reid
    seen = {}
    monkeypatch.setattr(reid, "reid_embedder", lambda: "embedder")
    monkeypatch.setattr(analyze, "run", lambda *a, **kw: seen.update(offsets=a[2]) or {
        "tracker": "v2", "ids": 0, "ids_over_half": 0, "events": 0})
    analyze.main(["--video", r"C:\v\20261008_170919.mp4", r"C:\v\20261008_171122.mp4", "--start", "600",
                    "--out", str(tmp_path)])
    assert seen["offsets"] == {"cam1": (0.0, 0.0), "cam2": (124.2571, 0.0)} and "sync.json" in capsys.readouterr().out
    analyze.main(["--video", r"C:\v\20261008_170919.mp4", r"C:\v\20261008_171122.mp4", "--start", "600",
                    "--offset", "0", "124.27", "--out", str(tmp_path)])
    assert seen["offsets"]["cam2"] == (124.27, 0.0)
