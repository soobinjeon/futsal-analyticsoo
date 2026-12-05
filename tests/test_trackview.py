"""Tracking result video end-to-end on synthetic two-camera footage (no YOLO needed)."""
import json
import os

import cv2
import numpy as np
import pytest

from futsal import Court
from futsal.calib import calibtool
from futsal.pipeline import analyze
from futsal.analytics import events
from futsal.pipeline import match
from futsal.detect import person as detect
from futsal.sim import layout, scenario, video

COURT = Court(40, 20)
SCALE = 0.5


def _setup(tmp_path):
    truth = scenario.synthetic_match(COURT, seconds=12, fps=10, seed=7)
    cams = layout.diagonal(COURT, 5).build(layout.HFOV_AVERAGE)
    paths = {}
    for name, cam in cams.items():
        paths[name] = str(tmp_path / f"{name}.mp4")
        video.render(cam, COURT, truth, paths[name], scale=SCALE)
    return truth, cams, paths


def _taps(cam):
    kp = COURT.keypoints()
    uv, ok = cam.project(np.array(list(kp.values())))
    w, h = cam.width * SCALE, cam.height * SCALE
    return {n: [float(u * SCALE), float(v * SCALE)] for n, (u, v), o in zip(kp, uv, ok)
            if o and 0 <= u * SCALE < w and 0 <= v * SCALE < h}


def test_calibtool_page_and_fit(tmp_path):
    _, cams, paths = _setup(tmp_path)
    page = calibtool.make_tap_page(paths["cam1"], 3.0, str(tmp_path / "calib1"), COURT, "cam1")
    html = open(page, encoding="utf-8").read()
    assert "data:image/jpeg;base64," in html and "센터 마크" in html and "__DATA__" not in html
    d = json.loads(html.split("const D = ", 1)[1].split(";\n", 1)[0])
    taps = {"video": d["video"], "at": d["at"], "camera": "cam1", "frame_path": d["frame_path"], "width": d["width"],
            "height": d["height"], "court": d["court"], "taps": _taps(cams["cam1"])}
    (tmp_path / "calib1" / "taps.json").write_text(json.dumps(taps))
    r = calibtool.fit(str(tmp_path / "calib1" / "taps.json"))
    assert r["rms_px"] < 1 and len(r["used"]) >= 6
    assert os.path.exists(tmp_path / "calib1" / "calib.json") and os.path.exists(tmp_path / "calib1" / "check.jpg")
    assert 0.3 < r["framing"]["visible"] <= 1


def test_trackview_end_to_end(tmp_path):
    _, cams, paths = _setup(tmp_path)
    cals = {}
    for name, cam in cams.items():
        out = tmp_path / f"calib_{name}"
        out.mkdir()
        (out / "taps.json").write_text(json.dumps({"at": 3.0, "width": int(cam.width * SCALE), "height": int(cam.height * SCALE),
                                                   "court": [40, 20], "taps": _taps(cam)}))
        calibtool.fit(str(out / "taps.json"))
        cals[name] = match.load_calibration(str(out / "calib.json"))
    out_dir = str(tmp_path / "tv")
    res = analyze.run(paths, cals, {"cam1": (0.0, 0.0), "cam2": (0.0, 0.0)}, start=2.0, duration=6.0, out_dir=out_dir,
                        detector_factory=lambda c: detect.synthetic_detector(video.background(cams[c], COURT, SCALE), video.VEST_TO_TEAM),
                        court=COURT)
    assert res["frames"] == 60
    assert 8 <= res["ids_over_half"] <= 12                      # 10 on the pitch
    from futsal.sim import evaluate
    from futsal.analytics.tracks import PlayerTrack, TrackSet
    truth = scenario.synthetic_match(COURT, seconds=12, fps=10, seed=7)
    window = TrackSet(40, 20, 10, [PlayerTrack(p.id, p.team, p.xy[20:80]) for p in truth.players])
    assert evaluate.id_scores(window, TrackSet.load(os.path.join(out_dir, "tracks.json")))["idf1"] > 0.6     # synthetic baseline 0.53-0.68 over full matches
    cap = cv2.VideoCapture(os.path.join(out_dir, "trackview.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 60 and int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 1920
    tr = json.load(open(os.path.join(out_dir, "tracks.json")))
    assert tr["n_frames"] == 60 and tr["start"] == 2.0
    assert open(os.path.join(out_dir, "events.csv"), encoding="utf-8-sig").readline().startswith("시각(cam1)")
    # second run reuses the cached detections
    res2 = analyze.run(paths, cals, {"cam1": (0.0, 0.0), "cam2": (0.0, 0.0)}, start=2.0, duration=6.0, out_dir=out_dir,
                         detector_factory=lambda c: (_ for _ in ()).throw(AssertionError("should use cache")), court=COURT)
    assert res2["ids"] == res["ids"]


def test_find_events_flags_mid_pitch_breaks_only():
    from futsal.analytics.tracks import PlayerTrack, TrackSet
    n = 100
    a = np.full((n, 2), np.nan); a[:60] = [20, 10]                 # lost in the centre at frame 59
    b = np.full((n, 2), np.nan); b[30:] = [0.5, 10]                # appears on the goal line: a real entry
    c = np.tile([10.0, 10.0], (n, 1))                              # whole window
    ev = events.find_events(TrackSet(40, 20, 10, [PlayerTrack(1, "A", a), PlayerTrack(2, "A", b), PlayerTrack(3, "B", c)]), COURT)
    assert [(e["id"], e["kind"]) for e in ev] == [(1, "lost")]
    # no calibration for the first 4 s and the last 3 s (nobody has a position): those edges are no ID changes
    blind = lambda xy: np.where((np.arange(n) >= 40)[:, None] & (np.arange(n) < 70)[:, None], xy, np.nan)
    ev = events.find_events(TrackSet(40, 20, 10, [PlayerTrack(4, "A", blind(c)), PlayerTrack(5, "B", blind(c + 5))]), COURT)
    assert ev == []
    assert events.find_events(TrackSet(40, 20, 10, []), COURT) == []


def test_analyze_records_its_inputs_for_a_later_render(tmp_path, monkeypatch):
    """analyze() (what the CLI and the service call) puts the videos, calibration folders and court into
    summary["inputs"], so futsal.viz.trackview can render the check video again from the run folder alone."""
    from futsal.detect import reid
    seen = {}
    monkeypatch.setattr(reid, "reid_embedder", lambda: "embedder")
    monkeypatch.setattr(analyze, "run", lambda *a, **kw: seen.update(kw) or {
        "tracker": kw["ids"], "ids": 0, "ids_over_half": 0, "events": 0})
    res = analyze.analyze(["20261008_170919_sync.mp4", "20261008_171122_sync.mp4"], 600, 30, str(tmp_path / "o"))
    inputs = seen["summary"]["inputs"]
    assert list(inputs["videos"]) == ["cam1", "cam2"] and inputs["videos"]["cam1"] == os.path.abspath("20261008_170919_sync.mp4")
    assert [os.path.basename(d) for d in inputs["calib_dirs"]] == ["1008", "1008"] and inputs["court"] == "40x20"
    assert res["out"] == str(tmp_path / "o") and res["files"][0] == str(tmp_path / "o" / "tracks.json")
    with pytest.raises(analyze.InputError, match="개수"):          # bad inputs stop before anything runs
        analyze.analyze(["a.mp4", "b.mp4"], 0, 30, str(tmp_path / "p"), analyze.Options(offsets=[0.0]))


def test_render_run_needs_the_recorded_inputs(tmp_path):
    from futsal.viz import trackview
    (tmp_path / "summary.json").write_text(json.dumps({"offsets": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="inputs"):
        trackview.render_run(str(tmp_path))
    (tmp_path / "summary.json").write_text(json.dumps({"inputs": {"videos": {"cam1": str(tmp_path / "gone.mp4")}}}),
                                           encoding="utf-8")
    with pytest.raises(ValueError, match="gone.mp4"):
        trackview.render_run(str(tmp_path))


def test_draw_skeleton_only_sure_joints():
    from futsal.viz import trackview
    kp = np.full((23, 3), np.nan)
    kp[5], kp[6], kp[11] = (100, 100, 0.9), (140, 100, 0.9), (100, 180, 0.1)      # shoulders sure, a hip unsure
    img = np.zeros((200, 200, 3), np.uint8)
    trackview.draw_skeleton(img, kp, 0.5, (0, 255, 0))
    assert img[50, 60].any()                         # the line between the shoulders, at half scale
    assert not img[70, 50].any()                     # nothing towards the unsure hip
    assert not img[150:, :].any()
    trackview.draw_skeleton(img, np.full((23, 3), np.nan), 1.0, (0, 255, 0))      # no joints: nothing to draw
