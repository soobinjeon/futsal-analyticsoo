"""research/prelabel/chains.py on made-up clips: what gets joined and what is refused."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "prelabel"))
import chains  # noqa: E402


def camera(people: dict, frames: range, t0: float, pair_to: dict | None = None):
    """Rows of one camera: people = {track: (x of its box, frames it is in)}; pair_to[track] = (row offset rule) is
    filled in by clip() below."""
    track, frame, box = [], [], []
    for f in frames:
        for tr, (x, when) in people.items():
            if f in when:
                track.append(tr), frame.append(f), box.append([x, 100, x + 40, 200])
    n = len(track)
    return {"track": np.array(track), "frame": np.array(frame), "t": t0 + np.array(frame) / 10, "box": np.array(box, float),
            "court": np.ones(n, bool), "pair": np.full(n, -1)}


def clip(start: float, cam1: dict, cam2: dict, same: dict, frames=range(100)):
    """same: {cam1 track: cam2 track} of the players both cameras see (paired in every frame both tracks are in)."""
    a, b = camera(cam1, frames, start), camera(cam2, frames, start)
    for i in range(len(a["track"])):
        other = same.get(int(a["track"][i]))
        j = np.flatnonzero((b["track"] == other) & (b["frame"] == a["frame"][i])) if other is not None else []
        if len(j):
            a["pair"][i], b["pair"][j[0]] = j[0], i
    return {"window": f"{start:g}-10", "window_cam1_s": [start, start + 10]}, {"cam1": a, "cam2": b}


def test_cameras_and_next_clip_join():
    every = range(100)
    c0 = clip(0, {1000: (100, every), 2000: (400, every)}, {5000: (800, every), 6000: (1200, every)}, {1000: 5000, 2000: 6000})
    c1 = clip(10, {7000: (100, every), 8000: (400, every)}, {9000: (800, every)}, {7000: 9000})
    ch = chains.Chains([c0, c1])
    made = ch.build()
    got = sorted(sorted(m) for m in ch.chains())
    assert made["next clip"] == 3 and made["cameras"] == 2 and not ch.refused      # the third pair is joined already
    assert got == [[(0, "cam1", 1000), (0, "cam2", 5000), (1, "cam1", 7000), (1, "cam2", 9000)],
                   [(0, "cam1", 2000), (0, "cam2", 6000), (1, "cam1", 8000)]]


def test_track_that_changes_person_is_refused():
    # cam1 track 1000 is one player for 50 frames and then another: cam2 has them as 5000 and 6000, both all along
    every = range(100)
    meta, cams = clip(0, {1000: (100, every)}, {5000: (800, every), 6000: (1200, every)}, {})
    a, b = cams["cam1"], cams["cam2"]
    for i in range(len(a["track"])):
        other = 5000 if a["frame"][i] < 50 else 6000
        j = np.flatnonzero((b["track"] == other) & (b["frame"] == a["frame"][i]))[0]
        a["pair"][i], b["pair"][j] = j, i
    ch = chains.Chains([(meta, cams)])
    ch.links = lambda: [(50.0, (0, "cam1", 1000), (0, "cam2", 5000), "cameras"), (50.0, (0, "cam1", 1000), (0, "cam2", 6000), "cameras")]
    ch.build()
    assert len(ch.refused) == 1 and len(ch.chains()) == 2
    # and the real rule does not make either link: neither partner has 80 % of the paired frames
    assert chains.Chains([(meta, cams)]).build()["cameras"] == 0


def test_no_link_across_an_ambiguous_clip_border():
    # two people overlap at the border: nobody is joined to the next clip
    every = range(100)
    c0 = clip(0, {1000: (100, every), 2000: (110, every)}, {}, {})
    c1 = clip(10, {7000: (100, every), 8000: (110, every)}, {}, {})
    ch = chains.Chains([c0, c1])
    assert ch.build()["next clip"] == 0 and len(ch.chains()) == 4
