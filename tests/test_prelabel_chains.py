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
    # two people nearly on top of each other at the border (IoU 0.78): nobody is joined to the next clip
    every = range(100)
    c0 = clip(0, {1000: (100, every), 2000: (105, every)}, {}, {})
    c1 = clip(10, {7000: (100, every), 8000: (105, every)}, {}, {})
    ch = chains.Chains([c0, c1])
    assert ch.build()["next clip"] == 0 and len(ch.chains()) == 4
    # side by side with some overlap (IoU 0.33): each goes on as itself
    c0 = clip(0, {1000: (100, every), 2000: (120, every)}, {}, {})
    c1 = clip(10, {7000: (100, every), 8000: (120, every)}, {}, {})
    ch = chains.Chains([c0, c1])
    assert ch.build()["next clip"] == 2 and sorted(sorted(m) for m in ch.chains()) == [[(0, "cam1", 1000), (1, "cam1", 7000)],
                                                                                         [(0, "cam1", 2000), (1, "cam1", 8000)]]


def test_flagged_tracklet_stays_alone():
    # build.py's track check put cam1 track 1000 on the list: it is linked to nothing, the rest as before
    every = range(100)
    meta, cams = clip(0, {1000: (100, every), 2000: (400, every)}, {5000: (800, every), 6000: (1200, every)}, {1000: 5000, 2000: 6000})
    for d in cams.values():
        d["look"] = np.where(d["track"] == 1000, chains.TRACK_BIT, 0).astype(np.uint8)
    ch = chains.Chains([(meta, cams)])
    assert ch.build()["cameras"] == 1
    assert sorted(sorted(m) for m in ch.chains()) == [[(0, "cam1", 1000)], [(0, "cam1", 2000), (0, "cam2", 6000)], [(0, "cam2", 5000)]]


def test_two_tracks_on_one_person_are_not_two_people():
    from build import together, two_people
    # the other camera: 5000 all along, 6000 a second track on the same person, 7000 somebody else, 8000 no detector box
    step = np.r_[np.arange(40), np.arange(20, 40), np.arange(40), np.arange(40)]
    track = np.r_[np.full(40, 5000), np.full(20, 6000), np.full(40, 7000), np.full(40, 8000)]
    box = np.r_[np.tile([100., 100, 140, 200], (40, 1)), np.tile([104., 100, 144, 200], (20, 1)), np.tile([400., 100, 440, 200], (40, 1)),
                np.tile([0., 0, 800, 60], (40, 1))]
    src = np.r_[np.zeros(100, np.uint8), np.ones(40, np.uint8)]
    apart = together(track, step, box, src)
    assert apart[frozenset((5000, 6000))] == 0 and apart[frozenset((5000, 7000))] == 40 and apart[frozenset((5000, 8000))] == 0
    mine = np.full(30, 1000)
    assert two_people(mine, np.r_[np.full(15, 5000), np.full(15, 6000)], apart) == set()
    assert two_people(mine, np.r_[np.full(15, 5000), np.full(15, 8000)], apart) == set()
    assert two_people(mine, np.r_[np.full(15, 5000), np.full(15, 7000)], apart) == {1000}
    assert two_people(mine, np.r_[np.full(26, 5000), np.full(4, 7000)], apart) == set()          # under MIN_LEN frames


def test_suspect_of_the_link_check_stays_alone(tmp_path):
    every = range(100)
    c0 = clip(0, {1000: (100, every), 2000: (400, every)}, {5000: (800, every), 6000: (1200, every)}, {1000: 5000, 2000: 6000})
    (tmp_path / "m_0-10_links.csv").write_text("camera,before_track,before_until_s,after_track,after_from_s,suspects\n"
                                               "cam2,5000,3.1,7000,3.6,5000\n", encoding="utf-8")
    assert chains.suspects_of(tmp_path / "m_0-10_links.csv") == {("cam2", 5000)}
    assert chains.suspects_of(tmp_path / "m_10-10_links.csv") == set()
    c0[0]["suspects"] = chains.suspects_of(tmp_path / "m_0-10_links.csv")
    ch = chains.Chains([c0])
    ch.build()
    assert sorted(sorted(m) for m in ch.chains()) == [[(0, "cam1", 1000)], [(0, "cam1", 2000), (0, "cam2", 6000)], [(0, "cam2", 5000)]]


def test_suspect_of_the_people_check_is_read_the_same_way(tmp_path):
    # research/inview/suggest.py: a tracklet with two of the linker's people in it
    (tmp_path / "m_0-10_people.csv").write_text("camera,from_s,to_s,people,suspects\ncam1,258.8,358.8,6 x840; 4 x59,1\n", encoding="utf-8")
    assert chains.suspects_of(tmp_path / "m_0-10_people.csv") == {("cam1", 1)}
