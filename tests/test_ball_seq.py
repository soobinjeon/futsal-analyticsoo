"""The multi-frame ball model's pieces (training/ball/seq): crop plan, targets, loss, peaks. No GPU, no video."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from training.ball.seq import crops, model, train  # noqa: E402


def _labels():
    # frame 10: the ball and a not-ball candidate; frame 12: a placed box only
    box = np.array([[500, 300, 516, 316, 0.9], [900, 700, 912, 712, 0.4], [520, 310, 536, 326, 0.0]], float)
    return {"cam1_frame": np.array([10, 10, 12]), "cam1_t": np.array([0.33, 0.33, 0.4]), "cam1_box": box,
            "cam1_kind": np.array([1, 0, 2]), "cam1_known": np.array([10, 12])}


def test_plan_keeps_the_ball_inside_the_crop():
    rng = np.random.default_rng(0)
    out = crops.plan(_labels(), "cam1", 1, rng, (1920, 1080))
    first = [c for c in out if c[0] == 10][0]
    f, x0, y0, y = first
    ball = y[y[:, 4] == 1][0]
    assert 0 <= x0 <= 1920 - crops.SIZE and 0 <= y0 <= 1080 - crops.SIZE
    assert crops.EDGE - 8 <= (ball[0] + ball[2]) / 2 <= crops.SIZE - crops.EDGE + 8        # at least EDGE inside
    assert np.allclose(ball[:4] + [x0, y0, x0, y0], [500, 300, 516, 316])
    assert any((c[3][:, 4] == 2).any() for c in out if c[0] == 12)                         # the placed box has its crop


def test_targets_and_loss():
    y = torch.full((3, crops.ROWS, 5), float("nan"))
    y[0, 0] = torch.tensor([40.0, 40, 56, 56, 1])            # a ball
    y[1, 0] = torch.tensor([10.0, 10, 30, 30, -1])           # ignored
    y[2, 0] = torch.tensor([60.0, 60, 70, 70, 2])            # placed
    heat, weight, size, centre = train.targets(y, 96, 96, placed_ball=False)
    assert centre.sum() == 1 and centre[0, 48, 48] and heat[0, 48, 48] == 1
    assert 0 < heat[0, 48, 51] < 1 and heat[0, 48, 70] == 0
    assert abs(float(size[0, 48, 48]) - np.log(16)) < 1e-5
    assert weight[1, 20, 20] == 0 and weight[1, 50, 50] == 1 and weight[2, 65, 65] == 0
    assert train.targets(y, 96, 96, placed_ball=True)[3].sum() == 2                         # the placed box as a ball
    good = torch.full((3, 2, 96, 96), -9.0)
    good[0, 0, 48, 48], good[:, 1] = 9.0, float(np.log(16))
    bad = torch.full((3, 2, 96, 96), -9.0)
    bad[0, 0, 20, 70] = 9.0                                  # a sure peak on the background, none on the ball
    assert float(train.loss_of(good, y, False)) < 0.01 < float(train.loss_of(bad, y, False))
    on_ignored = good.clone()
    on_ignored[1, 0, 20, 20] = 9.0                           # a peak on the ignored box costs nothing
    assert float(train.loss_of(on_ignored, y, False)) == pytest.approx(float(train.loss_of(good, y, False)))


def test_changed_moves_the_labels_with_the_picture():
    g = torch.Generator().manual_seed(3)
    x = torch.zeros(6, 3, crops.SIZE, crops.SIZE, 3, dtype=torch.uint8)
    x[:, :, 100:110, 60:70] = 255                            # a white square in all three frames
    y = torch.full((6, crops.ROWS, 5), float("nan"))
    y[:, 0] = torch.tensor([60.0, 100, 70, 110, 1])
    pic, lab = train.changed(x, y, g)
    for i in range(6):
        x1, y1, x2, y2 = lab[i, 0, :4].tolist()
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        if 2 <= cx < pic.shape[3] - 2 and 2 <= cy < pic.shape[2] - 2:
            assert pic[i, :, cy, cx].mean() > pic[i].mean()                                 # the square is where the label says
    sizes = {train.changed(x, y, g, small=0.5)[0].shape[-1] for _ in range(40)}
    assert min(sizes) < 0.75 * train.CUT - 8 and max(sizes) > train.CUT and min(sizes) >= 0.5 * train.CUT   # --small 0.5: down to half


def test_peaks_and_any_size():
    net = model.BallNet()
    assert net(torch.zeros(1, 9, 64, 96)).shape == (1, 2, 64, 96)
    out = torch.full((1, 2, 64, 96), -9.0)
    out[0, 0, 30, 50], out[0, 0, 30, 52], out[0, 1] = 5.0, 3.0, float(np.log(12))
    found = model.peaks(out, low=0.5)[0]
    assert len(found) == 1                                   # the weaker neighbour is not a peak of its own
    assert np.allclose(found[0, :4], [44.5, 24.5, 56.5, 36.5]) and found[0, 4] > 0.99


def test_plan_takes_the_followed_frames_when_asked():
    lab = _labels()
    lab["cam1_frame"] = np.append(lab["cam1_frame"], 14)
    lab["cam1_box"] = np.vstack([lab["cam1_box"], [700, 400, 714, 414, 0.6]])
    lab["cam1_kind"] = np.append(lab["cam1_kind"], 3)
    lab["cam1_followed"] = np.array([14])
    assert not [c for c in crops.plan(lab, "cam1", 1, np.random.default_rng(0), (1920, 1080)) if c[0] == 14]
    out = [c for c in crops.plan(lab, "cam1", 1, np.random.default_rng(0), (1920, 1080), followed=True) if c[0] == 14]
    assert out and (out[0][3][:, 4] == 3).sum() == 1
    y = torch.full((1, crops.ROWS, 5), float("nan"))
    y[0, 0] = torch.tensor([40.0, 40, 56, 56, 3])
    assert train.targets(y, 96, 96, placed_ball=False)[3].sum() == 1                       # a followed ball is a ball


def test_boxes_of_a_model_with_labels_half_a_step_off_are_put_on_the_frame_between_two_results():
    from training.ball.seq import halfstep

    def box(x, y, conf=0.9, w=16.0):
        return [x - w / 2, y - w / 2, x + w / 2, y + w / 2, conf]
    fast, slow = lambda f: (100 + 7.0 * f, 300.0), lambda f: (900 - 1.0 * f, 500.0)      # px in the video's frame f
    old = lambda i: np.array([box(*fast(2 * i)), box(*fast(2 * i + 2), conf=0.7), box(*slow(2 * i + 1))])   # result i then
    got = halfstep.both(old(4), old(5))                                  # the video's frame 10
    centre = (got[:, :2] + got[:, 2:4]) / 2
    assert len(got) == 2 and np.allclose(centre[0], fast(10)) and np.allclose(centre[1], slow(10))
    assert np.allclose(got[:, 4], [0.8, 0.9])                            # the mean of the two
    assert len(halfstep.both(old(4)[:1], old(5)[1:2])) == 0              # the ball two frames before and two after: none
    wide = np.array([box(*fast(10), w=40.0)])
    assert len(halfstep.both(old(4), wide)) == 0 and len(halfstep.both(np.zeros((0, 5)), old(5))) == 0


def test_the_score_by_the_balls_width():
    """Four balls of 8, 12, 16 and 30 px; the 12 px one has a box under the threshold, the 30 px one a box beside it."""
    from training.ball.seq import score as seq_score
    gt = {"a": (0, 0, 8, 8), "b": (0, 0, 12, 12), "c": (0, 0, 16, 16), "d": (0, 0, 30, 30)}
    pred = {"a": [(0, 0, 8, 8, 0.9)], "b": [(0, 0, 12, 12, 0.4)], "c": [(1, 1, 17, 17, 0.6)], "d": [(100, 100, 130, 130, 0.9)]}
    assert seq_score.by_width(pred, gt, 0.5) == [(1, 1), (1, 0), (1, 1), (1, 0)]
    assert seq_score.by_width(pred, gt, 0.3) == [(1, 1), (1, 1), (1, 1), (1, 0)]


def _video(path, n: int, wh=(320, 256)):
    """A video of n frames; frame i is a flat grey of 20 + 20 i."""
    cv2 = pytest.importorskip("cv2")
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, wh)
    for i in range(n):
        out.write(np.full((wh[1], wh[0], 3), 20 + 20 * i, np.uint8))
    out.release()


def test_more_frames_cuts_the_same_crops_further_away_in_time(tmp_path, monkeypatch):
    """Crops at the frames 1, 5 and 8 of a 10-frame video: the frames two and three steps away, and the nearest one
    there is where the video ends."""
    from training.ball.seq import more_frames
    _video(tmp_path / "v.mp4", 10)
    at = np.array([[1, 10, 20], [5, 40, 0], [8, 96, 32]], np.int32)
    grey = lambda f: 20 + 20 * f
    x = np.stack([np.stack([np.full((crops.SIZE, crops.SIZE, 3), grey(f + d), np.uint8) for d in (-1, 0, 1)]) for f in at[:, 0]])
    np.save(tmp_path / "cam1_train_at.npy", at)
    np.save(tmp_path / "cam1_train_x.npy", x)
    np.save(tmp_path / "cam1_train_y.npy", np.full((3, crops.ROWS, 5), np.nan, np.float32))
    np.save(tmp_path / "cam1_other_at.npy", at)                           # not a file set of crops: left alone
    monkeypatch.setattr("sys.argv", ["more_frames", str(tmp_path / "v.mp4"), str(tmp_path), "cam1", "--reach", "3"])
    more_frames.main()
    assert not (tmp_path / "cam1_other_x+2.npy").exists()
    level = lambda d: np.load(tmp_path / f"cam1_train_x{d:+d}.npy").reshape(3, -1).mean(1)
    near = lambda got, frames: np.allclose(got, [grey(f) for f in frames], atol=4)          # the video's compression
    assert near(level(2), [3, 7, 9]) and near(level(-2), [0, 3, 6])     # frame 8 + 2 does not exist: the frame 9 it has
    assert near(level(3), [4, 8, 9]) and near(level(-3), [0, 2, 5])     # frame 1 - 2 and 1 - 3: its frame 0
    five = train.Crops(tmp_path / "cam1_train", (-2, -1, 0, 1, 2))
    apart = train.Crops(tmp_path / "cam1_train", (-3, 0, 3))
    assert five[1][0].shape == (5, crops.SIZE, crops.SIZE, 3) and near(five[1][0].float().mean((1, 2, 3)).numpy(), [3, 4, 5, 6, 7])
    assert apart[1][0].shape == (3, crops.SIZE, crops.SIZE, 3) and near(apart[1][0].float().mean((1, 2, 3)).numpy(), [2, 5, 8])
    assert torch.equal(train.Crops(tmp_path / "cam1_train")[1][0], torch.from_numpy(x[1]))                 # as before


def test_a_model_of_five_frames(tmp_path):
    g = torch.Generator().manual_seed(1)
    x = torch.zeros(4, 5, crops.SIZE, crops.SIZE, 3, dtype=torch.uint8)
    y = torch.full((4, crops.ROWS, 5), float("nan"))
    pic, _ = train.changed(x, y, g)
    net = model.BallNet(5)
    assert pic.shape[1] == 15 and net(pic[:, :, :64, :64]).shape == (4, 2, 64, 64)
    torch.save({"model": net.state_dict(), "frames": 5, "offsets": [-4, -2, 0, 2, 4], "width": list(net.width)}, tmp_path / "five.pt")
    torch.save({"model": model.BallNet().state_dict(), "frames": 3, "width": list(net.width)}, tmp_path / "three.pt")
    assert model.load(str(tmp_path / "five.pt"), "cpu").offsets == (-4, -2, 0, 2, 4)
    assert model.load(str(tmp_path / "three.pt"), "cpu").offsets == (-1, 0, 1)                             # the files before


def test_the_set_of_balls_no_candidate_was_at():
    """Placed boxes in the frames 10, 11, 12 and 20 of a camera: gaps of three frames and of one; a peak on the box
    counts, one beside it does not, one far away is something else in the crop."""
    from training.ball.seq import hidden
    box = lambda cx, cy, w=12.0: [cx - w / 2, cy - w / 2, cx + w / 2, cy + w / 2, 0.0]
    lab = {"cam1_frame": np.array([10, 10, 11, 12, 20]), "cam1_kind": np.array([2, 0, 2, 2, 2]),
           "cam1_box": np.array([box(500, 300), box(900, 700), box(504, 300), box(508, 300), box(30, 1070)])}
    frame, corner, y = hidden.placed(lab, "cam1", (1920, 1080))
    assert frame.tolist() == [10, 11, 12, 20] and y[:, 4].tolist() == [3, 3, 3, 1] and y[:, 5].tolist() == [0, 1, 2, 0]
    assert np.allclose(y[0, :4], [106, 106, 118, 118]) and corner[0].tolist() == [388, 188]              # in the crop's middle
    assert corner[3].tolist() == [0, 1080 - crops.SIZE] and np.allclose(y[3, :4], [24, 1064 - (1080 - crops.SIZE), 36, 1076 - (1080 - crops.SIZE)])
    peak = lambda cx, cy, conf: [cx - 5, cy - 5, cx + 5, cy + 5, conf]
    on, far = hidden.found(np.array([peak(112, 112, 0.2), peak(120, 118, 0.6), peak(140, 112, 0.9), peak(30, 200, 0.7)]), y[0, :4])
    assert on == pytest.approx(0.6) and far.tolist() == [0.7]        # 28 px off is neither the ball nor far from it
    assert hidden.found(np.zeros((0, 5)), y[0, :4])[0] == 0.0
    res = hidden.tally(np.array([0.6, 0.0, 0.35, 0.2]), y[:, 4], [np.array([0.7]), np.zeros(0), np.zeros(0), np.array([0.15, 0.45])])
    assert res["0.3"]["found"] == 2 and res["0.3"]["by_gap"]["3-4"] == [2, 3] and res["0.3"]["by_gap"]["1 frame"] == [0, 1]
    assert res["0.1"]["found"] == 3 and res["0.1"]["elsewhere"] == pytest.approx(0.75) and res["0.5"]["elsewhere"] == pytest.approx(0.25)
