"""Train the multi-frame ball model on crops.py's files (docs/ball-3d.md section 8).

    python -m training.ball.seq.train CROPS_DIR OUT_DIR [--epochs 20] [--batch 48] [--lr 2e-3] [--placed ignore|ball]
                                      [--width 24,48,96,160] [--workers 6] [--seed 0] [--small 0.75]
                                      [--offsets -1,0,1]

Target: 1 at the ball's centre pixel with a Gaussian of a sixth of its size around it (CenterNet's focal loss), the
log of the size at the centre. "not ball" candidates are plain background; "ignored" boxes take no part; a "placed"
box (the 3D place says the ball is there, the old model saw none) is ignored or, with --placed ball, a ball.
Each batch is changed on the GPU: a random CUT x CUT part of the crop, mirrored, the frames in reverse order,
brightness / colour / blur, and the whole batch resized by 0.75..1.33 (--small: the lower end; 0.5 makes the far,
small ball of a camera with a wider lens out of the balls there are).
After every epoch the validation crops are scored: a peak within the ball's size of a labelled ball is a hit, a peak
elsewhere (not on an ignored or placed box) is false. OUT_DIR/best.pt is the epoch with the best F1 (the threshold
is stored with it), OUT_DIR/last.pt the last one, OUT_DIR/log.txt the lines printed.
--offsets: the frames the model sees, in detection steps from the labelled one (-2,-1,0,1,2: five frames;
-3,0,3: three frames a tenth of a second apart). The same forwards and backwards, since half of the crops are given
in reverse order. Frames further than one step away are read from more_frames.py's files.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from .model import OFFSETS, BallNet, peaks

CUT = 192
THRESHOLDS = (0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6)


class Crops(Dataset):
    """The crops of one file set (crops.py, mine.py), each with the frames at `offsets`: the three of <stem>_x.npy and,
    further away, more_frames.py's <stem>_x<offset>.npy."""

    def __init__(self, stem: Path, offsets: tuple = OFFSETS):
        self.stem, self.offsets, self.x, self.more = stem, tuple(offsets), None, {}
        self.y = np.load(f"{stem}_y.npy")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        if self.x is None:
            self.x = np.load(f"{self.stem}_x.npy", mmap_mode="r")
            self.more = {d: np.load(f"{self.stem}_x{d:+d}.npy", mmap_mode="r") for d in self.offsets if abs(d) > 1}
        if self.offsets == OFFSETS:
            x = np.ascontiguousarray(self.x[i])
        else:
            x = np.stack([self.x[i, d + 1] if abs(d) <= 1 else self.more[d][i] for d in self.offsets])
        return torch.from_numpy(x), torch.from_numpy(self.y[i])


def parts(root: Path, part: str, offsets: tuple = OFFSETS) -> ConcatDataset:
    return ConcatDataset([Crops(Path(str(p)[:-6]), offsets) for p in sorted(root.glob(f"*_{part}_y.npy"))])


def pictures(x: torch.Tensor) -> torch.Tensor:
    """(n, frames, s, s, 3) uint8 -> (n, 3 * frames, s, s) in -0.5..0.5."""
    n, f, h, w, _ = x.shape
    return x.permute(0, 1, 4, 2, 3).reshape(n, f * 3, h, w).float() / 255.0 - 0.5


def changed(x: torch.Tensor, y: torch.Tensor, g: torch.Generator, small: float = 0.75) -> tuple[torch.Tensor, torch.Tensor]:
    """A training batch: x (n, frames, S, S, 3) uint8 and y (n, ROWS, 5) on the GPU -> pictures (n, 3 * frames, m, m),
    labels."""
    n, frames, size = len(x), x.shape[1], x.shape[2]
    dev = x.device

    def rnd(*shape):
        return torch.rand(*shape, generator=g, device=dev)
    off = (rnd(n, 2) * (size - CUT + 1)).long()
    x = torch.stack([x[i, :, oy:oy + CUT, ox:ox + CUT] for i, (ox, oy) in enumerate(off.tolist())])
    y = y.clone()
    y[:, :, [0, 2]] -= off[:, None, 0:1]
    y[:, :, [1, 3]] -= off[:, None, 1:2]
    back = rnd(n) < 0.5                                              # the frames in reverse order
    x[back] = x[back].flip(1)
    x = pictures(x) + 0.5
    mirror = rnd(n) < 0.5
    x[mirror] = x[mirror].flip(3)
    y[mirror] = torch.stack([CUT - y[mirror][:, :, 2], y[mirror][:, :, 1], CUT - y[mirror][:, :, 0], y[mirror][:, :, 3],
                             y[mirror][:, :, 4]], -1)
    gain = 0.6 + 0.8 * rnd(n, 1, 1, 1)
    tint = (0.92 + 0.16 * rnd(n, 3, 1, 1)).repeat(1, frames, 1, 1)   # the same for all the frames
    x = ((x - 0.5) * (0.75 + 0.5 * rnd(n, 1, 1, 1)) + 0.5) * gain * tint + 0.16 * (rnd(n, 1, 1, 1) - 0.5)
    soft = rnd(n) < 0.2
    x[soft] = F.avg_pool2d(x[soft], 3, 1, 1)
    x = x.clamp(0, 1) - 0.5
    m = int(round(CUT * (small + (1.33 - small) * float(rnd(1))) / 8)) * 8
    if m != CUT:
        x = F.interpolate(x, size=(m, m), mode="bilinear", align_corners=False,
                          antialias=small < 0.75 and m < CUT)       # halving without it is not what a far ball looks like
        y[:, :, :4] *= m / CUT
    return x.contiguous(memory_format=torch.channels_last), y


def targets(y: torch.Tensor, h: int, w: int, placed_ball: bool) -> tuple:
    """(heat target, weight, log size target, centre mask), each (n, h, w), from labels y (n, ROWS, 5)."""
    n, dev = len(y), y.device
    heat, weight = torch.zeros(n, h, w, device=dev), torch.ones(n, h, w, device=dev)
    size, centre = torch.zeros(n, h, w, device=dev), torch.zeros(n, h, w, dtype=torch.bool, device=dev)
    for i, r in torch.nonzero(torch.isfinite(y[:, :, 0])).tolist():
        x1, y1, x2, y2, kind = y[i, r].tolist()
        cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, max(((x2 - x1) * (y2 - y1)) ** 0.5, 2.0)
        ball = kind in (1, 3) or (kind == 2 and placed_ball)             # 3: followed in one camera (labels.py)
        px, py = int(cx), int(cy)
        if ball and 0 <= px < w and 0 <= py < h:
            sd = max(s / 6, 1.0)
            k = int(3 * sd) + 1
            xa, xb, ya, yb = max(px - k, 0), min(px + k + 1, w), max(py - k, 0), min(py + k + 1, h)
            gx = torch.arange(xa, xb, device=dev) - px
            gy = torch.arange(ya, yb, device=dev) - py
            spot = torch.exp(-(gy[:, None] ** 2 + gx[None, :] ** 2) / (2 * sd * sd))
            heat[i, ya:yb, xa:xb] = torch.maximum(heat[i, ya:yb, xa:xb], spot)
            centre[i, py, px], size[i, py, px] = True, float(np.log(s))
        elif kind != 0:                                              # ignored, placed, or a ball cut by the edge
            xa, xb, ya, yb = max(int(x1) - 2, 0), min(int(x2) + 3, w), max(int(y1) - 2, 0), min(int(y2) + 3, h)
            if xa < xb and ya < yb:
                weight[i, ya:yb, xa:xb] = 0
    weight[centre] = 1
    return heat, weight, size, centre


def loss_of(out: torch.Tensor, y: torch.Tensor, placed_ball: bool) -> torch.Tensor:
    heat, weight, size, centre = targets(y, out.shape[2], out.shape[3], placed_ball)
    logit = out[:, 0].float()
    p = logit.sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = -(torch.log(p) * (1 - p) ** 2)[centre].sum()
    neg = -(torch.log(1 - p) * p ** 2 * (1 - heat) ** 4 * weight)[~centre].sum()
    n = max(int(centre.sum()), 1)
    return (pos + neg) / n + 0.1 * (out[:, 1].float()[centre] - size[centre]).abs().sum() / n


@torch.no_grad()
def validate(net, loader, dev: str) -> dict:
    """{threshold: (hits, balls, false peaks)} on the validation crops."""
    net.eval()
    count = {t: [0, 0, 0] for t in THRESHOLDS}
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(pictures(x.to(dev, non_blocking=True)).contiguous(memory_format=torch.channels_last))
        for found, rows in zip(peaks(out, low=THRESHOLDS[0]), y.numpy()):
            rows = rows[np.isfinite(rows[:, 0])]
            c = (found[:, :2] + found[:, 2:4]) / 2
            ball, skip = rows[(rows[:, 4] == 1) | (rows[:, 4] == 3)], rows[(rows[:, 4] == -1) | (rows[:, 4] == 2)]
            on = np.zeros(len(found), bool)                          # on the labelled ball
            off = np.zeros(len(found), bool)                         # on something that is not scored
            for b in ball:
                bc, s = (b[:2] + b[2:4]) / 2, max(np.sqrt((b[2] - b[0]) * (b[3] - b[1])), 4.0)
                on |= np.linalg.norm(c - bc, axis=1) <= s
            for b in skip:
                off |= (c[:, 0] >= b[0] - 3) & (c[:, 0] <= b[2] + 3) & (c[:, 1] >= b[1] - 3) & (c[:, 1] <= b[3] + 3)
            for t in THRESHOLDS:
                use = found[:, 4] >= t
                count[t][0] += int(len(ball) and (on & use).any())
                count[t][1] += len(ball) > 0
                count[t][2] += int((use & ~on & ~off).sum())
    net.train()
    return count


def f1(c: list) -> tuple[float, float, float]:
    p, r = c[0] / max(c[0] + c[2], 1), c[0] / max(c[1], 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def main():
    a = sys.argv[1:]
    opt = {"--epochs": 20, "--batch": 48, "--lr": 2e-3, "--placed": "ignore", "--width": "24,48,96,160", "--workers": 6, "--seed": 0, "--small": 0.75,
           "--offsets": ",".join(str(d) for d in OFFSETS)}
    for k in list(opt):
        if k in a:
            i = a.index(k)
            opt[k], a = type(opt[k])(a[i + 1]), a[:i] + a[i + 2:]
    root, out = Path(a[0]), Path(a[1])
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "a")

    def say(*s):
        print(*s, flush=True)
        print(*s, file=log, flush=True)
    torch.manual_seed(opt["--seed"])
    dev = "cuda"
    offsets = tuple(int(v) for v in opt["--offsets"].split(","))
    assert 0 in offsets and list(offsets) == sorted(offsets) and [-d for d in offsets[::-1]] == list(offsets), \
        "--offsets: in order, with 0, and the same forwards and backwards"
    train, val = parts(root, "train", offsets), parts(root, "val", offsets)
    loader = DataLoader(train, opt["--batch"], shuffle=True, num_workers=opt["--workers"], pin_memory=True, drop_last=True,
                        persistent_workers=True)
    val_loader = DataLoader(val, 64, shuffle=False, num_workers=opt["--workers"])
    width = tuple(int(v) for v in opt["--width"].split(","))
    net = BallNet(len(offsets), width).to(dev).to(memory_format=torch.channels_last)
    optim = torch.optim.AdamW(net.parameters(), lr=opt["--lr"], weight_decay=1e-4)
    steps = opt["--epochs"] * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(optim, opt["--lr"], total_steps=steps, pct_start=0.05)
    g = torch.Generator(device=dev).manual_seed(opt["--seed"])
    placed_ball = opt["--placed"] == "ball"
    say(json.dumps({k: v for k, v in opt.items()}), f"| {len(train)} training crops, {len(val)} validation crops, "
        f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f} M weights, {steps} steps")
    best, step, t0 = -1.0, 0, time.time()
    for epoch in range(opt["--epochs"]):
        run = 0.0
        for k, (x, y) in enumerate(loader):
            x, y = changed(x.to(dev, non_blocking=True), y.to(dev), g, opt["--small"])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_ = net(x)
            loss = loss_of(out_, y, placed_ball)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optim.step()
            sched.step()
            step += 1
            run += float(loss)
            if (k + 1) % 200 == 0:
                say(f"epoch {epoch + 1} step {k + 1}/{len(loader)} loss {run / 200:.4f} | {step / (time.time() - t0):.1f} steps/s")
                run = 0.0
        count = validate(net, val_loader, dev)
        rows = {t: f1(c) for t, c in count.items()}
        top = max(rows, key=lambda t: rows[t][2])
        say(f"epoch {epoch + 1} validation: " + "  ".join(f"{t}: P {p:.3f} R {r:.3f}" for t, (p, r, _) in rows.items())
            + f" | best F1 {rows[top][2]:.4f} at {top}")
        saved = {"model": net.state_dict(), "frames": len(offsets), "offsets": list(offsets), "width": list(width), "threshold": top, "epoch": epoch + 1,
                 "validation": {str(t): list(v) for t, v in rows.items()}, "options": {k: str(v) for k, v in opt.items()}}
        torch.save(saved, out / "last.pt")
        if rows[top][2] > best:
            best = rows[top][2]
            torch.save(saved, out / "best.pt")
    say(f"best validation F1 {best:.4f}; {(time.time() - t0) / 60:.1f} min")
    say("all done")


if __name__ == "__main__":
    main()
