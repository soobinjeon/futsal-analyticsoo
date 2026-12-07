"""The multi-frame ball model: a few frames in, a heat map of the ball's centre in the middle frame out.

A small U-shaped network that works on any picture size divisible by 8, so it is trained on crops and run on whole
frames. Outputs at the input's resolution: channel 0 the centre's logit, channel 1 the log of the ball's size (px).
Which frames go in is the model's `offsets`, in detection steps (about 1/30 s) from the frame looked at: OFFSETS
(the frame before, the frame, the frame after) unless the model was trained with others (train.py --offsets).
"""
import torch
from torch import nn
from torch.nn import functional as F


OFFSETS = (-1, 0, 1)


class Block(nn.Sequential):
    def __init__(self, cin: int, cout: int):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.SiLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.SiLU(inplace=True))


class BallNet(nn.Module):
    def __init__(self, frames: int = 3, width: tuple = (24, 48, 96, 160)):
        super().__init__()
        w = width
        self.frames, self.width, self.offsets = frames, tuple(width), OFFSETS
        self.e1, self.e2, self.e3, self.e4 = Block(3 * frames, w[0]), Block(w[0], w[1]), Block(w[1], w[2]), Block(w[2], w[3])
        self.d3, self.d2, self.d1 = Block(w[3] + w[2], w[2]), Block(w[2] + w[1], w[1]), Block(w[1] + w[0], w[0])
        self.head = nn.Conv2d(w[0], 2, 1)
        nn.init.constant_(self.head.bias, 0.0)
        self.head.bias.data[0] = -4.6                    # a centre is rare: start at p = 0.01

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (n, 3 * frames, h, w) in -0.5..0.5 -> (n, 2, h, w)."""
        a = self.e1(x)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        d = self.e4(F.max_pool2d(c, 2))
        c = self.d3(torch.cat([F.interpolate(d, scale_factor=2.0, mode="nearest"), c], 1))
        b = self.d2(torch.cat([F.interpolate(c, scale_factor=2.0, mode="nearest"), b], 1))
        a = self.d1(torch.cat([F.interpolate(b, scale_factor=2.0, mode="nearest"), a], 1))
        return self.head(a)


def peaks(out: torch.Tensor, low: float = 0.05, top: int = 20) -> list:
    """Per picture the (k, 5) boxes x1 y1 x2 y2 conf of the heat map's local maxima (7 x 7) above `low`."""
    heat = out[:, 0].float().sigmoid()
    is_top = (F.max_pool2d(heat[:, None], 7, 1, 3)[:, 0] == heat) & (heat >= low)
    res = []
    for i in range(len(out)):
        y, x = torch.nonzero(is_top[i], as_tuple=True)
        conf = heat[i, y, x]
        keep = conf.argsort(descending=True)[:top]
        y, x, conf = y[keep], x[keep], conf[keep]
        half = out[i, 1, y, x].float().clamp(0.0, 5.0).exp() / 2
        res.append(torch.stack([x + 0.5 - half, y + 0.5 - half, x + 0.5 + half, y + 0.5 + half, conf], 1).detach().cpu().numpy())
    return res


def load(path: str, device: str = "cuda") -> BallNet:
    """The model of a file of train.py, with its `offsets`."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    net = BallNet(saved["frames"], tuple(saved["width"]))
    net.load_state_dict(saved["model"])
    net.offsets = tuple(int(d) for d in saved.get("offsets", OFFSETS))
    return net.to(device).eval()
