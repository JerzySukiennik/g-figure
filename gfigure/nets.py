"""G-Figure networks: one small U-Net trunk with task heads, built from plain ops so ONNX export and onnxruntime-web stay simple."""

import torch
import torch.nn as nn
import torch.nn.functional as F

NKP = 17
NPART = 17


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()

    def forward(self, x):
        h = F.silu(self.b1(self.c1(x)))
        return F.silu(self.b2(self.c2(h)) + self.skip(x))


class UNet(nn.Module):
    def __init__(self, cin, widths=(32, 64, 128, 256, 384)):
        super().__init__()
        self.widths = widths
        self.stem = Block(cin, widths[0])
        self.down = nn.ModuleList([Block(widths[i], widths[i + 1]) for i in range(len(widths) - 1)])
        self.mid = Block(widths[-1], widths[-1])
        self.up = nn.ModuleList([Block(widths[i + 1] + widths[i], widths[i]) for i in reversed(range(len(widths) - 1))])

    def forward(self, x):
        h = self.stem(x)
        skips = [h]
        for d in self.down:
            h = d(F.max_pool2d(h, 2))
            skips.append(h)
        h = self.mid(h)
        feats = [h]
        for i, u in enumerate(self.up):
            h = u(torch.cat([F.interpolate(h, scale_factor=2.0, mode="nearest"), skips[-2 - i]], 1))
            feats.append(h)
        return feats


def head(cin, cout, mid=64):
    return nn.Sequential(nn.Conv2d(cin, mid, 3, padding=1), nn.SiLU(), nn.Conv2d(mid, cout, 1))


class ShapeNet(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256, 384)):
        super().__init__()
        self.body = UNet(1 + NKP, widths)
        self.out = head(widths[0], 2 + 2 * NPART + NKP)

    def forward(self, x):
        y = self.out(self.body(x)[-1])
        return y[:, 0:1], F.softplus(y[:, 1:2]), y[:, 2:2 + NPART], y[:, 2 + NPART:2 + 2 * NPART], y[:, 2 + 2 * NPART:]


class CutNet(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256, 384)):
        super().__init__()
        self.body = UNet(3, widths)
        self.mask = head(widths[0], 1, 32)
        self.kp = head(widths[2], NKP, 128)

    def forward(self, x):
        f = self.body(x)
        return self.mask(f[-1]), self.kp(f[-3])


class BackNet(nn.Module):
    def __init__(self, widths=(48, 96, 192, 320, 448)):
        super().__init__()
        self.body = UNet(4, widths)
        self.out = head(widths[0], 3, 64)

    def forward(self, x):
        return torch.tanh(self.out(self.body(x)[-1]))
