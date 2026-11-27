"""Contact sheet of procedural people from Ludki: photo-like front on a backdrop, generated back, front depth and thickness."""

import argparse
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numba

from gfigure import ludki

LUT = np.array([(0.05, 0.03, 0.2), (0.25, 0.1, 0.55), (0.75, 0.2, 0.45), (0.98, 0.55, 0.2), (0.99, 0.95, 0.6)])


def cmap(v, m):
    out = np.zeros(v.shape + (3,))
    if m.any():
        lo, hi = np.percentile(v[m], [2, 98])
        t = np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1) * (len(LUT) - 1)
        i = np.minimum(t.astype(int), len(LUT) - 2)
        f = (t - i)[..., None]
        out = LUT[i] * (1 - f) + LUT[i + 1] * f
    return np.where(m[..., None], out, 0.12)


def backdrop(res, rng):
    y = np.linspace(0, 1, res)[:, None, None]
    a, b = rng.uniform(0.2, 0.9, 3), rng.uniform(0.1, 0.7, 3)
    img = a * (1 - y) + b * y + np.zeros((res, res, 3))
    for _ in range(6):
        x0, y0 = rng.integers(0, res, 2)
        w, h = rng.integers(res // 10, res // 2, 2)
        img[y0:y0 + h, x0:x0 + w] = img[y0:y0 + h, x0:x0 + w] * 0.6 + rng.uniform(0, 1, 3) * 0.4
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--res", type=int, default=192)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--kp", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Niepotrzebne", "podglad.png"))
    a = ap.parse_args()
    numba.set_num_threads(a.threads)
    rng = np.random.default_rng(a.seed)
    P = ludki.sample(a.n, seed=a.seed)
    t = time.time()
    R = ludki.render(P, res=a.res)
    print(f"render {a.n}x{a.res}: {time.time() - t:.1f}s, coverage {R['mask'].mean():.2f}")
    res, pad, cols = a.res, 6, 3
    tile_w = res * 4 + pad * 3
    rows = (a.n + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_w + (cols + 1) * 18, rows * res + (rows + 1) * 18), (245, 245, 243))
    for i in range(a.n):
        m = R["mask"][i]
        alpha = m[..., None].astype(float)
        front = R["rgb"][i] * alpha + backdrop(res, rng) * (1 - alpha)
        back = np.where(m[..., None], R["back"][i], 0.12)
        depth = cmap(R["zf"][i], m)
        thick = cmap(R["zf"][i] - R["zb"][i], m)
        tile = np.concatenate([front, np.full((res, pad, 3), 1.0), back, np.full((res, pad, 3), 1.0),
                               depth, np.full((res, pad, 3), 1.0), thick], 1)
        im = Image.fromarray((np.clip(tile, 0, 1) * 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        for x, y, _ in (R["kp"][i] if a.kp else []):
            px, py = (x + 1) / 2 * res, (y + 1) / 2 * res
            d.ellipse([px - 2, py - 2, px + 2, py + 2], fill=(0, 255, 120))
        r, c = divmod(i, cols)
        sheet.paste(im, (18 + c * (tile_w + 18), 18 + r * (res + 18)))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    sheet.save(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
