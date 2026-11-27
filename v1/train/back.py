"""Train G-Figure net D on DeepFashion In-shop: a masked front photo of a person in, a photo of their back out, mirrored onto the front silhouette."""

import argparse
import glob
import inspect
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gfigure.nets import BackNet, CutNet

S = 256
FRAC = 0.86


def pairs(root):
    out = []
    for f in sorted(glob.glob(os.path.join(root, "**", "*_1_front.jpg"), recursive=True)):
        b = f[:-len("_1_front.jpg")] + "_3_back.jpg"
        if os.path.exists(b):
            out.append((f, b))
    return out


def letterbox(img):
    h, w = img.shape[:2]
    s = S / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    canvas = np.full((S, S, 3), 127, np.uint8)
    y0, x0 = (S - nh) // 2, (S - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas, s, x0, y0


def square(img, box):
    x0, y0, x1, y1 = box
    side = max(y1 - y0, x1 - x0) / FRAC
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    pad = int(side) + 2
    big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    l, t = int(round(cx - side / 2)) + pad, int(round(cy - side / 2)) + pad
    n = int(round(side))
    return cv2.resize(big[t:t + n, l:l + n], (S, S), interpolation=cv2.INTER_AREA)


class Photos(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        cv2.setNumThreads(0)
        out = [i]
        for p in self.items[i]:
            lb, s, x0, y0 = letterbox(cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
            out += [torch.from_numpy(lb), torch.tensor([s, x0, y0], dtype=torch.float32)]
        return tuple(out)


def to_net(u8):
    return u8.permute(0, 3, 1, 2).float() / 255 * 2 - 1


def prep(items, cut, dev, workers, log, any_pose=False):
    loader = torch.utils.data.DataLoader(Photos(items), batch_size=32, num_workers=workers)
    boxes = {}
    with torch.no_grad():
        for idx, lf, sf, lb, sb in loader:
            for side, lbimg, meta in ((0, lf, sf), (1, lb, sb)):
                ml, heat = cut(to_net(lbimg.to(dev)))
                mk = (ml[:, 0] > 0).cpu().numpy()
                peak = heat.flatten(2).amax(-1).float().cpu().numpy()
                for j in range(len(idx)):
                    ys, xs = np.nonzero(mk[j])
                    if len(xs) < 200:
                        continue
                    s, x0, y0 = meta[j].tolist()
                    box = ((xs.min() - x0) / s, (ys.min() - y0) / s, (xs.max() + 1 - x0) / s, (ys.max() + 1 - y0) / s)
                    boxes.setdefault(int(idx[j]), [None, None, None, None])
                    boxes[int(idx[j])][side] = box
                    boxes[int(idx[j])][2 + side] = peak[j]
    keep, both, full_f, full_b, same = [], 0, 0, 0, 0
    for i, (bf, bb, pf, pb) in boxes.items():
        if bf is None or bb is None:
            continue
        both += 1
        af = (bf[3] - bf[1]) / max(bf[2] - bf[0], 1e-6)
        ab = (bb[3] - bb[1]) / max(bb[2] - bb[0], 1e-6)
        ok_f = pf[0] > 0.25 and min(pf[15], pf[16]) > 0.25
        ok_b = min(pb[5], pb[6]) > 0.25 and min(pb[15], pb[16]) > 0.2
        ok_s = abs(af - ab) / af < 0.2
        full_f += ok_f
        full_b += ok_f and ok_b
        same += ok_f and ok_b and ok_s
        if ok_f and ok_b and ok_s:
            keep.append(i)
    log(f"pairs {len(items)}, both found {both}, front full {full_f}, back full too {full_b}, same proportions {same}")
    if any_pose:
        keep = [i for i, v in boxes.items() if v[0] is not None and v[1] is not None]
    n = len(keep)
    data = np.zeros((n, S, S, 8), np.uint8)
    with torch.no_grad():
        for a in range(0, n, 64):
            chunk = keep[a:a + 64]
            crops = []
            for i in chunk:
                f, b = items[i]
                bf, bb = boxes[i][0], boxes[i][1]
                cf = square(cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB), bf)
                cb = square(cv2.cvtColor(cv2.imread(b), cv2.COLOR_BGR2RGB), bb)[:, ::-1]
                crops += [cf, np.ascontiguousarray(cb)]
            t = torch.from_numpy(np.stack(crops)).to(dev)
            mk = (cut(to_net(t))[0][:, 0] > 0).to(torch.uint8).mul(255).cpu().numpy()
            for j in range(len(chunk)):
                data[a + j, ..., 0:3] = crops[2 * j]
                data[a + j, ..., 3] = mk[2 * j]
                data[a + j, ..., 4:7] = crops[2 * j + 1]
                data[a + j, ..., 7] = mk[2 * j + 1]
    return data


def synthetic(n, log):
    import numba
    from gfigure import ludki
    numba.set_num_threads(os.cpu_count() or 2)
    t = time.time()
    out = np.zeros((n, S, S, 8), np.uint8)
    for a in range(0, n, 64):
        b = min(64, n - a)
        R = ludki.render(ludki.sample(b, seed=777000 + a), res=S)
        m = R["mask"][..., None]
        out[a:a + b, ..., 0:3] = (np.clip(R["rgb"], 0, 1) * 255).astype(np.uint8)
        out[a:a + b, ..., 3] = m[..., 0] * 255
        out[a:a + b, ..., 4:7] = (np.clip(R["back"], 0, 1) * 255).astype(np.uint8)
        out[a:a + b, ..., 7] = m[..., 0] * 255
    log(f"rendered {n} Ludki pairs in {time.time() - t:.0f}s")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fashion", default="/kaggle/input")
    ap.add_argument("--weights", default="/kaggle/input")
    ap.add_argument("--out", default=os.path.join(ROOT, "Niepotrzebne", "back-run"))
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-hours", type=float, default=4.0)
    ap.add_argument("--every", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cpu-threads", type=int, default=0)
    ap.add_argument("--any-pose", action="store_true")
    ap.add_argument("--min-pairs", type=int, default=64)
    ap.add_argument("--ludki", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.cpu_threads:
        torch.set_num_threads(a.cpu_threads)
    t0 = time.time()
    logf = open(os.path.join(a.out, "log.jsonl"), "a")

    def log(msg):
        print(msg, flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wpath = sorted(glob.glob(os.path.join(a.weights, "**", "cut-v1.pt"), recursive=True))
    if not wpath:
        raise SystemExit("cut-v1.pt not found")
    cut = CutNet().to(dev).eval()
    cut.load_state_dict(torch.load(wpath[0], map_location=dev))
    items = pairs(a.fashion)
    if a.limit:
        items = items[:a.limit]
    if not items:
        raise SystemExit("no front/back pairs found")
    data = prep(items, cut, dev, a.workers, log, a.any_pose)
    del cut
    n = len(data)
    log(f"prepared {n} aligned pairs in {time.time() - t0:.0f}s")
    np.save(os.path.join(a.out, "pairs.npy"), data)
    syn = torch.from_numpy(synthetic(a.ludki, log)) if a.ludki else None
    if n < a.min_pairs:
        raise SystemExit("too few pairs")
    nval = max(2, min(256, n // 10))
    perm = np.random.default_rng(0).permutation(n)
    val_idx, tr_idx = perm[:nval], perm[nval:]
    allt = torch.from_numpy(data)
    del data

    def batch(idx, aug, src=None):
        t = (allt if src is None else src)[np.sort(idx)].to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
        front, fm, back, bm = t[:, 0:3], t[:, 3:4], t[:, 4:7], t[:, 7:8]
        if aug:
            B = t.shape[0]
            fl = (torch.rand(B, device=dev) < 0.5)[:, None, None, None]
            front, fm, back, bm = (torch.where(fl, x.flip(-1), x) for x in (front, fm, back, bm))
            gain = 1 + (torch.rand(B, 3, 1, 1, device=dev) * 2 - 1) * 0.12
            bright = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.2
            front, back = (front * gain * bright).clamp(0, 1), (back * gain * bright).clamp(0, 1)
        fm, bm = (fm > 0.5).float(), (bm > 0.5).float()
        x = torch.cat([(front * 2 - 1) * fm, fm * 2 - 1], 1)
        return x, back * 2 - 1, fm, fm * bm

    def losses(pred, tgt, w):
        n = w.sum().clamp_min(1)
        l1 = ((pred - tgt).abs() * w).sum() / (n * 3)
        p4, t4, w4 = F.avg_pool2d(pred * w, 4), F.avg_pool2d(tgt * w, 4), F.avg_pool2d(w, 4)
        ok = (w4 > 0.5).float()
        l4 = (((p4 - t4) / w4.clamp_min(1e-3)).abs() * ok).sum() / (ok.sum().clamp_min(1) * 3)
        return l1 + 2 * l4, dict(l1=l1, low=l4)

    model = BackNet().to(dev)
    log(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M on {dev}, train {len(tr_idx)} val {nval}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warmup = min(1000, a.steps // 10 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp) if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler(enabled=amp)
    ckpt = os.path.join(a.out, "back.pt")
    rng = np.random.default_rng(1)
    vx, vt, vf, vw = batch(val_idx[:min(64, nval)], False)

    def evaluate(step):
        model.eval()
        with torch.no_grad():
            pred = model(vx)
            _, parts = losses(pred, vt, vw)
        model.train()
        row = {"step": step, "val": {k: round(float(v), 5) for k, v in parts.items()}, "hours": round((time.time() - t0) / 3600, 3)}
        print(json.dumps(row), flush=True)
        logf.write(json.dumps(row) + "\n")
        logf.flush()
        k = min(8, len(vx))

        def img(z):
            return ((z.permute(0, 2, 3, 1).float().cpu().numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)

        fr, pr, gt = img(vx[:k, :3]), img(pred[:k] * vf[:k] + (1 - vf[:k])), img(vt[:k])
        grid = np.concatenate([np.concatenate([fr[i], pr[i], gt[i]], 1) for i in range(k)], 0)
        cv2.imwrite(os.path.join(a.out, "preview.jpg"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))

    def save(step):
        tmp = ckpt + ".tmp"
        torch.save({"model": model.state_dict(), "step": step, "args": vars(a)}, tmp)
        os.replace(tmp, ckpt)

    step = 0
    tl = time.time()
    while step < a.steps:
        if (time.time() - t0) / 3600 > a.max_hours:
            log(f"max hours reached at step {step}")
            break
        if syn is None:
            x, tgt, _, w = batch(rng.choice(tr_idx, a.batch), True)
        else:
            h = a.batch // 2
            r1, r2 = batch(rng.choice(tr_idx, a.batch - h), True), batch(rng.integers(0, len(syn), h), True, syn)
            x, tgt, w = (torch.cat([u, v]) for u, v in ((r1[0], r2[0]), (r1[1], r2[1]), (r1[3], r2[3])))
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            pred = model(x)
        loss, parts = losses(pred.float(), tgt, w)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        if step % 100 == 0 or step == 1:
            dt = time.time() - tl
            tl = time.time()
            log(f"step {step} loss {loss.item():.4f} " + " ".join(f"{k} {v.item():.4f}" for k, v in parts.items())
                + f" lr {sched.get_last_lr()[0]:.2e} {dt:.1f}s/100")
        if step % a.every == 0:
            evaluate(step)
            save(step)

    if step == 0:
        raise SystemExit("no training steps were run")
    evaluate(step)
    save(step)
    model.eval().cpu()
    extra = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(model, torch.zeros(1, 4, S, S), os.path.join(a.out, "g-figure-back.onnx"), input_names=["x"],
                      output_names=["back"], opset_version=17, dynamic_axes={"x": {0: "b"}}, **extra)
    json.dump({"res": S, "frac": FRAC, "input": "cat(rgb*2-1 masked, mask*2-1)", "output": "back rgb in [-1,1], mirrored onto the front silhouette",
               "steps": step, "hours": round((time.time() - t0) / 3600, 3)}, open(os.path.join(a.out, "g-figure-back.json"), "w"), indent=1)
    log(f"done: {step} steps")


if __name__ == "__main__":
    main()
