"""Train G-Figure net C on Ludki generated in a background process: silhouette and keypoints in, depth, thickness, parts and keypoint depth out."""

import argparse
import inspect
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

NKP, NPART, VAL = 17, 17, 1024
LUT = np.array([(0.05, 0.03, 0.2), (0.25, 0.1, 0.55), (0.75, 0.2, 0.45), (0.98, 0.55, 0.2), (0.99, 0.95, 0.6)])


def files(tmp, n, res):
    spec = {"part_f": ((n, res, res), np.uint8), "part_b": ((n, res, res), np.uint8),
            "zf": ((n, res, res), np.float16), "zb": ((n, res, res), np.float16), "kp": ((n, NKP, 3), np.float32)}
    return {k: (os.path.join(tmp, k + ".npy"), shape, dt) for k, (shape, dt) in spec.items()}


def generate(tmp, n, res, seed, threads, counter):
    import numba
    from gfigure import ludki
    numba.set_num_threads(threads)
    arr = {k: np.load(p, mmap_mode="r+") for k, (p, _, _) in files(tmp, n, res).items()}
    chunk = 256
    for i in range(0, n, chunk):
        b = min(chunk, n - i)
        R = ludki.render(ludki.sample(b, seed=seed + i), res=res, shade=False)
        for k in arr:
            arr[k][i:i + b] = R[k]
        for k in arr:
            arr[k].flush()
        counter.value = i + b


def lut(v, m):
    out = np.full(v.shape + (3,), 0.12)
    if m.any():
        lo, hi = np.percentile(v[m], [2, 98])
        t = np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1) * (len(LUT) - 1)
        i = np.minimum(t.astype(int), len(LUT) - 2)
        f = (t - i)[..., None]
        out[m] = (LUT[i] * (1 - f) + LUT[i + 1] * f)[m]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "Niepotrzebne", "shape-run"))
    ap.add_argument("--tmp", default="/tmp/gfigure-ludki")
    ap.add_argument("--n", type=int, default=80000)
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--max-hours", type=float, default=4.0)
    ap.add_argument("--warm", type=int, default=4096)
    ap.add_argument("--every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--gen-threads", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--cpu-threads", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)

    for k, (p, shape, dt) in files(a.tmp, a.n, a.res).items():
        np.lib.format.open_memmap(p, mode="w+", dtype=dt, shape=shape).flush()
    ctx = mp.get_context("spawn")
    counter = ctx.Value("i", 0)
    gen = ctx.Process(target=generate, args=(a.tmp, a.n, a.res, a.seed, a.gen_threads, counter), daemon=True)
    gen.start()

    import torch
    import torch.nn.functional as F
    from PIL import Image
    from gfigure import ludki
    from gfigure.nets import ShapeNet

    if a.cpu_threads:
        torch.set_num_threads(a.cpu_threads)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    need = min(a.n, VAL + a.warm)
    while counter.value < need:
        if not gen.is_alive():
            raise SystemExit(f"generator died at {counter.value} samples")
        time.sleep(2)
    print(f"warm set ready: {counter.value} samples in {time.time() - t0:.0f}s", flush=True)
    data = {k: np.load(p, mmap_mode="r") for k, (p, _, _) in files(a.tmp, a.n, a.res).items()}

    flip_part = torch.tensor(ludki.PART_FLIP, device=dev)
    flip_kp = torch.tensor(ludki.COCO_FLIP, device=dev)
    res = a.res
    lin = (torch.arange(res, device=dev, dtype=torch.float32) + 0.5) / res * 2 - 1
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")
    sigma = 1.5 * 2 / res

    def batch(idx):
        idx = np.sort(idx)
        t = {k: torch.from_numpy(np.ascontiguousarray(data[k][idx])).to(dev, non_blocking=True) for k in data}
        return (t["part_f"][:, None].float(), t["part_b"][:, None].float(),
                t["zf"][:, None].float(), t["zb"][:, None].float(), t["kp"].float())

    def augment(pf, pb, zf, zb, kp):
        B = pf.shape[0]
        fl = torch.rand(B, device=dev) < 0.5
        f4 = fl[:, None, None, None]
        pf = torch.where(f4, flip_part[pf.flip(-1).long()].float(), pf)
        pb = torch.where(f4, flip_part[pb.flip(-1).long()].float(), pb)
        zf = torch.where(f4, zf.flip(-1), zf)
        zb = torch.where(f4, zb.flip(-1), zb)
        kf = kp[:, flip_kp] * torch.tensor([-1.0, 1.0, 1.0], device=dev)
        kp = torch.where(fl[:, None, None], kf, kp)
        s = torch.exp((torch.rand(B, device=dev) * 2 - 1) * 0.15)
        t = (torch.rand(B, 2, device=dev) * 2 - 1) * 0.07
        theta = torch.zeros(B, 2, 3, device=dev)
        theta[:, 0, 0] = theta[:, 1, 1] = 1 / s
        theta[:, :, 2] = -t / s[:, None]
        grid = F.affine_grid(theta, pf.shape, align_corners=False)
        stack = F.grid_sample(torch.cat([pf, pb, zf, zb], 1), grid, mode="nearest", align_corners=False)
        pf, pb = stack[:, 0:1], stack[:, 1:2]
        zf, zb = stack[:, 2:3] * s[:, None, None, None], stack[:, 3:4] * s[:, None, None, None]
        kp = torch.cat([kp[..., :2] * s[:, None, None] + t[:, None], kp[..., 2:] * s[:, None, None]], -1)
        return pf, pb, zf, zb, kp

    def inputs(pf, kp, noisy=True):
        B = pf.shape[0]
        m = (pf > 0).float()
        if noisy:
            d1 = F.max_pool2d(m, 3, 1, 1)
            e1 = -F.max_pool2d(-m, 3, 1, 1)
            opts = torch.stack([-F.max_pool2d(-e1, 3, 1, 1), e1, m, d1, F.max_pool2d(d1, 3, 1, 1)])
            pick = torch.randint(0, 5, (B,), device=dev)
            m = opts[pick, torch.arange(B, device=dev)]
            wob = F.interpolate(torch.randn(B, 1, 8, 8, device=dev), size=(res, res), mode="bilinear", align_corners=False)
            m = ((F.avg_pool2d(m, 5, 1, 2) + wob * 0.12) > 0.5).float()
            k = kp[..., :2] + torch.randn(B, NKP, 2, device=dev) * 0.02 * (0.5 + 1.5 * torch.rand(B, 1, 1, device=dev))
            keep = (torch.rand(B, NKP, 1, 1, device=dev) > 0.06).float()
        else:
            k = kp[..., :2]
            keep = torch.ones(B, NKP, 1, 1, device=dev)
        d2 = (gx[None, None] - k[..., 0, None, None]) ** 2 + (gy[None, None] - k[..., 1, None, None]) ** 2
        hm = torch.exp(-d2 / (2 * sigma ** 2)) * keep
        return torch.cat([m, hm], 1)

    def losses(out, pf, pb, zf, zb, kp):
        pzf, pth, lpf, lpb, pkz = out
        fg = (pf > 0).float()
        n = fg.sum().clamp_min(1)
        l_zf = ((pzf - zf).abs() * fg).sum() / n
        l_th = ((pth - (zf - zb).clamp_min(0)).abs() * fg).sum() / n
        diff = (pzf - zf) * fg
        mx = fg[..., 1:] * fg[..., :-1]
        my = fg[..., 1:, :] * fg[..., :-1, :]
        l_g = ((diff[..., 1:] - diff[..., :-1]).abs() * mx).sum() / mx.sum().clamp_min(1) \
            + ((diff[..., 1:, :] - diff[..., :-1, :]).abs() * my).sum() / my.sum().clamp_min(1)
        l_pf = F.cross_entropy(lpf.float(), pf[:, 0].long())
        l_pb = (F.cross_entropy(lpb.float(), pb[:, 0].long(), reduction="none") * fg[:, 0]).sum() / n
        smp = F.grid_sample(pkz.float(), kp[:, None, :, :2], mode="bilinear", align_corners=False)
        kz = torch.diagonal(smp[:, :, 0, :], dim1=1, dim2=2)
        inside = ((kp[..., :2].abs() < 1).all(-1)).float()
        l_kz = ((kz - kp[..., 2]).abs() * inside).sum() / inside.sum().clamp_min(1)
        parts = dict(zf=l_zf, th=l_th, grad=l_g, pf=l_pf, pb=l_pb, kz=l_kz)
        return l_zf + l_th + 0.5 * l_g + 0.2 * l_pf + 0.2 * l_pb + l_kz, parts

    model = ShapeNet().to(dev)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M on {dev}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warmup = min(500, a.steps // 10 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    amp = dev.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    ckpt = os.path.join(a.out, "shape.pt")
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    val = batch(np.arange(min(VAL, 256)))
    vin = inputs(val[0], val[4], noisy=False)
    rng = np.random.default_rng(0)

    def evaluate(step):
        model.eval()
        with torch.no_grad():
            out = model(vin)
            _, parts = losses(out, *val)
            acc = ((out[2].argmax(1, keepdim=True) == val[0].long()).float() * (val[0] > 0)).sum() / (val[0] > 0).sum()
        model.train()
        row = {"step": step, "val": {k: round(float(v), 5) for k, v in parts.items()}, "part_acc": round(float(acc), 4),
               "have": counter.value, "hours": round((time.time() - t0) / 3600, 3)}
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()
        tiles = []
        for i in range(6):
            m = val[0][i, 0].cpu().numpy() > 0
            gz, pz = val[2][i, 0].cpu().numpy(), out[0][i, 0].float().cpu().numpy()
            gt, pt = (val[2] - val[3])[i, 0].clamp_min(0).cpu().numpy(), out[1][i, 0].float().cpu().numpy()
            gp, pp = val[0][i, 0].cpu().numpy() / NPART, out[2][i].argmax(0).float().cpu().numpy() / NPART
            inp = np.maximum(vin[i, 0].cpu().numpy() * 0.35, vin[i, 1:].amax(0).cpu().numpy())
            pm = out[2][i].argmax(0).cpu().numpy() > 0
            cols = [np.repeat(inp[..., None], 3, -1), lut(gz, m), lut(pz, pm), lut(gt, m), lut(pt, pm), lut(gp, m), lut(pp, pm)]
            tiles.append(np.concatenate(cols, 1))
        img = (np.clip(np.concatenate(tiles, 0), 0, 1) * 255).astype(np.uint8)
        Image.fromarray(img).save(os.path.join(a.out, "preview.png"))

    def save(step):
        tmp = ckpt + ".tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "args": vars(a)}, tmp)
        os.replace(tmp, ckpt)

    step = 0
    tl = time.time()
    while step < a.steps:
        if (time.time() - t0) / 3600 > a.max_hours:
            print(f"max hours reached at step {step}", flush=True)
            break
        have = counter.value
        idx = rng.integers(VAL, max(VAL + 1, have), a.batch)
        with torch.no_grad():
            pf, pb, zf, zb, kp = augment(*batch(idx))
            x = inputs(pf, kp)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            out = model(x)
        loss, parts = losses(out, pf, pb, zf, zb, kp)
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
            print(f"step {step} loss {loss.item():.4f} " + " ".join(f"{k} {v.item():.4f}" for k, v in parts.items())
                  + f" lr {sched.get_last_lr()[0]:.2e} have {have} {dt:.1f}s/100", flush=True)
        if step % a.every == 0:
            evaluate(step)
            save(step)

    if step == 0:
        raise SystemExit("no training steps were run")
    evaluate(step)
    save(step)
    model.eval().cpu()
    torch.onnx.export(model, torch.zeros(1, 1 + NKP, res, res), os.path.join(a.out, "g-figure-shape.onnx"),
                      input_names=["x"], output_names=["zf", "thick", "part_f", "part_b", "kpz"], opset_version=17, **({"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}),
                      dynamic_axes={"x": {0: "b"}})
    json.dump({"res": res, "sigma_px": 1.5, "steps": step, "parts": ludki.PARTS, "keypoints": ludki.COCO,
               "hours": round((time.time() - t0) / 3600, 3)}, open(os.path.join(a.out, "g-figure-shape.json"), "w"), indent=1)
    gen.terminate()
    print(f"done: {step} steps", flush=True)


if __name__ == "__main__":
    main()
