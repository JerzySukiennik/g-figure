"""Train G-Figure net A on COCO 2017: a crop around one person in, that person's mask and 17 keypoint heatmaps out."""

import argparse
import inspect
import glob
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

from gfigure.nets import CutNet, NKP

COCO_FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]
S = 256


def find(root, pattern):
    hits = sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))
    if not hits:
        raise SystemExit(f"not found under {root}: {pattern}")
    return hits[0]


def instances(ann, img_dir, min_kp):
    d = json.load(open(ann))
    imgs = {im["id"]: im for im in d["images"]}
    out = []
    for a in d["annotations"]:
        if a.get("iscrowd") or a.get("num_keypoints", 0) < min_kp or not isinstance(a["segmentation"], list):
            continue
        x, y, w, h = a["bbox"]
        if h < 96 or w < 24:
            continue
        im = imgs[a["image_id"]]
        kp = np.array(a["keypoints"], np.float32).reshape(17, 3)
        ankles = int(kp[15, 2] > 0) + int(kp[16, 2] > 0)
        out.append(dict(file=os.path.join(img_dir, im["file_name"]), h=im["height"], w=im["width"],
                        seg=a["segmentation"], bbox=a["bbox"], kp=kp, weight=1.0 + ankles))
    return out


class Crops(torch.utils.data.Dataset):
    def __init__(self, items, train, seed=0):
        self.items, self.train, self.seed = items, train, seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from pycocotools import mask as mu
        cv2.setNumThreads(0)
        it = self.items[i]
        rng = np.random.default_rng(None if self.train else self.seed + i)
        img = cv2.imread(it["file"], cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        rle = mu.merge(mu.frPyObjects(it["seg"], it["h"], it["w"]))
        m = mu.decode(rle).astype(np.float32)
        x, y, w, h = it["bbox"]
        cx, cy = x + w / 2, y + h / 2
        if self.train:
            side = max(w, h) * (math.exp(rng.uniform(math.log(1.1), math.log(1.7))) if rng.random() < 0.85 else rng.uniform(1.7, 3.2))
            cx += rng.uniform(-0.08, 0.08) * side
            cy += rng.uniform(-0.08, 0.08) * side
            ang = rng.uniform(-12, 12) if rng.random() < 0.5 else 0.0
            flip = rng.random() < 0.5
            fill = [int(rng.integers(0, 256))] * 3
        else:
            side, ang, flip, fill = max(w, h) * 1.35, 0.0, False, [127] * 3
        M = cv2.getRotationMatrix2D((cx, cy), ang, S / side)
        M[:, 2] += (S / 2 - cx, S / 2 - cy)
        crop = cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
        mk = cv2.warpAffine(m, M, (S, S), flags=cv2.INTER_LINEAR) > 0.5
        kp = it["kp"].copy()
        pts = kp[:, :2] @ M[:, :2].T + M[:, 2]
        vis = (kp[:, 2] > 0) & (pts[:, 0] >= 0) & (pts[:, 0] < S) & (pts[:, 1] >= 0) & (pts[:, 1] < S)
        if flip:
            crop, mk = crop[:, ::-1], mk[:, ::-1]
            pts[:, 0] = S - 1 - pts[:, 0]
            pts, vis = pts[COCO_FLIP], vis[COCO_FLIP]
        crop = crop.astype(np.float32) / 255
        if self.train:
            crop = crop * rng.uniform(0.7, 1.3) + rng.uniform(-0.08, 0.08)
            mean = crop.mean()
            crop = (crop - mean) * rng.uniform(0.75, 1.3) + mean
            gray = crop.mean(-1, keepdims=True)
            sat = 0.0 if rng.random() < 0.05 else rng.uniform(0.6, 1.4)
            crop = gray + (crop - gray) * sat
        crop = np.clip(crop, 0, 1) * 2 - 1
        k = np.zeros((NKP, 3), np.float32)
        k[:, :2] = (pts + 0.5) / S * 2 - 1
        k[:, 2] = vis
        return (torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1))),
                torch.from_numpy(np.ascontiguousarray(mk[None]).astype(np.float32)), torch.from_numpy(k))


def decode(heat):
    B, K, H, W = heat.shape
    flat = heat.flatten(2)
    score, idx = flat.max(-1)
    ys, xs = (idx // W).float(), (idx % W).float()
    return torch.stack([(xs + 0.5) / W * 2 - 1, (ys + 0.5) / H * 2 - 1], -1), score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", default="/kaggle/input")
    ap.add_argument("--out", default=os.path.join(ROOT, "Niepotrzebne", "cut-run"))
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-hours", type=float, default=4.0)
    ap.add_argument("--every", type=int, default=2500)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--min-kp", type=int, default=6)
    ap.add_argument("--val-n", type=int, default=512)
    ap.add_argument("--cpu-threads", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.cpu_threads:
        torch.set_num_threads(a.cpu_threads)
    t0 = time.time()
    tr_ann = find(a.coco, "person_keypoints_train2017.json")
    va_ann = find(a.coco, "person_keypoints_val2017.json")
    tr_dir = os.path.dirname(find(a.coco, "train2017/*.jpg"))
    va_dir = os.path.dirname(find(a.coco, "val2017/*.jpg"))
    train = instances(tr_ann, tr_dir, a.min_kp)
    val = instances(va_ann, va_dir, a.min_kp)[:a.val_n]
    print(f"train {len(train)} val {len(val)} instances, loaded in {time.time() - t0:.0f}s", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = torch.tensor([it["weight"] for it in train], dtype=torch.double)
    sampler = torch.utils.data.WeightedRandomSampler(weights, a.steps * a.batch, replacement=True)
    loader = torch.utils.data.DataLoader(Crops(train, True), batch_size=a.batch, sampler=sampler, num_workers=a.workers,
                                         pin_memory=dev.type == "cuda", drop_last=True, persistent_workers=a.workers > 0)
    vx, vm, vk = (torch.stack(t) for t in zip(*[Crops(val, False)[i] for i in range(len(val))]))

    H = S // 4
    lin = (torch.arange(H, device=dev, dtype=torch.float32) + 0.5) / H * 2 - 1
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")
    sigma = 2.0 * 2 / H

    def heat_target(k):
        d2 = (gx[None, None] - k[..., 0, None, None]) ** 2 + (gy[None, None] - k[..., 1, None, None]) ** 2
        return torch.exp(-d2 / (2 * sigma ** 2))

    def losses(out, m, k):
        ml, hm = out
        ml, hm = ml.float(), hm.float()
        bce = F.binary_cross_entropy_with_logits(ml, m)
        p = torch.sigmoid(ml)
        dice = 1 - (2 * (p * m).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + m.sum((1, 2, 3)) + 1)
        vis = k[..., 2]
        l_hm = (((hm - heat_target(k)) ** 2).mean((2, 3)) * vis).sum() / vis.sum().clamp_min(1) * 100
        return bce + dice.mean() + l_hm, dict(bce=bce, dice=dice.mean(), heat=l_hm)

    model = CutNet().to(dev)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M on {dev}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warmup = min(1000, a.steps // 10 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    amp = dev.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    ckpt = os.path.join(a.out, "cut.pt")
    log = open(os.path.join(a.out, "log.jsonl"), "a")

    def evaluate(step):
        model.eval()
        ious, pck, parts = [], [], {}
        with torch.no_grad():
            for i in range(0, len(vx), 64):
                x, m, k = vx[i:i + 64].to(dev), vm[i:i + 64].to(dev), vk[i:i + 64].to(dev)
                out = model(x)
                _, p = losses(out, m, k)
                for kk, vv in p.items():
                    parts[kk] = parts.get(kk, 0) + float(vv) * len(x)
                pm = out[0] > 0
                inter = (pm & (m > 0.5)).sum((1, 2, 3)).float()
                union = (pm | (m > 0.5)).sum((1, 2, 3)).float().clamp_min(1)
                ious.append(inter / union)
                xy, _ = decode(out[1].float())
                ok = ((xy - k[..., :2]).norm(dim=-1) < 0.1).float()
                pck.append((ok * k[..., 2]).sum() / k[..., 2].sum().clamp_min(1))
        model.train()
        row = {"step": step, "val": {kk: round(vv / len(vx), 5) for kk, vv in parts.items()},
               "iou": round(float(torch.cat(ious).mean()), 4), "pck": round(float(torch.stack(pck).mean()), 4),
               "hours": round((time.time() - t0) / 3600, 3)}
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()
        n = min(8, len(vx))
        with torch.no_grad():
            out = model(vx[:n].to(dev))
        xy, _ = decode(out[1].float())
        tiles = []
        for i in range(n):
            img = ((vx[i].numpy().transpose(1, 2, 0) + 1) / 2 * 255).astype(np.uint8).copy()
            pm = (out[0][i, 0] > 0).cpu().numpy()
            img[pm] = (img[pm] * 0.55 + np.array([60, 230, 120]) * 0.45).astype(np.uint8)
            pts = ((xy[i].cpu().numpy() + 1) / 2 * S).astype(int)
            for p, q in BONES:
                cv2.line(img, tuple(pts[p]), tuple(pts[q]), (255, 220, 40), 2)
            for p in pts:
                cv2.circle(img, tuple(p), 3, (255, 60, 60), -1)
            tiles.append(img)
        tiles += [np.zeros_like(tiles[0])] * (8 - n)
        sheet = np.concatenate([np.concatenate(tiles[:4], 1), np.concatenate(tiles[4:], 1)], 0)
        cv2.imwrite(os.path.join(a.out, "preview.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))

    def save(step):
        tmp = ckpt + ".tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "args": vars(a)}, tmp)
        os.replace(tmp, ckpt)

    step = 0
    tl = time.time()
    for x, m, k in loader:
        if (time.time() - t0) / 3600 > a.max_hours:
            print(f"max hours reached at step {step}", flush=True)
            break
        x, m, k = x.to(dev, non_blocking=True), m.to(dev, non_blocking=True), k.to(dev, non_blocking=True)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            out = model(x)
        loss, parts = losses(out, m, k)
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
            print(f"step {step} loss {loss.item():.4f} " + " ".join(f"{kk} {vv.item():.4f}" for kk, vv in parts.items())
                  + f" lr {sched.get_last_lr()[0]:.2e} {dt:.1f}s/100", flush=True)
        if step % a.every == 0:
            evaluate(step)
            save(step)
        if step >= a.steps:
            break

    if step == 0:
        raise SystemExit("no training steps were run")
    evaluate(step)
    save(step)
    model.eval().cpu()
    torch.onnx.export(model, torch.zeros(1, 3, S, S), os.path.join(a.out, "g-figure-cut.onnx"), input_names=["x"],
                      output_names=["mask", "heat"], opset_version=17, **({"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}), dynamic_axes={"x": {0: "b"}})
    json.dump({"res": S, "heat_res": H, "input": "rgb/255*2-1", "steps": step, "keypoints_flip": COCO_FLIP,
               "hours": round((time.time() - t0) / 3600, 3)}, open(os.path.join(a.out, "g-figure-cut.json"), "w"), indent=1)
    print(f"done: {step} steps", flush=True)


if __name__ == "__main__":
    main()
