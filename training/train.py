#!/usr/bin/env python3
"""Train a small 2x super-resolution model for text, screenshots and UI.

The network is SRVGGNetCompact (the "Compact" architecture of Real-ESRGAN), defined here with the
same layer names spandrel uses, so the exported .safetensors file loads in upscale2pdf as is.

  python gen_data.py --out data --count 4000 --jp
  python train.py --data data --out runs/text2x
  -> runs/text2x/2x-text-compact.safetensors (copy it into ../models/)

Training resumes from runs/<name>/last.pt when it exists. Uses CUDA, then Apple MPS, then the CPU.
"""
import argparse
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn


class SRVGGNetCompact(nn.Module):
    """Same structure and parameter names as spandrel's Compact (body.N.*)."""

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=48, num_conv=12, upscale=2):
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList([nn.Conv2d(num_in_ch, num_feat, 3, 1, 1), nn.PReLU(num_feat)])
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        return self.upsampler(out) + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


def load_pairs(data, scale):
    hr_dir, lr_dir = Path(data, "hr"), Path(data, "lr")
    names = sorted(p.name for p in hr_dir.glob("*.png"))
    if not names:
        sys.exit(f"no images in {hr_dir} (run gen_data.py first)")
    pairs = []
    for n in names:
        hr = np.asarray(Image.open(hr_dir / n).convert("RGB"))
        lr = np.asarray(Image.open(lr_dir / n).convert("RGB"))
        if hr.shape[0] != lr.shape[0] * scale or hr.shape[1] != lr.shape[1] * scale:
            sys.exit(f"{n}: HR {hr.shape[:2]} is not {scale}x LR {lr.shape[:2]}")
        pairs.append((lr, hr))
    return pairs


def batch(pairs, n, patch, scale, rng):
    """n random aligned crops: LR patch x patch, HR (patch*scale)^2, float in 0..1, NCHW."""
    lrs, hrs = [], []
    for _ in range(n):
        lr, hr = pairs[rng.randrange(len(pairs))]
        y = rng.randrange(lr.shape[0] - patch + 1)
        x = rng.randrange(lr.shape[1] - patch + 1)
        lrs.append(lr[y:y + patch, x:x + patch])
        hrs.append(hr[y * scale:(y + patch) * scale, x * scale:(x + patch) * scale])
    to_t = lambda a: torch.from_numpy(np.stack(a)).permute(0, 3, 1, 2).float().div_(255)
    return to_t(lrs), to_t(hrs)


def edge_loss(sr, hr):
    """L1 on horizontal and vertical differences: keeps strokes and edges crisp."""
    dx = lambda t: t[..., :, 1:] - t[..., :, :-1]
    dy = lambda t: t[..., 1:, :] - t[..., :-1, :]
    return F.l1_loss(dx(sr), dx(hr)) + F.l1_loss(dy(sr), dy(hr))


def psnr(a, b):
    mse = F.mse_loss(a.clamp(0, 1), b).item()
    return 10 * math.log10(1 / max(mse, 1e-10))


@torch.no_grad()
def validate(model, pairs, scale, device):
    model.eval()
    res = {"model": 0.0, "bicubic": 0.0, "nearest": 0.0}
    for lr, hr in pairs:
        x = torch.from_numpy(lr.copy()).permute(2, 0, 1)[None].float().div(255).to(device)
        y = torch.from_numpy(hr.copy()).permute(2, 0, 1)[None].float().div(255).to(device)
        res["model"] += psnr(model(x), y)
        res["bicubic"] += psnr(F.interpolate(x, scale_factor=scale, mode="bicubic"), y)
        res["nearest"] += psnr(F.interpolate(x, scale_factor=scale, mode="nearest"), y)
    model.train()
    return {k: v / len(pairs) for k, v in res.items()}


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def export(model, path):
    from safetensors.torch import save_file
    state = {k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(path))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder made by gen_data.py (hr/ and lr/)")
    ap.add_argument("--out", default="runs/text2x", help="run folder (checkpoints and the exported model)")
    ap.add_argument("--name", default="2x-text-compact", help="file name of the exported model")
    ap.add_argument("--steps", type=int, default=60000, help="training steps")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patch", type=int, default=64, help="LR crop size in px (HR is 2x)")
    ap.add_argument("--lr", type=float, default=5e-4, help="peak learning rate (cosine decay)")
    ap.add_argument("--feat", type=int, default=48, help="channels per layer")
    ap.add_argument("--conv", type=int, default=12, help="number of 3x3 conv layers")
    ap.add_argument("--mse-steps", type=float, default=0.3,
                    help="fraction of steps trained with MSE first (L1 alone tends to stall at nearest-neighbor)")
    ap.add_argument("--edge-weight", type=float, default=0.5, help="weight of the edge loss in the L1 phase")
    ap.add_argument("--val", type=int, default=50, help="images held out for validation")
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    scale = 2

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pairs = load_pairs(args.data, scale)
    n_val = min(args.val, len(pairs) // 10)
    val, train = pairs[:n_val], pairs[n_val:]
    if min(lr.shape[0] for lr, _ in train) < args.patch:
        sys.exit(f"--patch {args.patch} is larger than the LR images")
    print(f"data: {len(train)} train, {len(val)} val | device: {device}")

    model = SRVGGNetCompact(num_feat=args.feat, num_conv=args.conv, upscale=scale).to(device)
    print(f"model: Compact {args.feat}nf {args.conv}nc x{scale}, "
          f"{sum(p.numel() for p in model.parameters()):,} params")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0)
    warmup = min(1000, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup
        else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, args.steps - warmup)))))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    step, best = 0, -1.0
    ckpt = out / "last.pt"
    if ckpt.exists():
        st = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step, best = st["step"], st["best"]
        print(f"resumed from {ckpt} at step {step}")

    final = out / f"{args.name}.safetensors"
    t0, run_loss = time.time(), 0.0
    model.train()
    while step < args.steps:
        lr_b, hr_b = batch(train, args.batch, args.patch, scale, rng)
        lr_b, hr_b = lr_b.to(device, non_blocking=True), hr_b.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            sr = model(lr_b)
        sr = sr.float()
        if step < args.mse_steps * args.steps:
            loss = F.mse_loss(sr, hr_b)
        else:
            loss = F.l1_loss(sr, hr_b) + args.edge_weight * edge_loss(sr, hr_b)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        run_loss += loss.item()

        if step % 100 == 0:
            rate = 100 / (time.time() - t0)
            print(f"step {step}/{args.steps}  loss {run_loss / 100:.4f}  "
                  f"lr {sched.get_last_lr()[0]:.2e}  {rate:.1f} it/s", flush=True)
            t0, run_loss = time.time(), 0.0

        if step % args.val_every == 0 or step == args.steps:
            v = validate(model, val, scale, device)
            note = ""
            if v["model"] > best:
                best = v["model"]
                export(model, final)
                note = f"  -> saved {final}"
            print(f"val PSNR  model {v['model']:.2f} dB  bicubic {v['bicubic']:.2f}  "
                  f"nearest {v['nearest']:.2f}{note}", flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step, "best": best}, ckpt)
            t0 = time.time()

    print(f"done. best val PSNR {best:.2f} dB. Model: {final}")


if __name__ == "__main__":
    main()
