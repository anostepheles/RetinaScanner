"""Train the findings (segmentation) models.

  python train_seg.py --task fundus_seg --manifests data/manifests/fundusseg_*.csv
  python train_seg.py --task oct_seg    --manifests data/manifests/octseg_*.csv
"""
import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from retinascan import data as D  # noqa: E402
from retinascan.labels import TASKS  # noqa: E402
from retinascan.models import make_seg, masked_seg_loss  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["fundus_seg", "oct_seg"], required=True)
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--encoder", default="mobilenet_v2")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--repeat", type=int, default=4, help="seg sets are small: show each image N times per epoch")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--out", default="checkpoints")
    a = ap.parse_args()

    D.seed_everything(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    channels = TASKS[a.task]["labels"]
    files = []
    for p in a.manifests:
        files += sorted(glob.glob(p)) or [p]
    df = D.load_manifests(files)
    tr, va = D.split(df, val_frac=0.15)
    print(f"train {len(tr)}  val {len(va)}  sources: {df['source'].value_counts().to_dict()}")
    fundus = a.task == "fundus_seg"
    tr_ds = D.SegDataset(tr, channels, a.size, True, fundus)
    va_ds = D.SegDataset(va, channels, a.size, False, fundus)
    sampler = D.balanced_sampler(tr, len(tr) * a.repeat)
    tl = DataLoader(tr_ds, a.batch, sampler=sampler, num_workers=a.workers, drop_last=len(tr) > a.batch,
                    worker_init_fn=D.worker_init, pin_memory=dev == "cuda")
    vl = DataLoader(va_ds, a.batch, shuffle=False, num_workers=a.workers)

    net = make_seg(a.encoder, len(channels), pretrained=not a.no_pretrained).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * max(1, len(tl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    best = -1.0

    for ep in range(a.epochs):
        net.train()
        t0, tot, n = time.time(), 0.0, 0
        for b in tl:
            x, m, av = b["x"].to(dev), b["m"].to(dev), b["avail"].to(dev)
            with torch.autocast(dev, enabled=dev == "cuda"):
                logits = net(x)
            loss = masked_seg_loss(logits.float(), m, av)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(x)
            n += len(x)

        net.eval()
        inter = np.zeros(len(channels))
        denom = np.zeros(len(channels))
        with torch.no_grad():
            for b in vl:
                p = (torch.sigmoid(net(b["x"].to(dev))) > 0.5).float().cpu()
                m, av = b["m"], b["avail"]
                inter += ((p * m).sum((2, 3)) * av).sum(0).numpy()
                denom += ((p.sum((2, 3)) + m.sum((2, 3))) * av).sum(0).numpy()
        dice = {c: float(2 * inter[i] / denom[i]) for i, c in enumerate(channels) if denom[i] > 0}
        score = float(np.mean(list(dice.values()))) if dice else 0.0
        print(f"epoch {ep + 1}/{a.epochs}  loss {tot / max(n, 1):.4f}  mean dice {score:.4f}  "
              f"({time.time() - t0:.0f}s)\n   per-channel dice: { {k: round(v, 3) for k, v in dice.items()} }")
        ckpt = {"state_dict": net.state_dict(), "task": a.task, "encoder": a.encoder, "size": a.size,
                "labels": channels, "thresholds": [0.5] * len(channels),
                "metrics": {"dice": dice, "mean_dice": score}, "epoch": ep + 1}
        torch.save(ckpt, out / f"{a.task}_last.pt")
        if score >= best:
            best = score
            torch.save(ckpt, out / f"{a.task}_best.pt")
            print(f"   saved best -> {out / a.task}_best.pt")
    (out / f"{a.task}_metrics.json").write_text(json.dumps(torch.load(out / f"{a.task}_best.pt",
                                                                       map_location="cpu")["metrics"], indent=2))


if __name__ == "__main__":
    main()
