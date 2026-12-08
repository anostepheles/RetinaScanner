"""Train the classifiers.

  python train_cls.py --task fundus_cls --manifests data/manifests/fundus_*.csv
  python train_cls.py --task oct_cls    --manifests data/manifests/oct_*.csv
  python train_cls.py --task router     --manifests data/manifests/*.csv --other-dir my_other_photos --imagenette
"""
import argparse
import glob
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from retinascan import data as D  # noqa: E402
from retinascan.labels import DR_GRADES, TASKS  # noqa: E402
from retinascan.models import ClsNet, masked_bce  # noqa: E402


def expand(patterns):
    out = []
    for p in patterns:
        out += sorted(glob.glob(p)) or [p]
    return out


def build_router_items(manifests, other_dirs, imagenette, data_root, max_per_class):
    fundus, oct_ = [], []
    for m in manifests:
        name = Path(m).name
        import pandas as pd
        df = pd.read_csv(m)
        col = "path" if "path" in df.columns else "image"
        paths = df[col].tolist()
        if name.startswith("fundus"):
            fundus += paths
        elif name.startswith("oct"):
            oct_ += paths
    other = []
    for d in other_dirs or []:
        other += [str(p) for p in D.list_images(d)]
    extra = None
    if imagenette:
        from torchvision.datasets import Imagenette
        extra = Imagenette(data_root, split="train", size="320px", download=not (Path(data_root) / "imagenette2-320").exists())
        other += list(range(len(extra)))
    random.seed(0)
    items = []
    for cls, lst in enumerate([fundus, oct_, other]):
        lst = list(dict.fromkeys(lst))
        random.shuffle(lst)
        items += [(p, cls) for p in lst[:max_per_class]]
        print(f"  router class {cls}: {min(len(lst), max_per_class)} images")
    if not other:
        print("WARNING: no 'other' images. Use --imagenette and/or --other-dir so the router can say 'not retina'.")
    return items, extra


def thresholds_and_auc(probs, y, labels):
    aucs, ths = {}, []
    for j, lab in enumerate(labels):
        k = y[:, j] >= 0
        yt, pp = y[k, j], probs[k, j]
        if k.sum() < 5 or yt.min() == yt.max():
            ths.append(0.5)
            continue
        aucs[lab] = float(roc_auc_score(yt, pp))
        fpr, tpr, th = roc_curve(yt, pp)
        best = int(np.argmax(tpr - fpr))  # Youden J
        ths.append(float(np.clip(th[best], 0.05, 0.95)))
    return aucs, ths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["router", "fundus_cls", "oct_cls"], required=True)
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--size", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epoch-samples", type=int, default=20000, help="images drawn per epoch (balanced by source)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--other-dir", nargs="*", default=[])
    ap.add_argument("--imagenette", action="store_true")
    ap.add_argument("--max-per-class", type=int, default=15000)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--resume", default=None)
    a = ap.parse_args()

    D.seed_everything(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    labels = TASKS[a.task]["labels"]
    manifests = expand(a.manifests)
    is_router = a.task == "router"
    backbone = a.backbone or ("mobilenetv3_large_100" if is_router else "efficientnet_b0")
    size = a.size or (224 if is_router else 384)
    fundus = a.task == "fundus_cls"
    n_grades = len(DR_GRADES) if fundus else 0

    if is_router:
        items, extra = build_router_items(manifests, a.other_dir, a.imagenette, a.data_root, a.max_per_class)
        random.shuffle(items)
        nv = max(1, int(0.1 * len(items)))
        tr_ds = D.RouterDataset(items[nv:], size, True, extra)
        va_ds = D.RouterDataset(items[:nv], size, False, extra)
        sampler, pos_weight = None, None
    else:
        df = D.load_manifests(manifests)
        for c in labels:
            if c not in df.columns:
                df[c] = -1
        tr, va = D.split(df)
        print(f"train {len(tr)}  val {len(va)}  sources: {df['source'].value_counts().to_dict()}")
        tr_ds = D.ClsDataset(tr, labels, size, True, fundus, "dr_grade" if fundus else None)
        va_ds = D.ClsDataset(va, labels, size, False, fundus, "dr_grade" if fundus else None)
        sampler = D.balanced_sampler(tr, min(a.epoch_samples, max(len(tr), 1) * 3))
        y = tr_ds.labels
        pos = (y == 1).sum(0)
        neg = (y == 0).sum(0)
        pos_weight = torch.tensor(np.clip(neg / np.maximum(pos, 1), 1, 20), dtype=torch.float32, device=dev)

    tl = DataLoader(tr_ds, a.batch, sampler=sampler, shuffle=sampler is None, num_workers=a.workers,
                    drop_last=len(tr_ds) > a.batch, worker_init_fn=D.worker_init, pin_memory=dev == "cuda")
    vl = DataLoader(va_ds, a.batch, shuffle=False, num_workers=a.workers)

    net = ClsNet(backbone, len(labels), n_grades, pretrained=not a.no_pretrained, multilabel=not is_router).to(dev)
    if a.resume:
        net.load_state_dict(torch.load(a.resume, map_location=dev)["state_dict"])
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * max(1, len(tl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    best = -1.0

    for ep in range(a.epochs):
        net.train()
        t0, tot, n = time.time(), 0.0, 0
        for b in tl:
            x, yb = b["x"].to(dev, non_blocking=True), b["y"].to(dev)
            with torch.autocast(dev, enabled=dev == "cuda"):
                outs = net(x)
                if is_router:
                    loss = F.cross_entropy(outs[0], yb.long(), label_smoothing=0.05)
                else:
                    loss = masked_bce(outs[0].float(), yb, pos_weight)
                    if n_grades:
                        g = b["grade"].to(dev)
                        if (g >= 0).any():
                            loss = loss + 0.5 * F.cross_entropy(outs[1].float(), g, ignore_index=-1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(x)
            n += len(x)

        # ---- validation
        net.eval()
        P, Y, G, GP = [], [], [], []
        with torch.no_grad():
            for b in vl:
                outs = net(b["x"].to(dev))
                P.append((F.softmax(outs[0], 1) if is_router else torch.sigmoid(outs[0])).float().cpu().numpy())
                Y.append(b["y"].numpy())
                if n_grades:
                    G.append(b["grade"].numpy())
                    GP.append(outs[1].argmax(1).cpu().numpy())
        P, Y = np.concatenate(P), np.concatenate(Y)
        metrics = {}
        if is_router:
            metrics["accuracy"] = float((P.argmax(1) == Y).mean())
            score, ths = metrics["accuracy"], [0.5] * len(labels)
        else:
            aucs, ths = thresholds_and_auc(P, Y, labels)
            metrics["auc"] = aucs
            score = float(np.mean(list(aucs.values()))) if aucs else 0.0
            metrics["mean_auc"] = score
            if n_grades:
                G, GP = np.concatenate(G), np.concatenate(GP)
                k = G >= 0
                if k.sum() > 5 and len(set(G[k])) > 1:
                    metrics["dr_grade_kappa"] = float(cohen_kappa_score(G[k], GP[k], weights="quadratic"))
        print(f"epoch {ep + 1}/{a.epochs}  loss {tot / max(n, 1):.4f}  val score {score:.4f}  "
              f"({time.time() - t0:.0f}s)")
        if not is_router:
            print("   per-label AUC:", {k: round(v, 3) for k, v in metrics["auc"].items()})
            if "dr_grade_kappa" in metrics:
                print(f"   DR grade quadratic kappa: {metrics['dr_grade_kappa']:.3f}")
        ckpt = {"state_dict": net.state_dict(), "task": a.task, "backbone": backbone, "size": size,
                "labels": labels, "n_grades": n_grades, "thresholds": ths, "metrics": metrics, "epoch": ep + 1}
        torch.save(ckpt, out / f"{a.task}_last.pt")
        if score >= best:
            best = score
            torch.save(ckpt, out / f"{a.task}_best.pt")
            print(f"   saved best -> {out / a.task}_best.pt")
    (out / f"{a.task}_metrics.json").write_text(json.dumps(torch.load(out / f"{a.task}_best.pt",
                                                                       map_location="cpu")["metrics"], indent=2))


if __name__ == "__main__":
    main()
