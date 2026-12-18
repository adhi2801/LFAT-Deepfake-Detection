"""Train one model variant on the train split; select the epoch on VAL AUC; never read the test split.

    python -m lfat.train --index data/index.csv --variant lfat --seed 0 --out runs/lfat_s0
    python -m lfat.train --index data/index.csv --variant mobilenetv2 --seed 0 --out runs/mnv2_s0

Variants (the ablation ladder, each adds one component):
    mobilenetv2   spatial only                         (baseline, = the notebook model)
    fft           + frequency descriptor, concatenated
    fft_fam       + frequency attention on spatial channels
    mhsa          spatial + transformer, no frequency
    lfat          everything (fft + fam + mhsa)
Writes  <out>/best.pt (weights + config + val metrics), <out>/history.csv, <out>/val_predictions.csv.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from lfat.data import FrameDataset, transforms
from lfat.model import LFAT, LFATConfig
from lfat.stats import point_metrics

VARIANTS = {
    "mobilenetv2": {"freq": False, "fam": False, "attn": False},
    "fft": {"freq": True, "fam": False, "attn": False},
    "fft_fam": {"freq": True, "fam": True, "attn": False},
    "mhsa": {"freq": False, "fam": False, "attn": True},
    "lfat": {"freq": True, "fam": True, "attn": True},
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ids, probs = [], []
    for x, _, i in loader:
        with torch.autocast(device_type="cuda", enabled=device == "cuda"):
            logits = model(x.to(device, non_blocking=True))
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        ids.append(i.numpy())
    return np.concatenate(ids), np.concatenate(probs)


def balanced_sampler_weights(labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount(labels.astype(int), minlength=2)
    return torch.as_tensor(1.0 / counts[labels.astype(int)], dtype=torch.double)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--variant", choices=list(VARIANTS), default="lfat")
    ap.add_argument("--train-datasets", default=None, help="comma list; default all datasets in the index")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-steps-per-epoch", type=int, default=None, help="cap for quick runs / smoke tests")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(args.index)
    if args.train_datasets:
        df = df[df.dataset.isin(args.train_datasets.split(","))]
    tr, va = df[df.split == "train"], df[df.split == "val"]
    print(f"train {len(tr)} frames / {tr.group.nunique()} groups, val {len(va)} / {va.group.nunique()}; "
          f"variant {args.variant}, device {device}")

    cfg = LFATConfig(**VARIANTS[args.variant], pretrained=not args.no_pretrained)
    model = LFAT(cfg).to(device)
    # Class-balanced sampling: Celeb-DF has ~2.6 fakes per real frame.
    sampler = torch.utils.data.WeightedRandomSampler(balanced_sampler_weights(tr.label.values), len(tr),
                                                     generator=torch.Generator().manual_seed(args.seed))
    dl_tr = DataLoader(FrameDataset(tr, transforms(True)), args.batch, sampler=sampler, num_workers=args.workers,
                       pin_memory=device == "cuda", drop_last=True, persistent_workers=args.workers > 0)
    dl_va = DataLoader(FrameDataset(va, transforms(False)), args.batch * 2, shuffle=False, num_workers=args.workers,
                       pin_memory=device == "cuda")

    backbone = list(model.backbone.parameters())
    rest = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": backbone, "lr": args.lr * args.backbone_lr_mult},
                             {"params": rest, "lr": args.lr}], weight_decay=args.weight_decay)
    steps = args.epochs * min(len(dl_tr), args.max_steps_per_epoch or len(dl_tr))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr * args.backbone_lr_mult, args.lr],
                                                total_steps=steps, pct_start=0.1, anneal_strategy="cos")
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    loss_fn = nn.BCEWithLogitsLoss()

    args.out.mkdir(parents=True, exist_ok=True)
    history, best, bad = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for step, (x, y, _) in enumerate(dl_tr):
            if args.max_steps_per_epoch and step >= args.max_steps_per_epoch:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                loss = loss_fn(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        ids, p = predict(model, dl_va, device)
        m = point_metrics(va.loc[ids].label.values, p)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_auc": m["auc"], "val_ap": m["ap"],
               "val_bal_acc": m["balanced_accuracy"], "sec": round(time.time() - t0, 1)}
        history.append(row)
        print(json.dumps(row))
        pd.DataFrame(history).to_csv(args.out / "history.csv", index=False)
        if m["auc"] > best:
            best, bad = m["auc"], 0
            torch.save({"state_dict": model.state_dict(), "config": VARIANTS[args.variant] | {"pretrained": False},
                        "variant": args.variant, "epoch": epoch, "seed": args.seed, "val": m}, args.out / "best.pt")
            pd.DataFrame({"row": ids, "prob": p}).to_csv(args.out / "val_predictions.csv", index=False)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop: no val AUC gain for {args.patience} epochs")
                break
    print(f"best val AUC {best:.4f}")


if __name__ == "__main__":
    main()
