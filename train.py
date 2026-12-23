"""Train SCBS-Net on TSIRMT or NUDT-MIRSDT."""


from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from data import build_dataset
from losses import BackgroundAwareLoss, segmentation_metrics
from model import SCBSNet, count_parameters


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="", help="dataset root; default: dataset/<dataset>")
    p.add_argument("--dataset", choices=["nudt", "tsirmt"], default="tsirmt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--frames", type=int, default=5)
    p.add_argument("--resize", type=int, default=0, help="0 keeps original resolution")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--base", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--pos-weight", type=float, default=4.0, help="foreground weight in the balanced BCE term")
    p.add_argument("--bce-weight", type=float, default=0.45)
    p.add_argument("--tversky-weight", type=float, default=0.50)
    p.add_argument("--boundary-weight", type=float, default=0.05)
    p.add_argument("--hard-negative-weight", type=float, default=3.0)
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--aux-weight", type=float, default=0.2, help="weight for multi-scale auxiliary losses")
    p.add_argument("--aux2-weight", type=float, default=None,
                   help="second auxiliary loss weight; defaults to half of --aux-weight")
    p.add_argument("--bright-negative-weight", type=float, default=2.0)
    p.add_argument("--bright-threshold", type=float, default=0.75)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--out", default="runs/scbs_net")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--log-interval", type=int, default=0, help="print progress every N batches; 0 disables batch logs")
    return p.parse_args()


def run_epoch(model, loader, criterion, optimizer, device, scaler, amp, amp_dtype=torch.float16, aux_weight=0.0, aux2_weight=None, train=True, log_interval=25, phase="train"):
    model.train(train)
    if aux2_weight is None:
        aux2_weight = 0.5 * aux_weight
    totals = {k: 0.0 for k in ("loss", "precision", "recall", "iou", "f1", "false_alarm_pixels")}
    total_steps = len(loader)
    started = time.time()
    for step, (images, target) in enumerate(loader, 1):
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            with autocast("cuda", dtype=amp_dtype, enabled=amp):
                output = model(images)
            if isinstance(output, tuple):
                logits, aux_logits = output
            else:
                logits, aux_logits = output, ()
            # Keep the numerically sensitive loss in FP32 under AMP.
            loss = criterion(logits.float(), target.float(), image=images[:, :, -1])
            if aux_logits:
                loss = loss + aux_weight * criterion(aux_logits[0].float(), target.float(), image=images[:, :, -1])
                loss = loss + aux2_weight * criterion(aux_logits[1].float(), target.float(), image=images[:, :, -1])
            if not torch.isfinite(loss):
                if train:
                    optimizer.zero_grad(set_to_none=True)
                continue
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                if not torch.isfinite(grad_norm):
                    optimizer.zero_grad(set_to_none=True)
                    if scaler.is_enabled():
                        scaler.update()
                    continue
                scaler.step(optimizer)
                scaler.update()
        totals["loss"] += loss.item()
        metrics = segmentation_metrics(logits.detach().float(), target)
        for k, v in metrics.items():
            totals[k] += v
        if log_interval > 0 and (step == 1 or step % log_interval == 0 or step == total_steps):
            elapsed = time.time() - started
            sec_per_batch = elapsed / step
            remaining = sec_per_batch * max(total_steps - step, 0)
            print(f"  {phase}: {step}/{total_steps} batches, loss={loss.item():.4f}, "
                  f"{sec_per_batch:.2f}s/batch, ETA={remaining / 60:.1f} min", flush=True)
    return {k: v / max(total_steps, 1) for k, v in totals.items()}


def main():
    args = parse_args()
    if not args.data:
        dataset_dir = "NUDT-MIRSDT" if args.dataset == "nudt" else "TSIRMT"
        args.data = str(Path(__file__).resolve().parent / "dataset" / dataset_dir)
    if not Path(args.data).is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {args.data}. Place the dataset under dataset/ or pass --data.")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    size = args.resize if args.resize > 0 else None
    # Use the dataset partitions for training and validation.
    train_ds = build_dataset(args.data, "train", sequence_length=args.frames, stride=args.stride,
                             resize=size, augment=True, seed=args.seed)
    val_ds = build_dataset(args.data, "val", sequence_length=args.frames, stride=max(args.stride, 2),
                           resize=size, augment=False, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.workers,
                            pin_memory=torch.cuda.is_available())

    model = SCBSNet(base=args.base, timesteps=args.frames, return_aux=True).to(device)
    criterion = BackgroundAwareLoss(pos_weight=args.pos_weight, bce_weight=args.bce_weight, tversky_weight=args.tversky_weight, boundary_weight=args.boundary_weight, focal_gamma=args.focal_gamma, hard_negative_weight=args.hard_negative_weight, bright_negative_weight=args.bright_negative_weight, bright_threshold=args.bright_threshold)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.02)
    amp_enabled = args.amp and device.type == "cuda"
    amp_dtype = (torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16)
    scaler = GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose an empty run directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    best_iou = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_stats = run_epoch(model, train_loader, criterion, optimizer, device, scaler, amp_enabled, amp_dtype=amp_dtype, aux_weight=args.aux_weight, aux2_weight=args.aux2_weight, train=True, log_interval=args.log_interval, phase="train")
        val_stats = run_epoch(model, val_loader, criterion, optimizer, device, scaler, amp_enabled, amp_dtype=amp_dtype, aux_weight=0.0, train=False, log_interval=args.log_interval, phase="val")
        scheduler.step()
        record = {"epoch": epoch, "lr": scheduler.get_last_lr()[0], "train": train_stats, "val": val_stats,
                  "seconds": time.time() - start}
        history.append(record)
        print(f"epoch={epoch:03d} loss={train_stats['loss']:.4f} val_iou={val_stats['iou']:.4f} "
              f"val_f1={val_stats['f1']:.4f} val_recall={val_stats['recall']:.4f}")
        torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch}, out / "last.pt")
        if val_stats["iou"] > best_iou:
            best_iou = val_stats["iou"]
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch,
                        "metrics": val_stats}, out / "best.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

