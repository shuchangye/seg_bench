"""
Single run: train and evaluate one segmentation model; save checkpoint and metrics.
"""

from __future__ import annotations

import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from dataset import get_dataloaders
from metrics import compute_metrics, dice_per_class, iou_per_class
from models import get_model


# ── DDP helpers ───────────────────────────────────────────────────────────────

def _is_dist_active() -> bool:
    return dist.is_available() and dist.is_initialized()

def _rank() -> int:
    return dist.get_rank() if _is_dist_active() else 0

def _world_size() -> int:
    return dist.get_world_size() if _is_dist_active() else 1

def _is_main() -> bool:
    return _rank() == 0

def _barrier() -> None:
    if _is_dist_active():
        dist.barrier()

def _setup_ddp() -> torch.device:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return torch.device(f"cuda:{local_rank}")

def _cleanup_ddp() -> None:
    if _is_dist_active():
        dist.destroy_process_group()

def _unwrap(model: nn.Module) -> nn.Module:
    """Return the underlying module from a DDP-wrapped model."""
    return model.module if hasattr(model, "module") else model


def save_training_curve(history: dict, output_dir: Path) -> None:
    """Save training_curve.png with loss and val metrics subplots (x-axis = global step)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(history["train_steps"], history["train_loss"], linewidth=0.8, label="Train Loss")
        axes[0].set_title("Training Loss")
        axes[0].set_xlabel("Step")
        axes[0].set_ylabel("Loss")
        axes[0].legend()
        axes[0].grid(True)

        axes[1].plot(history["val_steps"], history["val_dice"], marker="o", label="Val Dice")
        axes[1].plot(history["val_steps"], history["val_iou"], marker="s", label="Val IoU")
        axes[1].set_title("Validation Metrics")
        axes[1].set_xlabel("Step")
        axes[1].set_ylabel("Score")
        axes[1].legend()
        axes[1].grid(True)

        fig.tight_layout()
        fig.savefig(output_dir / "training_curve.png", dpi=120)
        plt.close(fig)
    except ImportError:
        pass  # matplotlib not installed — skip silently


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    device: torch.device,
    global_step: int,
    train_writer: "csv.writer | None",
    epoch: int,
    *,
    sampler=None,
) -> tuple[float, int]:
    """Returns (avg_loss, new_global_step). Logs per-step loss to train_writer (rank 0 only)."""
    if sampler is not None:
        sampler.set_epoch(epoch)  # ensures different shuffling each epoch in DDP

    model.train()
    total_loss = 0.0
    n = 0
    pbar = tqdm(loader, desc="Train", leave=False, disable=not _is_main())
    for batch in pbar:
        image = batch["image"].to(device)
        target = batch["target"].to(device).float()
        num_classes = batch["num_classes"][0].item()

        optimizer.zero_grad()
        logits = model(image)
        if logits.shape[1] != num_classes:
            logits = logits[:, :num_classes]
        loss = F.binary_cross_entropy_with_logits(logits, target)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        # Reduce loss across ranks for accurate logging
        step_loss_t = loss.detach().clone()
        if _is_dist_active():
            dist.all_reduce(step_loss_t, op=dist.ReduceOp.SUM)
            step_loss_t /= _world_size()
        step_loss = step_loss_t.item()

        total_loss += step_loss * image.size(0)
        n += image.size(0)
        global_step += 1
        if _is_main() and train_writer is not None:
            train_writer.writerow([global_step, epoch, f"{step_loss:.6f}"])
        pbar.set_postfix(loss=f"{step_loss:.4f}")
    return (total_loss / n if n else 0.0), global_step


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[float, float, dict, list]:
    raw_model = _unwrap(model)
    model.eval()
    all_dice = []
    all_iou = []
    per_case: list[dict] = []

    is_zero_shot = getattr(raw_model, "is_zero_shot", False)
    oracle_mode = getattr(raw_model, "mode", "") == "oracle_point"

    for batch in tqdm(loader, desc="Eval", leave=False, disable=not _is_main()):
        image = batch["image"].to(device)
        target = batch["target"].to(device)  # [N, C, H, W] 0/1
        num_classes = batch["num_classes"][0].item()
        sample_idxs = batch["idx"].tolist()

        if is_zero_shot and oracle_mode:
            pred_raw = raw_model.forward_oracle(image, target)
            pred = (pred_raw > 0.5).long()
        else:
            logits = model(image)
            if logits.shape[1] != num_classes:
                logits = logits[:, :num_classes]
            pred = (torch.sigmoid(logits) > 0.5).long()

        dice, iou, _ = compute_metrics(pred, target, num_classes)
        all_dice.append(dice)
        all_iou.append(iou)

        # Per-case: compute dice/iou for each individual sample
        pred_np = pred.cpu().numpy()
        target_np = target.cpu().numpy()
        for i in range(pred_np.shape[0]):
            d = dice_per_class(pred_np[i : i + 1], target_np[i : i + 1], num_classes)
            u = iou_per_class(pred_np[i : i + 1], target_np[i : i + 1], num_classes)
            per_case.append(
                {
                    "sample_idx": sample_idxs[i],
                    "dice_macro": float(np.nanmean(d)) if np.any(~np.isnan(d)) else None,
                    "iou_macro": float(np.nanmean(u)) if np.any(~np.isnan(u)) else None,
                    "dice_per_class": [None if np.isnan(v) else float(v) for v in d],
                    "iou_per_class": [None if np.isnan(v) else float(v) for v in u],
                }
            )

    dice_stack = np.nanmean(np.stack(all_dice, axis=0), axis=0)
    iou_stack = np.nanmean(np.stack(all_iou, axis=0), axis=0)
    agg = {
        "dice_macro": float(np.nanmean(dice_stack)),
        "iou_macro": float(np.nanmean(iou_stack)),
    }

    # Aggregate metrics and per_case across all DDP ranks
    if _is_dist_active():
        t = torch.tensor([agg["dice_macro"], agg["iou_macro"]], device=device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        t /= _world_size()
        agg["dice_macro"] = t[0].item()
        agg["iou_macro"] = t[1].item()

        # Gather per_case from all ranks; deduplicate by sample_idx (sampler may pad)
        gathered: list = [None] * _world_size()
        dist.all_gather_object(gathered, per_case)
        seen: set[int] = set()
        merged: list[dict] = []
        for rank_cases in gathered:
            for case in rank_cases:
                if case["sample_idx"] not in seen:
                    seen.add(case["sample_idx"])
                    merged.append(case)
        per_case = sorted(merged, key=lambda x: x["sample_idx"])

    return agg["dice_macro"], agg["iou_macro"], agg, per_case


def run(
    dataset_dir: str | Path,
    output_dir: str | Path,
    config: dict,
) -> dict:
    """
    Train and evaluate one model; save checkpoint and metrics to output_dir.
    Supports single-GPU and multi-GPU (DDP via torchrun).
    config: dict with model (name, encoder), train (batch_size, epochs, lr, image_size, ...), seed.
    """
    # ── DDP init (no-op when LOCAL_RANK is not set) ───────────────────────────
    distributed = "LOCAL_RANK" in os.environ
    if distributed:
        device = _setup_ddp()
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_main = _is_main()

    set_seed(config.get("seed", 42) + _rank())  # different seed per rank for data augmentation
    output_dir = Path(output_dir)

    if is_main:
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "config.yaml", "w", encoding="utf-8") as f:
            yaml.dump(config, f, default_flow_style=False)
    _barrier()  # all ranks wait until output_dir is created

    train_cfg = config.get("train", {})
    image_size = tuple(train_cfg.get("image_size", [256, 256]))

    # Build datasets first so we can create DistributedSamplers
    train_loader, val_loader, num_classes, train_ds, val_ds = get_dataloaders(
        dataset_dir,
        batch_size=train_cfg.get("batch_size", 8),
        image_size=image_size,
        view_type=train_cfg.get("view_type"),
        max_train=train_cfg.get("max_train"),
        max_val=train_cfg.get("max_val"),
        num_workers=train_cfg.get("num_workers", 0),
    )

    if distributed:
        from torch.utils.data.distributed import DistributedSampler
        train_sampler = DistributedSampler(train_ds, shuffle=True)
        val_sampler = DistributedSampler(val_ds, shuffle=False)
        # Rebuild loaders with samplers (shuffle must be False when sampler is given)
        train_loader, val_loader, num_classes, _, _ = get_dataloaders(
            dataset_dir,
            batch_size=train_cfg.get("batch_size", 8),
            image_size=image_size,
            view_type=train_cfg.get("view_type"),
            max_train=train_cfg.get("max_train"),
            max_val=train_cfg.get("max_val"),
            num_workers=train_cfg.get("num_workers", 0),
            train_sampler=train_sampler,
            val_sampler=val_sampler,
        )
    else:
        train_sampler = None

    model_cfg = config.get("model", {})
    img_size = image_size[0] if isinstance(image_size, (list, tuple)) else image_size
    known_keys = {"name", "encoder"}
    extra_model_kwargs = {k: v for k, v in model_cfg.items() if k not in known_keys}
    model = get_model(
        model_cfg.get("name", "unet"),
        encoder=model_cfg.get("encoder", "resnet34"),
        num_classes=num_classes,
        in_channels=3,
        img_size=img_size,
        **extra_model_kwargs,
    )
    model = model.to(device)

    is_zero_shot = getattr(model, "is_zero_shot", False)

    # Wrap with DDP (skip for zero-shot models — they don't do backward)
    if distributed and not is_zero_shot:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[int(os.environ["LOCAL_RANK"])]
        )

    if is_zero_shot:
        if is_main:
            print("  [zero-shot] Skipping training loop — running evaluation only.")
        dice, iou, agg, per_case = evaluate(model, val_loader, device)
        metrics = {
            "best_val_dice": dice,
            "best_val_iou": iou,
            "train_loss": [],
            "val_dice": [dice],
            "val_iou": [iou],
            "per_case": per_case,
            "config": config,
        }
        if is_main:
            with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)
            tqdm.write(f"Zero-shot eval  val_dice={dice:.4f} val_iou={iou:.4f}")
        if distributed:
            _cleanup_ddp()
        return metrics

    optimizer = AdamW(model.parameters(), lr=train_cfg.get("lr", 1e-3))
    epochs = train_cfg.get("epochs", 5)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    best_dice = 0.0
    history: dict = {"train_steps": [], "train_loss": [], "val_steps": [], "val_dice": [], "val_iou": []}
    global_step = 0

    # Open log files on rank 0 only
    train_log_f = open(output_dir / "train_log.csv", "w", newline="", encoding="utf-8") if is_main else None
    val_log_f   = open(output_dir / "val_log.csv",   "w", newline="", encoding="utf-8") if is_main else None
    train_writer = csv.writer(train_log_f) if is_main else None
    val_writer   = csv.writer(val_log_f)   if is_main else None
    if is_main:
        train_writer.writerow(["step", "epoch", "train_loss"])
        val_writer.writerow(["step", "epoch", "val_dice", "val_iou"])

    last_per_case: list[dict] = []
    try:
        for epoch in range(epochs):
            avg_loss, global_step = train_one_epoch(
                model, train_loader, optimizer, scheduler, device,
                global_step, train_writer, epoch + 1,
                sampler=train_sampler,
            )
            if is_main and train_log_f:
                train_log_f.flush()
            history["train_steps"].append(global_step)
            history["train_loss"].append(avg_loss)

            dice, iou, agg, per_case = evaluate(model, val_loader, device)
            history["val_steps"].append(global_step)
            history["val_dice"].append(dice)
            history["val_iou"].append(iou)

            if is_main:
                val_writer.writerow([global_step, epoch + 1, f"{dice:.6f}", f"{iou:.6f}"])
                if val_log_f:
                    val_log_f.flush()

                # Save last checkpoint every epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "global_step": global_step,
                        "model_state_dict": _unwrap(model).state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "config": config,
                    },
                    output_dir / "checkpoint_last.pt",
                )

                if dice > best_dice:
                    best_dice = dice
                    last_per_case = per_case
                    torch.save(
                        {
                            "epoch": epoch,
                            "global_step": global_step,
                            "model_state_dict": _unwrap(model).state_dict(),
                            "config": config,
                        },
                        output_dir / "checkpoint_best.pt",
                    )

                tqdm.write(
                    f"Epoch {epoch+1}/{epochs}  step={global_step}"
                    f"  loss={avg_loss:.4f}  val_dice={dice:.4f}  val_iou={iou:.4f}"
                    + (f"  [world_size={_world_size()}]" if distributed else "")
                )
            # Keep best_dice in sync on all ranks for correct checkpoint gating
            if distributed:
                t = torch.tensor([best_dice if is_main else dice], device=device)
                dist.broadcast(t, src=0)
                best_dice = t.item()
    finally:
        if is_main:
            if train_log_f:
                train_log_f.close()
            if val_log_f:
                val_log_f.close()

    if is_main:
        save_training_curve(history, output_dir)
        metrics = {
            "best_val_dice": best_dice,
            "best_val_iou": history["val_iou"][np.argmax(history["val_dice"])],
            "total_steps": global_step,
            "world_size": _world_size(),
            "train_loss": history["train_loss"],
            "val_dice": history["val_dice"],
            "val_iou": history["val_iou"],
            "val_steps": history["val_steps"],
            "per_case": last_per_case,
            "config": config,
        }
        with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
    else:
        metrics = {}

    if distributed:
        _cleanup_ddp()
    return metrics
