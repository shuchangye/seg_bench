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


def _infinite_iter(loader: torch.utils.data.DataLoader, sampler=None):
    """Yield batches forever, resetting DistributedSampler epoch each cycle."""
    ds_epoch = 0
    while True:
        if sampler is not None:
            sampler.set_epoch(ds_epoch)
        yield from loader
        ds_epoch += 1


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[float, float, dict, list]:
    """Evaluate model on loader.

    Args:
        max_batches: if set, stop after this many batches and skip per-case
                     collection (used for fast mid-training checks).
    """
    raw_model = _unwrap(model)
    model.eval()
    all_dice = []
    all_iou = []
    per_case: list[dict] = []
    quick = max_batches is not None

    is_zero_shot = getattr(raw_model, "is_zero_shot", False)
    oracle_mode = getattr(raw_model, "mode", "") == "oracle_point"

    for batch_idx, batch in enumerate(
        tqdm(loader, desc="Eval", leave=False, disable=not _is_main(),
             total=max_batches if quick else None)
    ):
        if quick and batch_idx >= max_batches:
            break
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

        # Per-case: skip in quick (subset) eval mode
        if not quick:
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
        if not quick:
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

    max_steps    = int(train_cfg.get("max_steps",    160_000))
    log_interval = int(train_cfg.get("log_interval",     100))
    val_interval = int(train_cfg.get("val_interval",   1_000))

    optimizer = AdamW(model.parameters(), lr=float(train_cfg.get("lr", 1e-3)))
    scheduler = CosineAnnealingLR(optimizer, T_max=max_steps)

    best_dice = 0.0
    history: dict = {"train_steps": [], "train_loss": [], "val_steps": [], "val_dice": [], "val_iou": []}

    # Open log files (rank 0 only)
    train_log_f = open(output_dir / "train_log.csv", "w", newline="", encoding="utf-8") if is_main else None
    val_log_f   = open(output_dir / "val_log.csv",   "w", newline="", encoding="utf-8") if is_main else None
    train_writer = csv.writer(train_log_f) if is_main else None
    val_writer   = csv.writer(val_log_f)   if is_main else None
    if is_main:
        train_writer.writerow(["step", "train_loss"])
        val_writer.writerow(["step", "val_dice", "val_iou"])

    # Number of batches for fast mid-training val (10% of val set, at least 1)
    quick_val_batches = max(1, len(val_loader) // 10)

    running_loss = 0.0
    running_n    = 0
    data_iter = _infinite_iter(train_loader, train_sampler)

    # ── Step-0 baseline (untrained model) ────────────────────────────────────
    dice0, iou0, _, _ = evaluate(model, val_loader, device, max_batches=quick_val_batches)
    history["val_steps"].append(0)
    history["val_dice"].append(dice0)
    history["val_iou"].append(iou0)
    if is_main:
        val_writer.writerow([0, f"{dice0:.6f}", f"{iou0:.6f}"])
        val_log_f.flush()
        tqdm.write(f"step 0/{max_steps}  val_dice={dice0:.4f}  val_iou={iou0:.4f}  (untrained baseline)")

    model.train()
    pbar = tqdm(range(1, max_steps + 1), desc="Train", disable=not is_main)
    try:
        for step in pbar:
            batch = next(data_iter)
            image       = batch["image"].to(device)
            target      = batch["target"].to(device).float()
            num_classes = batch["num_classes"][0].item()

            optimizer.zero_grad()
            logits = model(image)
            if logits.shape[1] != num_classes:
                logits = logits[:, :num_classes]
            loss = F.binary_cross_entropy_with_logits(logits, target)
            loss.backward()
            optimizer.step()
            scheduler.step()

            # Reduce loss across ranks
            step_loss_t = loss.detach().clone()
            if _is_dist_active():
                dist.all_reduce(step_loss_t, op=dist.ReduceOp.SUM)
                step_loss_t /= _world_size()
            step_loss = step_loss_t.item()
            running_loss += step_loss
            running_n    += 1
            pbar.set_postfix(loss=f"{step_loss:.4f}")

            # ── Log training loss every log_interval steps ─────────────────
            if step % log_interval == 0:
                avg_loss = running_loss / running_n
                history["train_steps"].append(step)
                history["train_loss"].append(avg_loss)
                if is_main and train_writer is not None:
                    train_writer.writerow([step, f"{avg_loss:.6f}"])
                    train_log_f.flush()
                running_loss = 0.0
                running_n    = 0

            # ── Validate every val_interval steps (fast: 10% of val set) ────
            if step % val_interval == 0:
                dice, iou, _, _ = evaluate(model, val_loader, device,
                                           max_batches=quick_val_batches)
                history["val_steps"].append(step)
                history["val_dice"].append(dice)
                history["val_iou"].append(iou)

                if is_main:
                    val_writer.writerow([step, f"{dice:.6f}", f"{iou:.6f}"])
                    val_log_f.flush()

                    torch.save(
                        {
                            "step": step,
                            "model_state_dict": _unwrap(model).state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "config": config,
                        },
                        output_dir / "checkpoint_last.pt",
                    )

                    if dice > best_dice:
                        best_dice = dice
                        torch.save(
                            {
                                "step": step,
                                "model_state_dict": _unwrap(model).state_dict(),
                                "config": config,
                            },
                            output_dir / "checkpoint_best.pt",
                        )

                    tqdm.write(
                        f"step {step}/{max_steps}  val_dice={dice:.4f}  val_iou={iou:.4f}"
                        + f"  (subset {quick_val_batches}/{len(val_loader)} batches)"
                        + (f"  [world_size={_world_size()}]" if distributed else "")
                    )

                # Sync best_dice across ranks
                if distributed:
                    t = torch.tensor([best_dice], device=device)
                    dist.broadcast(t, src=0)
                    best_dice = t.item()

                model.train()  # restore train mode after eval

    finally:
        if is_main:
            if train_log_f:
                train_log_f.close()
            if val_log_f:
                val_log_f.close()

    # ── Full evaluation on last and best checkpoints ──────────────────────────
    if is_main:
        save_training_curve(history, output_dir)

    if _is_main():
        tqdm.write("Running full eval on last checkpoint …")
    last_dice, last_iou, last_agg, last_per_case = evaluate(model, val_loader, device)

    # Load best checkpoint weights and run full eval
    best_ckpt_path = output_dir / "checkpoint_best.pt"
    if best_ckpt_path.exists():
        if _is_main():
            tqdm.write("Running full eval on best checkpoint …")
        ckpt = torch.load(best_ckpt_path, map_location=device)
        _unwrap(model).load_state_dict(ckpt["model_state_dict"])
        best_dice_full, best_iou_full, best_agg_full, best_per_case = evaluate(
            model, val_loader, device
        )
    else:
        # Fallback: no best checkpoint saved (e.g. training never reached val_interval)
        best_dice_full, best_iou_full, best_agg_full, best_per_case = (
            last_dice, last_iou, last_agg, last_per_case
        )

    if is_main:
        metrics = {
            "best_val_dice": best_dice_full,
            "best_val_iou": best_iou_full,
            "last_val_dice": last_dice,
            "last_val_iou": last_iou,
            "total_steps": max_steps,
            "world_size": _world_size(),
            "train_loss": history["train_loss"],
            "train_steps": history["train_steps"],
            "val_dice": history["val_dice"],
            "val_iou": history["val_iou"],
            "val_steps": history["val_steps"],
            "per_case": best_per_case,
            "config": config,
        }
        with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        tqdm.write(
            f"Final eval — best: dice={best_dice_full:.4f} iou={best_iou_full:.4f} | "
            f"last: dice={last_dice:.4f} iou={last_iou:.4f}"
        )
    else:
        metrics = {}

    if distributed:
        _cleanup_ddp()
    return metrics
