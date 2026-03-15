"""
evaluate.py

Zero-shot (and fine-tuned) evaluation script for segmentation models.

Supports:
  - Standard trainable models (DeepLabV3+, SegFormer, etc.) — load checkpoint, eval.
  - SAM zero-shot (oracle-point or AMG) — no checkpoint required for inference mode.
  - Mask2Former and any BaseSegmentor.

Usage
-----
# Evaluate a trained checkpoint
python evaluate.py \\
    --config configs/segformer_b0.yaml \\
    --checkpoint runs/segformer_b0/checkpoint_best.pt \\
    --dataset-dir ../radgenome_views_hf \\
    --output-dir runs/segformer_b0

# SAM zero-shot (oracle-point)
python evaluate.py \\
    --config configs/sam.yaml \\
    --sam-checkpoint /path/to/sam_vit_h_4b8939.pth \\
    --dataset-dir ../radgenome_views_hf \\
    --output-dir runs/sam_oracle

# SAM AMG mode
python evaluate.py \\
    --config configs/sam.yaml \\
    --sam-checkpoint /path/to/sam_vit_h_4b8939.pth \\
    --sam-mode amg \\
    --dataset-dir ../radgenome_views_hf \\
    --output-dir runs/sam_amg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm

from dataset import get_dataloaders
from metrics import compute_metrics
from models import get_model


# ── helpers ───────────────────────────────────────────────────────────────────

def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def build_model(config: dict, num_classes: int, args: argparse.Namespace) -> torch.nn.Module:
    """Instantiate model from config + CLI args."""
    model_cfg = config.get("model", {})
    name = model_cfg.get("name", "unet")
    encoder = model_cfg.get("encoder", "resnet34")
    train_cfg = config.get("train", {})
    image_size = train_cfg.get("image_size", [256, 256])
    img_size = image_size[0] if isinstance(image_size, (list, tuple)) else image_size

    kwargs: dict = {}
    if name.lower() == "sam":
        kwargs["checkpoint"] = args.sam_checkpoint
        kwargs["mode"] = args.sam_mode
    elif name.lower() == "mask2former":
        kwargs["variant"] = encoder  # encoder doubles as variant key

    return get_model(
        name=name,
        encoder=encoder,
        num_classes=num_classes,
        in_channels=3,
        img_size=img_size,
        **kwargs,
    )


# ── per-batch inference ───────────────────────────────────────────────────────

@torch.no_grad()
def run_batch(
    model: torch.nn.Module,
    batch: dict,
    device: torch.device,
    sam_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run inference for one batch.
    Returns (pred_binary [N,C,H,W], target [N,C,H,W]).
    """
    image  = batch["image"].to(device)
    target = batch["target"].to(device)          # [N, C, H, W] binary long
    num_classes = batch["num_classes"][0].item()

    # SAM zero-shot path
    from models.sam import SAMWrapper
    if isinstance(model, SAMWrapper):
        gt_float = target.float()
        if sam_mode == "amg":
            pred = model.forward_amg(image, gt_masks=gt_float)
        else:
            pred = model.forward_oracle(image, gt_masks=gt_float)
        # pred is already binary float
        return pred[:, :num_classes], target[:, :num_classes].float()

    # Standard trainable models
    logits = model(image)
    if logits.shape[1] != num_classes:
        logits = logits[:, :num_classes]
    pred = (torch.sigmoid(logits) > 0.5).float()
    return pred, target[:, :num_classes].float()


# ── main eval loop ────────────────────────────────────────────────────────────

def evaluate(
    model: torch.nn.Module,
    val_loader,
    device: torch.device,
    num_classes: int,
    sam_mode: str = "oracle_point",
    label_universe: list[str] | None = None,
) -> dict:
    """Run full evaluation, return metrics dict."""
    model.eval()

    # Use SegmentationMetrics for proper accumulation
    try:
        from metrics.segmentation import SegmentationMetrics
        names = label_universe or [str(i) for i in range(num_classes)]
        seg_metrics = SegmentationMetrics(names[:num_classes])
        use_seg_metrics = True
    except ImportError:
        use_seg_metrics = False

    all_dice, all_iou = [], []

    for batch in tqdm(val_loader, desc="Eval"):
        pred, target = run_batch(model, batch, device, sam_mode)
        pred_cpu    = pred.cpu()
        target_cpu  = target.cpu()

        if use_seg_metrics:
            seg_metrics.update(pred_cpu.numpy(), target_cpu.numpy())

        dice, iou, _ = compute_metrics(pred_cpu.long(), target_cpu.long(), num_classes)
        all_dice.append(dice)
        all_iou.append(iou)

    dice_mean = float(np.nanmean(np.stack(all_dice, axis=0)))
    iou_mean  = float(np.nanmean(np.stack(all_iou,  axis=0)))

    result: dict = {
        "val_dice_macro": round(dice_mean, 4),
        "val_iou_macro":  round(iou_mean,  4),
    }

    if use_seg_metrics:
        summary = seg_metrics.summary()
        result["seg_metrics_summary"] = summary
        per_class_df = seg_metrics.per_class_dataframe()
        result["per_class"] = per_class_df.reset_index().to_dict(orient="records")

    return result


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a segmentation model on RadGenome.")
    parser.add_argument("--config",      required=True,  help="Path to YAML config.")
    parser.add_argument("--dataset-dir", required=True,  help="HF dataset dir (train/, validation/, label_universe.json).")
    parser.add_argument("--output-dir",  default="runs/eval", help="Where to write eval_metrics.json.")
    parser.add_argument("--checkpoint",  default="",     help="Model checkpoint (.pt) to load.")
    parser.add_argument("--split",       default="validation", choices=["train", "validation"])
    parser.add_argument("--batch-size",  type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None, help="Cap validation samples.")
    parser.add_argument("--num-workers", type=int, default=0)
    # SAM-specific
    parser.add_argument("--sam-checkpoint", default="", help="Path to SAM .pth checkpoint.")
    parser.add_argument("--sam-mode",       default="oracle_point",
                        choices=["oracle_point", "amg"], help="SAM inference mode.")
    args = parser.parse_args()

    config = load_config(args.config)
    train_cfg = config.get("train", {})
    image_size = tuple(train_cfg.get("image_size", [256, 256]))

    dataset_dir = Path(args.dataset_dir)
    if not dataset_dir.is_dir():
        raise SystemExit(f"Dataset dir not found: {dataset_dir}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _, val_loader, num_classes = get_dataloaders(
        dataset_dir,
        batch_size=args.batch_size,
        image_size=image_size,
        view_type=train_cfg.get("view_type"),
        max_val=args.max_samples,
        num_workers=args.num_workers,
    )

    # load label names if available
    try:
        import json as _json
        with open(dataset_dir / "label_universe.json", encoding="utf-8") as f:
            label_universe: list[str] = _json.load(f)
    except Exception:
        label_universe = None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config, num_classes, args)
    model = model.to(device)

    # Load checkpoint (skip for zero-shot SAM)
    from models.sam import SAMWrapper
    if args.checkpoint and not isinstance(model, SAMWrapper):
        ckpt = torch.load(args.checkpoint, map_location=device)
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state, strict=False)
        print(f"Loaded checkpoint: {args.checkpoint}")

    metrics = evaluate(
        model, val_loader, device,
        num_classes=num_classes,
        sam_mode=args.sam_mode,
        label_universe=label_universe,
    )
    metrics["config"] = config
    metrics["checkpoint"] = args.checkpoint

    out_path = output_dir / "eval_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n── Evaluation Results ──")
    print(f"  Dice (macro): {metrics['val_dice_macro']:.4f}")
    print(f"  IoU  (macro): {metrics['val_iou_macro']:.4f}")
    if "seg_metrics_summary" in metrics:
        s = metrics["seg_metrics_summary"]
        print(f"  macro_dice (SegMetrics): {s.get('macro_dice', 'n/a')}")
        print(f"  micro_dice (SegMetrics): {s.get('micro_dice', 'n/a')}")
    print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()
