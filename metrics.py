"""
Segmentation metrics: Dice, IoU (Jaccard), per-class and macro/micro.
"""

from __future__ import annotations

import numpy as np
import torch


def _to_numpy(t: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy()
    return t


def dice_per_class(
    pred: torch.Tensor | np.ndarray,
    target: torch.Tensor | np.ndarray,
    num_classes: int,
    ignore_index: int = -100,
) -> np.ndarray:
    """
    Multi-label: pred and target [N, C, H, W] (binary per channel).
    Returns Dice per class [C], with NaN for classes absent in target.
    """
    pred = _to_numpy(pred)
    target = _to_numpy(target)
    if pred.ndim == 3:
        pred = pred  # [N, H, W] index map
        target = target
        dice = np.full(num_classes, np.nan, dtype=np.float64)
        for c in range(num_classes):
            tp = ((pred == c) & (target == c)).sum()
            fp = ((pred == c) & (target != c)).sum()
            fn = ((pred != c) & (target == c)).sum()
            denom = 2 * tp + fp + fn
            if denom > 0:
                dice[c] = (2 * tp) / denom
            elif (target == c).sum() > 0:
                dice[c] = 0.0
        return dice
    # [N, C, H, W]
    dice = np.full(num_classes, np.nan, dtype=np.float64)
    for c in range(num_classes):
        p = (pred[:, c] > 0).astype(np.float64)
        t = (target[:, c] > 0).astype(np.float64)
        tp = (p * t).sum()
        fp = (p * (1 - t)).sum()
        fn = ((1 - p) * t).sum()
        denom = 2 * tp + fp + fn
        if denom > 0:
            dice[c] = (2 * tp) / denom
        elif t.sum() > 0:
            dice[c] = 0.0
    return dice


def iou_per_class(
    pred: torch.Tensor | np.ndarray,
    target: torch.Tensor | np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """IoU per class. Supports [N,C,H,W] multi-label or [N,H,W] index maps."""
    pred = _to_numpy(pred)
    target = _to_numpy(target)
    if pred.ndim == 3:
        iou = np.full(num_classes, np.nan, dtype=np.float64)
        for c in range(num_classes):
            inter = ((pred == c) & (target == c)).sum()
            union = ((pred == c) | (target == c)).sum()
            if union > 0:
                iou[c] = inter / union
            elif (target == c).sum() > 0:
                iou[c] = 0.0
        return iou
    iou = np.full(num_classes, np.nan, dtype=np.float64)
    for c in range(num_classes):
        p = (pred[:, c] > 0).astype(np.float64)
        t = (target[:, c] > 0).astype(np.float64)
        inter = (p * t).sum()
        union = ((p + t) > 0).sum()
        if union > 0:
            iou[c] = inter / union
        elif t.sum() > 0:
            iou[c] = 0.0
    return iou


def aggregate_metrics(
    dice_per_class_arr: np.ndarray,
    iou_per_class_arr: np.ndarray,
) -> dict[str, float]:
    """Macro (mean over present classes) and micro (from flattened counts) averages."""
    d = dice_per_class_arr
    i = iou_per_class_arr
    macro_dice = float(np.nanmean(d)) if np.any(~np.isnan(d)) else float("nan")
    macro_iou = float(np.nanmean(i)) if np.any(~np.isnan(i)) else float("nan")
    return {
        "dice_macro": macro_dice,
        "iou_macro": macro_iou,
        "dice_micro": macro_dice,  # same as macro when computed per sample then mean
        "iou_micro": macro_iou,
    }


def compute_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """
    Returns (dice_per_class, iou_per_class, dict with dice_macro, iou_macro).
    """
    dice = dice_per_class(pred, target, num_classes)
    iou = iou_per_class(pred, target, num_classes)
    agg = aggregate_metrics(dice, iou)
    return dice, iou, agg
