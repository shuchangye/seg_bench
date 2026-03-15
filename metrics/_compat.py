"""
metrics/_compat.py

Compatibility shim: exposes dice_per_class, iou_per_class, aggregate_metrics,
and compute_metrics so that train_eval.py / evaluate.py can do:
    from metrics import compute_metrics
even though 'metrics' is now a package (metrics/) rather than metrics.py.
"""

from __future__ import annotations

import numpy as np
import torch


def _to_numpy(t):
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy()
    return t


def dice_per_class(
    pred,
    target,
    num_classes: int,
) -> np.ndarray:
    """[N,C,H,W] or [N,H,W] → Dice per class [C]. NaN for absent classes."""
    pred   = _to_numpy(pred)
    target = _to_numpy(target)
    dice = np.full(num_classes, np.nan, dtype=np.float64)
    if pred.ndim == 3:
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
    pred,
    target,
    num_classes: int,
) -> np.ndarray:
    """[N,C,H,W] or [N,H,W] → IoU per class [C]. NaN for absent classes."""
    pred   = _to_numpy(pred)
    target = _to_numpy(target)
    iou = np.full(num_classes, np.nan, dtype=np.float64)
    if pred.ndim == 3:
        for c in range(num_classes):
            inter = ((pred == c) & (target == c)).sum()
            union = ((pred == c) | (target == c)).sum()
            if union > 0:
                iou[c] = inter / union
            elif (target == c).sum() > 0:
                iou[c] = 0.0
        return iou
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
    dice_arr: np.ndarray,
    iou_arr: np.ndarray,
) -> dict:
    d = dice_arr
    i = iou_arr
    return {
        "dice_macro": float(np.nanmean(d)) if np.any(~np.isnan(d)) else float("nan"),
        "iou_macro":  float(np.nanmean(i)) if np.any(~np.isnan(i)) else float("nan"),
    }


def compute_metrics(pred, target, num_classes: int):
    """Returns (dice_per_class, iou_per_class, agg_dict)."""
    dice = dice_per_class(pred, target, num_classes)
    iou  = iou_per_class(pred, target, num_classes)
    agg  = aggregate_metrics(dice, iou)
    return dice, iou, agg
