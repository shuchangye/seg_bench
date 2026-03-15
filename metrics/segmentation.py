"""
metrics/segmentation.py

Comprehensive segmentation metrics for multi-label binary masks.

All functions operate on numpy arrays or torch tensors of shape
  [N, C, H, W]  (batch × classes × height × width)
or
  [C, H, W]     (single sample)

Values are expected to be binary (0/1) after thresholding.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Optional

import numpy as np
import pandas as pd
import torch


# ── Low-level scalar metrics ──────────────────────────────────────────────────

def _to_bool(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return x.astype(bool)


def compute_dice(
    pred: np.ndarray | torch.Tensor,
    gt:   np.ndarray | torch.Tensor,
    smooth: float = 1e-6,
) -> float:
    """Dice coefficient for two binary masks of any shape."""
    p, g = _to_bool(pred).ravel(), _to_bool(gt).ravel()
    inter = (p & g).sum()
    return float(2 * inter + smooth) / float(p.sum() + g.sum() + smooth)


def compute_iou(
    pred: np.ndarray | torch.Tensor,
    gt:   np.ndarray | torch.Tensor,
    smooth: float = 1e-6,
) -> float:
    """Intersection-over-Union (Jaccard) for two binary masks."""
    p, g = _to_bool(pred).ravel(), _to_bool(gt).ravel()
    inter = (p & g).sum()
    union = (p | g).sum()
    return float(inter + smooth) / float(union + smooth)


def compute_precision_recall_f1(
    pred: np.ndarray | torch.Tensor,
    gt:   np.ndarray | torch.Tensor,
    smooth: float = 1e-6,
) -> tuple[float, float, float]:
    """Returns (precision, recall, f1)."""
    p, g = _to_bool(pred).ravel(), _to_bool(gt).ravel()
    tp = (p & g).sum()
    fp = (p & ~g).sum()
    fn = (~p & g).sum()
    precision = float(tp + smooth) / float(tp + fp + smooth)
    recall    = float(tp + smooth) / float(tp + fn + smooth)
    f1        = 2 * precision * recall / (precision + recall + smooth)
    return precision, recall, f1


def compute_hausdorff(
    pred: np.ndarray | torch.Tensor,
    gt:   np.ndarray | torch.Tensor,
    percentile: float = 95.0,
) -> float:
    """
    Hausdorff Distance at given percentile.
    Uses MONAI's implementation if available, else falls back to scipy.
    Returns np.nan if either mask is empty.
    """
    p = _to_bool(pred)
    g = _to_bool(gt)

    if not p.any() or not g.any():
        return float("nan")

    try:
        from monai.metrics import compute_hausdorff_distance
        p_t = torch.from_numpy(p).unsqueeze(0).unsqueeze(0).float()
        g_t = torch.from_numpy(g).unsqueeze(0).unsqueeze(0).float()
        hd = compute_hausdorff_distance(p_t, g_t, percentile=percentile)
        return float(hd.item())
    except Exception:
        pass

    try:
        from scipy.ndimage import distance_transform_edt
        dt_gt   = distance_transform_edt(~g)
        dt_pred = distance_transform_edt(~p)
        fwd  = dt_gt[p].max() if p.any() else 0.0
        bwd  = dt_pred[g].max() if g.any() else 0.0
        return float(max(fwd, bwd))
    except Exception:
        return float("nan")


def compute_nsd(
    pred: np.ndarray | torch.Tensor,
    gt:   np.ndarray | torch.Tensor,
    tolerance: float = 1.0,
) -> float:
    """
    Normalized Surface Distance (NSD).
    Fraction of surface points within `tolerance` pixels of the other surface.
    Returns np.nan if either mask is empty.
    """
    p = _to_bool(pred)
    g = _to_bool(gt)
    if not p.any() or not g.any():
        return float("nan")
    try:
        from monai.metrics import compute_surface_dice
        p_t = torch.from_numpy(p).unsqueeze(0).unsqueeze(0).float()
        g_t = torch.from_numpy(g).unsqueeze(0).unsqueeze(0).float()
        nsd = compute_surface_dice(p_t, g_t, class_thresholds=[tolerance])
        return float(nsd.item())
    except Exception:
        return float("nan")


# ── Per-class accumulator ─────────────────────────────────────────────────────

class SegmentationMetrics:
    """
    Accumulates per-class segmentation metrics over a dataset.

    Usage::

        metrics = SegmentationMetrics(label_names)
        for batch in dataloader:
            pred = model(batch["image"])          # [B, C, H, W] float, already thresholded
            metrics.update(pred, batch["masks"])  # [B, C, H, W] binary GT
        df = metrics.per_class_dataframe()
        summary = metrics.summary()
        metrics.print_summary()
    """

    def __init__(
        self,
        label_names: list[str],
        threshold:   float = 0.5,
        compute_hd:  bool  = False,   # slow; disable for quick benchmarks
        compute_nsd: bool  = False,
    ) -> None:
        self.label_names = label_names
        self.threshold   = threshold
        self._do_hd      = compute_hd
        self._do_nsd     = compute_nsd
        self.reset()

    def reset(self) -> None:
        self._tp = np.zeros(len(self.label_names))
        self._fp = np.zeros(len(self.label_names))
        self._fn = np.zeros(len(self.label_names))
        self._tn = np.zeros(len(self.label_names))
        self._hd_sum    = np.zeros(len(self.label_names))
        self._hd_count  = np.zeros(len(self.label_names))
        self._nsd_sum   = np.zeros(len(self.label_names))
        self._nsd_count = np.zeros(len(self.label_names))
        self._n_samples = 0

    def update(
        self,
        pred: torch.Tensor | np.ndarray,  # [B, C, H, W] or [C, H, W]
        gt:   torch.Tensor | np.ndarray,  # same shape
    ) -> None:
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()
        if isinstance(gt, torch.Tensor):
            gt = gt.detach().cpu().numpy()

        # Add batch dimension if missing
        if pred.ndim == 3:
            pred = pred[None]
            gt   = gt[None]

        pred_bin = (pred >= self.threshold).astype(bool)
        gt_bin   = gt.astype(bool)

        B, C, H, W = pred_bin.shape
        self._n_samples += B

        for c in range(min(C, len(self.label_names))):
            p = pred_bin[:, c].ravel()
            g = gt_bin[:,   c].ravel()
            self._tp[c] += (p & g).sum()
            self._fp[c] += (p & ~g).sum()
            self._fn[c] += (~p & g).sum()
            self._tn[c] += (~p & ~g).sum()

            if self._do_hd or self._do_nsd:
                for b in range(B):
                    pb, gb = pred_bin[b, c], gt_bin[b, c]
                    if self._do_hd:
                        hd = compute_hausdorff(pb, gb)
                        if not np.isnan(hd):
                            self._hd_sum[c]   += hd
                            self._hd_count[c] += 1
                    if self._do_nsd:
                        nsd = compute_nsd(pb, gb)
                        if not np.isnan(nsd):
                            self._nsd_sum[c]   += nsd
                            self._nsd_count[c] += 1

    # ── Aggregated per-class metrics ──────────────────────────────────────────

    def per_class_dataframe(self) -> pd.DataFrame:
        eps = 1e-6
        tp, fp, fn, tn = self._tp, self._fp, self._fn, self._tn

        dice      = (2 * tp + eps) / (2 * tp + fp + fn + eps)
        iou       = (tp + eps) / (tp + fp + fn + eps)
        precision = (tp + eps) / (tp + fp + eps)
        recall    = (tp + eps) / (tp + fn + eps)
        f1        = 2 * precision * recall / (precision + recall + eps)
        specificity = (tn + eps) / (tn + fp + eps)

        records = []
        for i, name in enumerate(self.label_names):
            row: dict = {
                "label":       name,
                "dice":        round(float(dice[i]),        4),
                "iou":         round(float(iou[i]),         4),
                "precision":   round(float(precision[i]),   4),
                "recall":      round(float(recall[i]),      4),
                "f1":          round(float(f1[i]),          4),
                "specificity": round(float(specificity[i]), 4),
                "tp": int(tp[i]), "fp": int(fp[i]),
                "fn": int(fn[i]), "tn": int(tn[i]),
            }
            if self._do_hd:
                cnt = self._hd_count[i]
                row["hausdorff_95"] = round(
                    float(self._hd_sum[i] / cnt) if cnt > 0 else float("nan"), 4
                )
            if self._do_nsd:
                cnt = self._nsd_count[i]
                row["nsd"] = round(
                    float(self._nsd_sum[i] / cnt) if cnt > 0 else float("nan"), 4
                )
            records.append(row)

        return pd.DataFrame(records).set_index("label")

    def summary(self) -> dict:
        """Macro and micro averages across all classes."""
        df = self.per_class_dataframe()
        eps = 1e-6
        tp  = self._tp.sum()
        fp  = self._fp.sum()
        fn  = self._fn.sum()

        micro_dice = float(2 * tp + eps) / float(2 * tp + fp + fn + eps)
        micro_iou  = float(tp + eps)     / float(tp + fp + fn + eps)

        result = {
            "n_samples":       self._n_samples,
            "n_classes":       len(self.label_names),
            "macro_dice":      round(float(df["dice"].mean()),      4),
            "macro_iou":       round(float(df["iou"].mean()),       4),
            "macro_precision": round(float(df["precision"].mean()), 4),
            "macro_recall":    round(float(df["recall"].mean()),    4),
            "macro_f1":        round(float(df["f1"].mean()),        4),
            "micro_dice":      round(micro_dice, 4),
            "micro_iou":       round(micro_iou,  4),
        }
        if self._do_hd:
            result["macro_hd95"] = round(
                float(df["hausdorff_95"].dropna().mean()), 4
            )
        if self._do_nsd:
            result["macro_nsd"] = round(
                float(df["nsd"].dropna().mean()), 4
            )
        return result

    def print_summary(self) -> None:
        from tabulate import tabulate
        s = self.summary()
        print("\n── Segmentation Benchmark Summary ────────────────────────────")
        rows = [[k, v] for k, v in s.items()]
        print(tabulate(rows, headers=["Metric", "Value"], tablefmt="rounded_outline"))

        df = self.per_class_dataframe()
        top5  = df["dice"].nlargest(5)
        bot5  = df["dice"].nsmallest(5)
        print("\nTop-5 classes by Dice:")
        print(tabulate(top5.reset_index().values, headers=["label", "dice"],
                       tablefmt="simple", floatfmt=".4f"))
        print("\nBottom-5 classes by Dice:")
        print(tabulate(bot5.reset_index().values, headers=["label", "dice"],
                       tablefmt="simple", floatfmt=".4f"))
