from .segmentation import SegmentationMetrics, compute_dice, compute_iou
from ._compat import compute_metrics, dice_per_class, iou_per_class, aggregate_metrics

__all__ = [
    "SegmentationMetrics",
    "compute_dice",
    "compute_iou",
    "compute_metrics",
    "dice_per_class",
    "iou_per_class",
    "aggregate_metrics",
]
