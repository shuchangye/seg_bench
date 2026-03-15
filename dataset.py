"""
Load RadGenome Hugging Face dataset and build multi-label segmentation targets.

Expects dataset_dir with:
  - train/, validation/ (HF DatasetDict saved via save_to_disk)
  - label_universe.json

Each example has: image, masks (Sequence(Image)), mask_labels, mask_indices.
We build target [num_classes, H, W] using label_universe and optional resize.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from datasets import load_from_disk
except ImportError:
    load_from_disk = None


def load_label_universe(dataset_dir: str | Path) -> list[str]:
    """Load label_universe.json; return ordered list of class names."""
    path = Path(dataset_dir) / "label_universe.json"
    if not path.is_file():
        raise FileNotFoundError(f"label_universe.json not found: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def masks_to_target(
    masks: list[Any],
    mask_labels: list[str],
    label_to_idx: dict[str, int],
    num_classes: int,
) -> np.ndarray:
    """
    Build [num_classes, H, W] uint8 target from list of PIL/Image masks and labels.
    Missing labels -> zeros. Overlapping pixels across masks are merged (max).
    """
    if not masks:
        return np.zeros((num_classes, 1, 1), dtype=np.uint8)

    # Get H, W from first mask (decode if HF Image)
    first = masks[0]
    if hasattr(first, "size"):
        w, h = first.size
    elif hasattr(first, "width"):
        h, w = first.height, first.width
    else:
        arr = np.array(first)
        if arr.ndim == 2:
            h, w = arr.shape
        else:
            h, w = arr.shape[:2]

    target = np.zeros((num_classes, h, w), dtype=np.uint8)
    for m, lbl in zip(masks, mask_labels):
        if lbl not in label_to_idx:
            continue
        idx = label_to_idx[lbl]
        arr = np.array(m)
        if arr.ndim == 3:
            arr = arr.max(axis=2)
        binary = (arr > 0).astype(np.uint8)
        target[idx] = np.maximum(target[idx], binary)
    return target


class RadGenomeSegmentationDataset(Dataset):
    """
    PyTorch Dataset over HF RadGenome data with [C, H, W] targets.

    Each HF row has both PA and LL views:
      image_pa, masks_pa, mask_labels_pa
      image_ll, masks_ll, mask_labels_ll

    view_type="PA"  → one sample per row (PA only)
    view_type="LL"  → one sample per row (LL only)
    view_type=None  → two samples per row (PA then LL)
    """

    def __init__(
        self,
        hf_split: Any,
        label_universe: list[str],
        *,
        image_size: tuple[int, int] | None = None,
        view_type: str | None = None,
        max_samples: int | None = None,
    ):
        if load_from_disk is None:
            raise ImportError("pip install datasets")
        self.hf_split = hf_split
        self.label_to_idx = {l: i for i, l in enumerate(label_universe)}
        self.num_classes = len(label_universe)
        self.image_size = image_size

        # which views to expose
        if view_type is not None:
            self._views = [view_type.upper()]
        else:
            self._views = ["PA", "LL"]

        n_rows = len(hf_split)
        # each row expands into len(_views) samples
        total = n_rows * len(self._views)
        if max_samples is not None:
            total = min(total, max_samples)
        self._total = total

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | int]:
        v_count = len(self._views)
        row_idx = idx // v_count
        view    = self._views[idx % v_count]
        row     = self.hf_split[row_idx]

        v = view.lower()
        image = row[f"image_{v}"]
        if image is None:
            raise ValueError(f"Missing image_{v} at row {row_idx}")
        if hasattr(image, "convert"):
            image = image.convert("RGB")
        img_np = np.array(image)

        masks  = row.get(f"masks_{v}",       []) or []
        labels = row.get(f"mask_labels_{v}", []) or []
        target = masks_to_target(
            masks,
            labels,
            self.label_to_idx,
            self.num_classes,
        )

        image_tensor  = torch.from_numpy(img_np).permute(2, 0, 1).float() / 255.0
        target_tensor = torch.from_numpy(target).long()

        if self.image_size is not None:
            from torchvision.transforms.functional import resize
            h, w = self.image_size
            image_tensor  = resize(image_tensor, [h, w], antialias=True)
            target_tensor = resize(
                target_tensor.float().unsqueeze(0), [h, w], antialias=False
            ).squeeze(0)
            target_tensor = (target_tensor > 0.5).long()

        return {
            "image":       image_tensor,
            "target":      target_tensor,
            "num_classes": self.num_classes,
            "idx":         idx,
        }


def get_dataloaders(
    dataset_dir: str | Path,
    *,
    batch_size: int = 8,
    image_size: tuple[int, int] | None = (256, 256),
    view_type: str | None = None,
    max_train: int | None = None,
    max_val: int | None = None,
    num_workers: int = 0,
    train_sampler=None,
    val_sampler=None,
):
    """Load HF dataset from disk and return (train_loader, val_loader, num_classes, train_ds, val_ds)."""
    dataset_dir = Path(dataset_dir)
    ds = load_from_disk(str(dataset_dir))
    label_universe = load_label_universe(dataset_dir)

    train_ds = RadGenomeSegmentationDataset(
        ds["train"],
        label_universe,
        image_size=image_size,
        view_type=view_type,
        max_samples=max_train,
    )
    val_ds = RadGenomeSegmentationDataset(
        ds["validation"],
        label_universe,
        image_size=image_size,
        view_type=view_type,
        max_samples=max_val,
    )

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
    )
    return train_loader, val_loader, len(label_universe), train_ds, val_ds
