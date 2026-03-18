"""
data/loader.py

PyTorch Dataset + DataLoader for EvidenceAIResearch/radgenome-anatomy.

Each sample returns:
  image    : FloatTensor [3, H, W]  — ImageNet-normalised
  masks    : FloatTensor [210, H, W] — binary, aligned to label_universe order
  labels   : list[str]              — all 210 label names (canonical order)
  volume_id: str
  view     : str  ("PA" or "LL")
"""

from __future__ import annotations

import io
import json
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

REPO_ID = "EvidenceAIResearch/radgenome-anatomy"
IMAGE_SIZE = (512, 512)

# ImageNet stats (used by most pre-trained backbones)
_MEAN = (0.485, 0.456, 0.406)
_STD  = (0.229, 0.224, 0.225)


# ── Label universe ─────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def load_label_universe(repo_id: str = REPO_ID) -> list[str]:
    """Download label_universe.json from HF Hub and return ordered label list."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(
        repo_id=repo_id,
        filename="label_universe.json",
        repo_type="dataset",
    )
    with open(path, encoding="utf-8") as f:
        universe = json.load(f)
    assert isinstance(universe, list), "label_universe.json must be a list"
    return universe


# ── Image transforms ───────────────────────────────────────────────────────────

def _image_transform(size: tuple[int, int] = IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=_MEAN, std=_STD),
    ])


def _mask_transform(size: tuple[int, int] = IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(size, interpolation=transforms.InterpolationMode.NEAREST),
        transforms.ToTensor(),  # → [1, H, W] float32 in [0,1]
    ])


def decode_image(img_dict: dict) -> Image.Image:
    """Decode an HF image dict {"bytes": ..., "path": ...} to a PIL RGB image."""
    raw = img_dict.get("bytes") or img_dict.get("path")
    if isinstance(raw, (bytes, bytearray)):
        return Image.open(io.BytesIO(raw)).convert("RGB")
    raise ValueError(f"Cannot decode image from: {type(raw)}")


def decode_mask(mask_dict: dict) -> Image.Image:
    """Decode a binary mask to a grayscale PIL image (0=bg, 255=fg)."""
    raw = mask_dict.get("bytes") or mask_dict.get("path")
    if isinstance(raw, (bytes, bytearray)):
        return Image.open(io.BytesIO(raw)).convert("L")
    raise ValueError(f"Cannot decode mask from: {type(raw)}")


# ── Dataset ────────────────────────────────────────────────────────────────────

class RadGenomeDataset(Dataset):
    """
    Streams EvidenceAIResearch/radgenome-anatomy from HF Hub.

    Args:
        split:       "train" | "validation"
        view:        "PA" | "LL" | "both"  (if "both", returns two samples per volume)
        image_size:  spatial resolution to resize all images and masks to
        streaming:   if True, use HF streaming (no local cache, lower RAM)
        max_samples: cap dataset size (useful for quick testing)
    """

    def __init__(
        self,
        split: Literal["train", "validation"] = "validation",
        view: Literal["PA", "LL", "both"] = "PA",
        image_size: tuple[int, int] = IMAGE_SIZE,
        streaming: bool = False,
        max_samples: Optional[int] = None,
        repo_id: str = REPO_ID,
    ) -> None:
        from datasets import load_dataset

        self.view = view
        self.image_size = image_size
        self.label_universe = load_label_universe(repo_id)
        self.label_to_idx = {lbl: i for i, lbl in enumerate(self.label_universe)}
        self.n_classes = len(self.label_universe)

        self._img_tf  = _image_transform(image_size)
        self._mask_tf = _mask_transform(image_size)

        ds = load_dataset(repo_id, name="default", split=split, streaming=streaming)

        if streaming:
            self._data = ds
            self._len  = max_samples or int(1e9)  # unknown length in streaming mode
        else:
            if max_samples is not None:
                ds = ds.select(range(min(max_samples, len(ds))))
            self._data = ds
            self._len  = len(ds)

        # In "both" view mode the effective length doubles
        self._view_list: list[str] = (
            ["PA", "LL"] if view == "both" else [view]
        )

    def __len__(self) -> int:
        return self._len * len(self._view_list)

    def __getitem__(self, idx: int) -> dict:
        view_cycle = len(self._view_list)
        row_idx    = idx // view_cycle
        view       = self._view_list[idx % view_cycle]

        row = self._data[row_idx]
        return self._process_row(row, view)

    def _process_row(self, row: dict, view: str) -> dict:
        img_key    = f"image_{view.lower()}"
        labels_key = f"mask_labels_{view.lower()}"
        masks_key  = f"masks_{view.lower()}"

        # ── Image ─────────────────────────────────────────────────────────────
        pil_img = decode_image(row[img_key])
        image   = self._img_tf(pil_img)  # [3, H, W]

        # ── Masks ─────────────────────────────────────────────────────────────
        raw_labels: list[str]  = row[labels_key] or []
        raw_masks:  list[dict] = row[masks_key]  or []

        # Allocate full [n_classes, H, W] mask tensor (zeros = absent)
        H, W = self.image_size
        masks = torch.zeros(self.n_classes, H, W, dtype=torch.float32)

        for label, mask_dict in zip(raw_labels, raw_masks):
            cls_idx = self.label_to_idx.get(label)
            if cls_idx is None:
                continue
            pil_mask = decode_mask(mask_dict)
            m = self._mask_tf(pil_mask).squeeze(0)  # [H, W]
            masks[cls_idx] = (m > 0.5).float()

        return {
            "image":     image,          # [3, H, W]
            "masks":     masks,          # [210, H, W]
            "labels":    self.label_universe,
            "volume_id": row["volume_id"],
            "view":      view,
        }

    # ── Utilities ──────────────────────────────────────────────────────────────

    def denormalize(self, tensor: torch.Tensor) -> torch.Tensor:
        """Undo ImageNet normalisation → [0, 1]."""
        mean = torch.tensor(_MEAN, device=tensor.device).view(3, 1, 1)
        std  = torch.tensor(_STD,  device=tensor.device).view(3, 1, 1)
        return (tensor * std + mean).clamp(0, 1)


# ── DataLoader factory ─────────────────────────────────────────────────────────

def build_dataloader(
    split:       Literal["train", "validation"] = "validation",
    view:        Literal["PA", "LL", "both"] = "PA",
    batch_size:  int  = 4,
    num_workers: int  = 4,
    image_size:  tuple[int, int] = IMAGE_SIZE,
    streaming:   bool = False,
    max_samples: Optional[int] = None,
    repo_id:     str  = REPO_ID,
    shuffle:     bool = False,
    pin_memory:  bool = True,
) -> DataLoader:
    dataset = RadGenomeDataset(
        split=split,
        view=view,
        image_size=image_size,
        streaming=streaming,
        max_samples=max_samples,
        repo_id=repo_id,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
