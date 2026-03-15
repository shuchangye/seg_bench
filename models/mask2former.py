"""
models/mask2former.py

Mask2Former fine-tunable wrapper for multi-label anatomy segmentation.

Uses the Hugging Face `transformers` implementation:
    facebook/mask2former-swin-tiny-ade-semantic   (fast, ~28 M params)
    facebook/mask2former-swin-base-ade-semantic   (larger)
    facebook/mask2former-swin-large-ade-semantic  (best quality)

The HF Mask2Former head produces per-query class logits + binary masks.
We re-purpose the queries as anatomy channels by replacing the final
classifier layer to output `num_classes + 1` scores (+ "no-object").

forward() returns [N, C, H, W] logits (not thresholded) so it integrates
seamlessly with SegmentationMetrics and train_eval.py.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseSegmentor


# ── helpers ───────────────────────────────────────────────────────────────────

_HF_IDS = {
    "tiny":  "facebook/mask2former-swin-tiny-ade-semantic",
    "small": "facebook/mask2former-swin-small-ade-semantic",
    "base":  "facebook/mask2former-swin-base-ade-semantic",
    "large": "facebook/mask2former-swin-large-ade-semantic",
}


def _load_hf_mask2former(model_id: str, num_classes: int) -> tuple[Any, Any]:
    """Load Mask2Former model + image processor from HF Hub."""
    try:
        from transformers import (
            Mask2FormerForUniversalSegmentation,
            Mask2FormerImageProcessor,
        )
    except ImportError:
        raise ImportError(
            "Mask2Former requires transformers >= 4.34:\n"
            "  pip install 'transformers>=4.34'"
        )

    processor = Mask2FormerImageProcessor.from_pretrained(
        model_id,
        do_resize=False,
        do_normalize=False,  # images already normalised by our pipeline
        ignore_index=255,
        reduce_labels=False,
    )
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        model_id,
        num_labels=num_classes,
        ignore_mismatched_sizes=True,
    )
    return model, processor


# ── wrapper ───────────────────────────────────────────────────────────────────

class Mask2FormerWrapper(BaseSegmentor):
    """
    Mask2Former wrapper: fine-tunable, returns [N, C, H, W] logits.

    During training: pass (images, masks) and use BCE loss on the output.
    During eval: call predict() which thresholds sigmoid outputs.

    Args:
        model_id: HF model hub ID or short key (tiny/small/base/large).
        num_classes: number of anatomy labels (e.g. 210).
        num_queries: number of mask queries; default 100 (original Mask2Former).
                     For 210 classes you may want ≥ 210.
    """

    def __init__(
        self,
        hf_model: nn.Module,
        num_classes: int,
        num_queries: int = 100,
    ) -> None:
        super().__init__()
        self.hf_model = hf_model
        self.num_classes = num_classes
        self.num_queries = num_queries

    @classmethod
    def from_pretrained(
        cls,
        variant: str = "tiny",
        num_classes: int = 210,
        num_queries: int = 210,
    ) -> "Mask2FormerWrapper":
        """
        Args:
            variant: "tiny" | "small" | "base" | "large" or a full HF model ID.
            num_classes: number of output classes.
            num_queries: how many mask queries to use (set >= num_classes for best coverage).
        """
        model_id = _HF_IDS.get(variant, variant)
        hf_model, _ = _load_hf_mask2former(model_id, num_classes)

        # Increase num_queries if needed by resizing the query embedding
        try:
            orig_nq = hf_model.config.num_queries
            if num_queries != orig_nq:
                # Replace query embeddings
                old_emb = hf_model.model.queries_embedder.weight  # [orig_nq, d]
                d = old_emb.shape[1]
                new_emb = nn.Embedding(num_queries, d)
                nn.init.normal_(new_emb.weight)
                hf_model.model.queries_embedder = new_emb
                hf_model.config.num_queries = num_queries
        except AttributeError:
            pass  # different model structure; keep as-is

        return cls(hf_model=hf_model, num_classes=num_classes, num_queries=num_queries)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [N, 3, H, W] ImageNet-normalised float tensor.
        Returns:
            logits: [N, C, H, W]  (C = num_classes)
        """
        N, _, H, W = x.shape

        # HF Mask2Former expects a list of dicts or pixel_values tensor
        outputs = self.hf_model(pixel_values=x)

        # outputs.masks_queries_logits: [N, num_queries, H/4, W/4]
        # outputs.class_queries_logits: [N, num_queries, num_classes+1]
        masks_logits  = outputs.masks_queries_logits   # [N, Q, h, w]
        class_logits  = outputs.class_queries_logits   # [N, Q, C+1]

        # Upsample masks to original resolution
        masks_up = F.interpolate(
            masks_logits, size=(H, W), mode="bilinear", align_corners=False
        )  # [N, Q, H, W]

        # Soft-assign each query to a class via softmax over class axis
        # (drop the "no-object" last class)
        class_probs = torch.softmax(class_logits[..., :-1], dim=-1)  # [N, Q, C]

        # per-pixel logit for class c = sum_q ( class_prob[c|q] * mask_logit[q] )
        # shapes: [N, Q, C] x [N, Q, H*W] -> [N, C, H*W]
        masks_flat = masks_up.flatten(2)               # [N, Q, HW]
        class_probs_t = class_probs.permute(0, 2, 1)  # [N, C, Q]
        out = torch.bmm(class_probs_t, masks_flat)     # [N, C, HW]
        out = out.view(N, self.num_classes, H, W)

        return out
