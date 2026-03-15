"""
models/base.py

Abstract base class for all segmentors in this benchmark.
Every model wrapper must return [N, C, H, W] logits from forward().
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn


class BaseSegmentor(ABC, nn.Module):
    """
    Minimal contract for all benchmark segmentor wrappers.

    Subclasses must implement:
        forward(x) -> Tensor[N, C, H, W]   # raw logits (before sigmoid/softmax)

    Optional overrides:
        predict(x) -> Tensor[N, C, H, W]   # sigmoid-thresholded binary masks
        is_zero_shot -> bool                # True for SAM/foundation models with no training
    """

    @property
    def is_zero_shot(self) -> bool:
        """Return True if this model does not require/support training."""
        return False

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: FloatTensor [N, 3, H, W], ImageNet-normalised.
        Returns:
            logits: FloatTensor [N, C, H, W]
        """
        ...

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Return binary [N, C, H, W] predictions (0/1 float)."""
        with torch.no_grad():
            logits = self.forward(x)
            return (torch.sigmoid(logits) >= threshold).float()
