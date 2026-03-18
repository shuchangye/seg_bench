"""
Registry of segmentation models: SMP (Unet, FPN, etc.) + SOTA (SegFormer, TransUNet, Swin-UNet).
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from . import sota

try:
    import segmentation_models_pytorch as smp
except ImportError:
    smp = None


def get_model(
    name: str,
    encoder: str = "resnet34",
    num_classes: int = 1,
    in_channels: int = 3,
    img_size: int | None = None,
    **kwargs: Any,
) -> nn.Module:
    """
    Return a segmentation model by name.

    name: unet, fpn, deeplabv3plus, ... (SMP) or segformer, transunet, swinunet (SOTA).
    encoder: backbone for SMP; for SegFormer use as variant (b0, b1, ...).
    num_classes: output channels (multi-label).
    img_size: used by TransUNet/Swin-UNet (default 256).
    """
    name_lower = name.lower()
    size = img_size or 256

    # SOTA models (SegFormer, TransUNet, Swin-UNet)
    sota_model = sota.get_sota_model(
        name_lower,
        num_classes=num_classes,
        in_channels=in_channels,
        encoder=encoder,
        img_size=size,
        **kwargs,
    )
    if sota_model is not None:
        return sota_model

    # SMP models
    if smp is None:
        raise ImportError("pip install segmentation-models-pytorch")

    common = dict(
        encoder_name=encoder,
        in_channels=in_channels,
        classes=num_classes,
        **kwargs,
    )
    if name_lower == "unet":
        return smp.Unet(**common)
    if name_lower == "unetplusplus":
        return smp.UnetPlusPlus(**common)
    if name_lower == "fpn":
        return smp.FPN(**common)
    if name_lower == "pan":
        return smp.PAN(**common)
    if name_lower == "linknet":
        return smp.Linknet(**common)
    if name_lower == "manet":
        return smp.MAnet(**common)
    if name_lower == "deeplabv3":
        return smp.DeepLabV3(**common)
    if name_lower == "deeplabv3plus":
        return smp.DeepLabV3Plus(**common)
    if name_lower == "pspnet":
        return smp.PSPNet(**common)

    raise ValueError(f"Unknown model: {name}. Choose from: {list_models()}")


def list_models() -> list[str]:
    """Return list of registered model names (SMP + SOTA)."""
    return [
        "unet",
        "unetplusplus",
        "fpn",
        "pan",
        "linknet",
        "manet",
        "deeplabv3",
        "deeplabv3plus",
        "pspnet",
        "segformer",
        "dpt",
        "upernet",
        "transunet",
        "swinunet",
        "unext",
        "utnet",
        "pidnet",
        "mask2former",
        "sam",
        "samhq",
        "efficientsam",
        "vmunet",
        "daeformer",
        "setr",
        "nnunet",
        "oneformer",
        "segmenter",
        "topformer",
        "seaformer",
    ]
