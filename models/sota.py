"""
SOTA segmentation models: SegFormer (HF), DPT (HF), TransUNet, Swin-UNet (optional local clones).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------------------------------------------------------
# SegFormer (Hugging Face) - pip install transformers
# -----------------------------------------------------------------------------

def _get_segformer(
    variant: str,
    num_classes: int,
    in_channels: int = 3,
    **kwargs: Any,
) -> nn.Module:
    try:
        from transformers import SegformerForSemanticSegmentation
    except ImportError:
        raise ImportError("SegFormer requires: pip install transformers")

    model = SegformerForSemanticSegmentation.from_pretrained(
        f"nvidia/mit-{variant}",
        num_labels=num_classes,
        ignore_mismatched_sizes=True,
    )
    if in_channels != 3:
        model.segformer.encoder.patch_embed.projection = nn.Conv2d(
            in_channels, model.config.hidden_sizes[0], kernel_size=7, stride=4, padding=3
        )
    return SegFormerWrapper(model, num_classes)


class SegFormerWrapper(nn.Module):
    """Wraps HF SegFormer: forward returns [N, C, H, W] logits (upsampled to input size)."""

    def __init__(self, model: nn.Module, num_classes: int):
        super().__init__()
        self.model = model
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, 3, H, W]
        out = self.model(pixel_values=x).logits  # [N, C, H/4, W/4]
        if out.shape[2:] != x.shape[2:]:
            out = nn.functional.interpolate(
                out, size=x.shape[2:], mode="bilinear", align_corners=False
            )
        return out


# -----------------------------------------------------------------------------
# DPT (Hugging Face) - pip install transformers
# -----------------------------------------------------------------------------

def _get_dpt(
    variant: str,
    num_classes: int,
    in_channels: int = 3,
    **kwargs: Any,
) -> nn.Module:
    try:
        from transformers import DPTForSemanticSegmentation
    except ImportError:
        raise ImportError("DPT requires: pip install transformers")

    # HF: Intel/dpt-large-ade (ViT-L), Intel/dpt-hybrid-semantic (ViT-Hybrid) if available
    model_id = "Intel/dpt-large-ade" if variant == "large" else "Intel/dpt-large-ade"
    model = DPTForSemanticSegmentation.from_pretrained(
        model_id,
        num_labels=num_classes,
        ignore_mismatched_sizes=True,
    )
    if in_channels != 3:
        # DPT ViT patch embedding: patch_size=16
        if hasattr(model, "dpt") and hasattr(model.dpt, "embeddings"):
            emb = model.dpt.embeddings
            if hasattr(emb, "patch_embed") and hasattr(emb.patch_embed, "projection"):
                emb.patch_embed.projection = nn.Conv2d(
                    in_channels,
                    model.config.hidden_size,
                    kernel_size=16,
                    stride=16,
                    padding=0,
                )
    return DPTWrapper(model, num_classes)


class DPTWrapper(nn.Module):
    """Wraps HF DPT: forward returns [N, C, H, W] logits (upsampled to input size)."""

    def __init__(self, model: nn.Module, num_classes: int):
        super().__init__()
        self.model = model
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(pixel_values=x).logits
        if out.shape[2:] != x.shape[2:]:
            out = nn.functional.interpolate(
                out, size=x.shape[2:], mode="bilinear", align_corners=False
            )
        return out


# -----------------------------------------------------------------------------
# UPerNet (Hugging Face) - pip install transformers
# -----------------------------------------------------------------------------

def _get_upernet(
    variant: str,
    num_classes: int,
    in_channels: int = 3,
    **kwargs: Any,
) -> nn.Module:
    try:
        from transformers import UperNetForSemanticSegmentation
    except ImportError:
        raise ImportError("UPerNet requires: pip install transformers")

    model_id = f"openmmlab/upernet-{variant}" if variant else "openmmlab/upernet-convnext-tiny"
    if variant not in ("convnext-tiny", "convnext-base", "swin-tiny", "swin-base"):
        model_id = "openmmlab/upernet-convnext-tiny"
    try:
        model = UperNetForSemanticSegmentation.from_pretrained(
            model_id,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )
    except Exception:
        model = UperNetForSemanticSegmentation.from_pretrained(
            "openmmlab/upernet-convnext-tiny",
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )
    return UPerNetWrapper(model, num_classes)


class UPerNetWrapper(nn.Module):
    """Wraps HF UPerNet: forward returns [N, C, H, W] logits."""

    def __init__(self, model: nn.Module, num_classes: int):
        super().__init__()
        self.model = model
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(pixel_values=x).logits
        if out.shape[2:] != x.shape[2:]:
            out = nn.functional.interpolate(
                out, size=x.shape[2:], mode="bilinear", align_corners=False
            )
        return out


# -----------------------------------------------------------------------------
# TransUNet (optional: clone https://github.com/Beckschen/TransUNet)
# Set TRANSUNET_PATH or place repo at benchmark/models/transunet_repo/
# -----------------------------------------------------------------------------

def _get_transunet(
    num_classes: int,
    in_channels: int = 3,
    img_size: int = 256,
    **kwargs: Any,
) -> nn.Module:
    path = os.environ.get("TRANSUNET_PATH") or str(
        Path(__file__).resolve().parent / "transunet_repo"
    )
    path = Path(path)
    if not path.is_dir():
        raise ImportError(
            "TransUNet not found. Clone the repo:\n"
            "  git clone https://github.com/Beckschen/TransUNet.git benchmark/models/transunet_repo\n"
            "Or set TRANSUNET_PATH to the repo root."
        )
    import sys
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    try:
        from networks.vit_seg_modeling import VisionTransformer as TransUNetBackbone
        from networks.vit_seg_configs import get_r50_b16_config
    except ImportError as e:
        raise ImportError(
            "TransUNet repo found but import failed. Ensure you cloned "
            "https://github.com/Beckschen/TransUNet (networks/vit_seg_modeling.py)."
        ) from e

    config = get_r50_b16_config()
    config.n_classes = num_classes
    config.n_skip = 3
    config.patches.size = (16, 16)
    net = TransUNetBackbone(
        config,
        img_size=img_size,
        num_classes=num_classes,
    )
    return TransUNetWrapper(net, img_size)


class TransUNetWrapper(nn.Module):
    """TransUNet returns [N, C, H, W]; ensure spatial size matches input."""

    def __init__(self, backbone: nn.Module, img_size: int):
        super().__init__()
        self.backbone = backbone
        self.img_size = img_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x)
        if out.shape[2:] != x.shape[2:]:
            out = nn.functional.interpolate(
                out, size=x.shape[2:], mode="bilinear", align_corners=False
            )
        return out


# -----------------------------------------------------------------------------
# Swin-UNet (optional: clone https://github.com/HuCaoFighting/Swin-Unet)
# Set SWINUNET_PATH or place at benchmark/models/swinunet_repo/
# -----------------------------------------------------------------------------

def _get_swinunet(
    num_classes: int,
    in_channels: int = 3,
    img_size: int = 256,
    **kwargs: Any,
) -> nn.Module:
    path = os.environ.get("SWINUNET_PATH") or str(
        Path(__file__).resolve().parent / "swinunet_repo"
    )
    path = Path(path)
    if not path.is_dir():
        raise ImportError(
            "Swin-UNet not found. Clone the repo:\n"
            "  git clone https://github.com/HuCaoFighting/Swin-Unet.git benchmark/models/swinunet_repo\n"
            "Or set SWINUNET_PATH to the repo root."
        )
    import sys
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    # HuCaoFighting/Swin-Unet uses SwinTransformerSys as the main class
    SwinCls = None
    for mod_name, cls_name in [
        ("networks.swin_transformer_unet_skip_expand_decoder_sys", "SwinTransformerSys"),
        ("networks.swin_transformer_unet_skip_expand_decoder_sys", "SwinUnet"),
        ("networks.swin_unet", "SwinUnet"),
        ("networks.swin_unet", "SwinTransformerSys"),
    ]:
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            SwinCls = getattr(mod, cls_name, None)
            if SwinCls is not None:
                break
        except ImportError:
            continue
    if SwinCls is None:
        raise ImportError(
            "Swin-UNet repo found but could not import SwinTransformerSys or SwinUnet. "
            "Check benchmark/models/swinunet_repo/networks/."
        )

    # SwinTransformerSys requires img_size divisible by patch_size(4) * window_size(7) = 28.
    # Snap to nearest valid size (e.g. 256 → 224, 512 → 504).
    patch_size, window_size = 4, 7
    stride = patch_size * window_size  # 28
    if img_size % stride != 0:
        snapped = max(stride, round(img_size / stride) * stride)
        print(f"  [swinunet] img_size={img_size} is not divisible by {stride}; "
              f"snapping to {snapped}")
        img_size = snapped

    # SwinTransformerSys signature: img_size, num_classes, in_chans, ...
    try:
        net = SwinCls(img_size=img_size, num_classes=num_classes, in_chans=in_channels)
    except TypeError:
        try:
            net = SwinCls(num_classes=num_classes, in_chans=in_channels)
        except TypeError:
            net = SwinCls(num_classes=num_classes)
    return SwinUNetWrapper(net)


class SwinUNetWrapper(nn.Module):
    """Ensure output spatial size matches input."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x)
        if out.shape[2:] != x.shape[2:]:
            out = nn.functional.interpolate(
                out, size=x.shape[2:], mode="bilinear", align_corners=False
            )
        return out


# -----------------------------------------------------------------------------
# UNeXt (external repo: benchmark/external_repos/unext or UNEXT_PATH)
# -----------------------------------------------------------------------------

def _get_unext(
    num_classes: int,
    in_channels: int = 3,
    img_size: int = 256,
    variant: str = "default",
    **kwargs: Any,
) -> nn.Module:
    path = os.environ.get("UNEXT_PATH") or str(
        Path(__file__).resolve().parent.parent / "external_repos" / "unext"
    )
    path = Path(path)
    if not path.is_dir() or not (path / "archs.py").is_file():
        raise ImportError(
            "UNeXt repo not found. Clone it:\n"
            "  git clone https://github.com/jeya-maria-jose/UNeXt-pytorch.git benchmark/external_repos/unext\n"
            "Or set UNEXT_PATH to the repo root."
        )
    import sys
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    # Stub mmcv.cnn.ConvModule (imported but unused in UNext)
    if "mmcv" not in sys.modules:
        import types
        mmcv = types.ModuleType("mmcv")
        mmcv.cnn = types.ModuleType("mmcv.cnn")
        mmcv.cnn.ConvModule = nn.Conv2d
        sys.modules["mmcv"] = mmcv
        sys.modules["mmcv.cnn"] = mmcv.cnn
    try:
        from archs import UNext, UNext_S
    except ImportError as e:
        raise ImportError(
            "UNeXt repo found but import failed. Install deps: pip install timm (and optionally mmcv)."
        ) from e
    cls = UNext_S if (variant or "").lower() == "s" else UNext
    net = cls(num_classes=num_classes, input_channels=in_channels, img_size=img_size)
    return UNeXtWrapper(net)


class UNeXtWrapper(nn.Module):
    """UNeXt output may differ in spatial size; interpolate to input size."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x)
        if out.shape[2:] != x.shape[2:]:
            out = nn.functional.interpolate(
                out, size=x.shape[2:], mode="bilinear", align_corners=False
            )
        return out


# -----------------------------------------------------------------------------
# UTNet (external repo: benchmark/external_repos/utnet or UTNET_PATH)
# -----------------------------------------------------------------------------

def _get_utnet(
    num_classes: int,
    in_channels: int = 3,
    base_chan: int = 32,
    **kwargs: Any,
) -> nn.Module:
    path = os.environ.get("UTNET_PATH") or str(
        Path(__file__).resolve().parent.parent / "external_repos" / "utnet"
    )
    path = Path(path)
    if not path.is_dir() or not (path / "model" / "utnet.py").is_file():
        raise ImportError(
            "UTNet repo not found. Clone it:\n"
            "  git clone https://github.com/yhygao/UTNet.git benchmark/external_repos/utnet\n"
            "Or set UTNET_PATH to the repo root."
        )
    import sys
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    try:
        from model.utnet import UTNet
    except ImportError as e:
        raise ImportError("UTNet repo found but import failed. Check model/ and deps.") from e
    net = UTNet(
        in_chan=in_channels,
        base_chan=base_chan,
        num_classes=num_classes,
        aux_loss=False,
    )
    return UTNetWrapper(net)


class UTNetWrapper(nn.Module):
    """UTNet forward returns [N, C, H, W]; ensure size matches input."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x)
        if isinstance(out, tuple):
            out = out[0]
        if out.shape[2:] != x.shape[2:]:
            out = nn.functional.interpolate(
                out, size=x.shape[2:], mode="bilinear", align_corners=False
            )
        return out


# -----------------------------------------------------------------------------
# PIDNet (external repo: benchmark/external_repos/pidnet or PIDNET_PATH)
# -----------------------------------------------------------------------------

def _get_pidnet(
    num_classes: int,
    in_channels: int = 3,
    variant: str = "m",
    **kwargs: Any,
) -> nn.Module:
    path = os.environ.get("PIDNET_PATH") or str(
        Path(__file__).resolve().parent.parent / "external_repos" / "pidnet"
    )
    path = Path(path)
    if not path.is_dir() or not (path / "models" / "pidnet.py").is_file():
        raise ImportError(
            "PIDNet repo not found. Clone it:\n"
            "  git clone https://github.com/XuJiacong/PIDNet.git benchmark/external_repos/pidnet\n"
            "Or set PIDNET_PATH to the repo root."
        )
    import sys
    # PIDNet repo uses "models" package; avoid clash with our benchmark.models
    saved_models = sys.modules.get("models")
    saved_path = sys.path.copy()
    try:
        sys.path.insert(0, str(path))
        if "models" in sys.modules:
            del sys.modules["models"]
        from models.pidnet import PIDNet
    except Exception as e:
        raise ImportError("PIDNet repo found but import failed. Check models/ and deps.") from e
    finally:
        for i, p in enumerate(sys.path):
            if p == str(path):
                sys.path.pop(i)
                break
        if saved_models is not None:
            sys.modules["models"] = saved_models
        elif "models" in sys.modules and "pidnet" in sys.modules.get("models", {}).__name__:
            del sys.modules["models"]
    # variant: s (planes=32), m (planes=64), l (m=3,n=4,planes=64)
    if (variant or "m").lower() == "s":
        net = PIDNet(m=2, n=3, num_classes=num_classes, planes=32, ppm_planes=96, head_planes=128, augment=False)
    elif (variant or "m").lower() == "l":
        net = PIDNet(m=3, n=4, num_classes=num_classes, planes=64, ppm_planes=112, head_planes=256, augment=False)
    else:
        net = PIDNet(m=2, n=3, num_classes=num_classes, planes=64, ppm_planes=96, head_planes=128, augment=False)
    return PIDNetWrapper(net)


class PIDNetWrapper(nn.Module):
    """PIDNet output is 1/8 resolution; interpolate to input size."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x)
        if isinstance(out, list):
            out = out[1] if len(out) > 1 else out[0]
        if out.shape[2:] != x.shape[2:]:
            out = nn.functional.interpolate(
                out, size=x.shape[2:], mode="bilinear", align_corners=False
            )
        return out


# -----------------------------------------------------------------------------
# Factory
# -----------------------------------------------------------------------------

def get_sota_model(
    name: str,
    num_classes: int,
    in_channels: int = 3,
    encoder: str | None = None,
    img_size: int = 256,
    **kwargs: Any,
) -> nn.Module | None:
    """
    Return a SOTA model if name is transunet, swinunet, segformer*, dpt; else None.
    encoder: for SegFormer/DPT, use as variant (e.g. b0, hybrid, large).
    """
    name_lower = name.lower()
    if name_lower == "transunet":
        return _get_transunet(num_classes=num_classes, in_channels=in_channels, img_size=img_size, **kwargs)
    if name_lower == "swinunet" or name_lower == "swin_unet":
        return _get_swinunet(num_classes=num_classes, in_channels=in_channels, img_size=img_size, **kwargs)
    if name_lower.startswith("segformer"):
        variant = (encoder or "b0").lower().replace("mit-", "")
        if variant not in ("b0", "b1", "b2", "b3", "b4", "b5"):
            variant = "b0"
        return _get_segformer(variant=variant, num_classes=num_classes, in_channels=in_channels, **kwargs)
    if name_lower == "dpt":
        variant = (encoder or "hybrid").lower()
        if variant not in ("hybrid", "large"):
            variant = "hybrid"
        return _get_dpt(variant=variant, num_classes=num_classes, in_channels=in_channels, **kwargs)
    if name_lower == "upernet":
        variant = (encoder or "convnext-tiny").lower().replace(" ", "-")
        if variant not in ("convnext-tiny", "convnext-base", "swin-tiny", "swin-base"):
            variant = "convnext-tiny"
        return _get_upernet(variant=variant, num_classes=num_classes, in_channels=in_channels, **kwargs)
    if name_lower == "unext":
        variant = (encoder or "default").lower()
        return _get_unext(
            num_classes=num_classes,
            in_channels=in_channels,
            img_size=img_size,
            variant=variant,
            **kwargs,
        )
    if name_lower == "utnet":
        base_chan = 32
        if encoder and str(encoder).isdigit():
            base_chan = int(encoder)
        return _get_utnet(
            num_classes=num_classes,
            in_channels=in_channels,
            base_chan=base_chan,
            **kwargs,
        )
    if name_lower == "pidnet":
        variant = (encoder or "m").lower()
        return _get_pidnet(
            num_classes=num_classes,
            in_channels=in_channels,
            variant=variant,
            **kwargs,
        )
    if name_lower == "mask2former":
        variant = (encoder or "tiny").lower()
        if variant not in ("tiny", "small", "base", "large"):
            variant = "tiny"
        from .mask2former import Mask2FormerWrapper
        return Mask2FormerWrapper.from_pretrained(
            variant=variant,
            num_classes=num_classes,
            num_queries=max(num_classes, 100),
        )
    if name_lower == "sam":
        checkpoint = kwargs.pop("checkpoint", kwargs.pop("sam_checkpoint", ""))
        model_type = (encoder or "vit_h").lower()
        from .sam import SAMWrapper
        return SAMWrapper.from_pretrained(
            model_type=model_type,
            checkpoint=checkpoint,
            num_classes=num_classes,
            mode=kwargs.pop("mode", "oracle_point"),
        )
    if name_lower == "samhq" or name_lower == "sam_hq":
        checkpoint = kwargs.pop("checkpoint", kwargs.pop("sam_checkpoint", ""))
        model_type = (encoder or "vit_h").lower()
        from .sam import SAMHQWrapper
        return SAMHQWrapper.from_pretrained(
            model_type=model_type,
            checkpoint=checkpoint,
            num_classes=num_classes,
            mode=kwargs.pop("mode", "oracle_point"),
        )
    if name_lower == "efficientsam" or name_lower == "efficient_sam":
        variant = (encoder or "vits").lower()
        checkpoint = kwargs.pop("checkpoint", kwargs.pop("sam_checkpoint", ""))
        from .sam import EfficientSAMWrapper
        return EfficientSAMWrapper.from_pretrained(
            variant=variant,
            checkpoint=checkpoint,
            num_classes=num_classes,
            mode=kwargs.pop("mode", "oracle_point"),
        )
    if name_lower == "vmunet" or name_lower == "vm_unet":
        return _get_vmunet(num_classes=num_classes, in_channels=in_channels, img_size=img_size, **kwargs)
    if name_lower == "daeformer" or name_lower == "dae_former":
        return _get_daeformer(num_classes=num_classes, in_channels=in_channels, img_size=img_size, **kwargs)
    if name_lower == "setr":
        variant = (encoder or "pup").lower()
        return _get_setr(variant=variant, num_classes=num_classes, in_channels=in_channels, img_size=img_size, **kwargs)
    if name_lower == "nnunet":
        variant = (encoder or "plain").lower()
        return _get_nnunet(variant=variant, num_classes=num_classes, in_channels=in_channels, img_size=img_size, **kwargs)
    if name_lower == "oneformer":
        variant = (encoder or "swin_tiny").lower()
        return _get_oneformer(variant=variant, num_classes=num_classes, **kwargs)
    if name_lower == "segmenter":
        variant = (encoder or "small").lower()
        return _get_segmenter(variant=variant, num_classes=num_classes, in_channels=in_channels, img_size=img_size, **kwargs)
    if name_lower == "topformer":
        variant = (encoder or "tiny").lower()
        return _get_topformer(variant=variant, num_classes=num_classes, in_channels=in_channels, img_size=img_size, **kwargs)
    if name_lower == "seaformer":
        variant = (encoder or "tiny").lower()
        return _get_seaformer(variant=variant, num_classes=num_classes, in_channels=in_channels, img_size=img_size, **kwargs)
    return None


# -----------------------------------------------------------------------------
# VM-UNet (clone: https://github.com/JCruan519/VM-UNet)
# Set VMUNET_PATH or place repo at benchmark/external_repos/vmunet/
# Requires: pip install mamba-ssm causal-conv1d
# -----------------------------------------------------------------------------

def _get_vmunet(
    num_classes: int,
    in_channels: int = 3,
    img_size: int = 256,
    **kwargs: Any,
) -> nn.Module:
    import sys
    path = os.environ.get("VMUNET_PATH") or str(
        Path(__file__).resolve().parent.parent / "external_repos" / "vmunet"
    )
    path = Path(path)
    if not path.is_dir():
        raise ImportError(
            "VM-UNet not found. Clone the repo:\n"
            "  git clone https://github.com/JCruan519/VM-UNet benchmark/external_repos/vmunet\n"
            "Then install deps: pip install mamba-ssm causal-conv1d\n"
            "Or set VMUNET_PATH to the repo root."
        )
    # Pre-check: mamba_ssm.ops.selective_scan_interface must be importable
    # mamba-ssm ≥2.x has a circular import via transformers; vmamba.py silently
    # swallows the ImportError (bare except), leaving selective_scan_fn undefined.
    try:
        import mamba_ssm.ops.selective_scan_interface as _ssi  # noqa: F401
        _ = getattr(_ssi, "selective_scan_fn", None)
        if _ is None:
            raise ImportError("selective_scan_fn not found in mamba_ssm installation")
    except Exception as _e:
        raise ImportError(
            "VM-UNet requires mamba-ssm with a working selective_scan_fn. "
            "mamba-ssm ≥2.x may have a circular import via transformers. "
            "Try: pip install 'mamba-ssm<2' causal-conv1d, or fix your transformers install."
        ) from _e

    # Insert models/ subdir to avoid colliding with benchmark's own 'models' package
    models_subdir = str(path / "models")
    if models_subdir not in sys.path:
        sys.path.insert(0, models_subdir)
    try:
        from vmunet.vmunet import VMUNet
    except (ImportError, NameError) as e:
        raise ImportError(
            "VM-UNet repo found but import failed. "
            "Ensure mamba-ssm and causal-conv1d are installed:\n"
            "  pip install mamba-ssm causal-conv1d"
        ) from e

    net = VMUNet(
        input_channels=in_channels,
        num_classes=num_classes,
        depths=[2, 2, 9, 2],
        depths_decoder=[2, 9, 2, 2],
        drop_path_rate=0.2,
    )

    class _VMUNetWrapper(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone

        def forward(self, x):
            out = self.backbone(x)
            if out.shape[2:] != x.shape[2:]:
                out = nn.functional.interpolate(
                    out, size=x.shape[2:], mode="bilinear", align_corners=False
                )
            return out

    return _VMUNetWrapper(net)


# -----------------------------------------------------------------------------
# DAEFormer (clone: https://github.com/xmindflow/DAEFormer)
# Set DAEFORMER_PATH or place repo at benchmark/external_repos/daeformer/
# -----------------------------------------------------------------------------

def _get_daeformer(
    num_classes: int,
    in_channels: int = 3,
    img_size: int = 256,
    **kwargs: Any,
) -> nn.Module:
    import sys
    path = os.environ.get("DAEFORMER_PATH") or str(
        Path(__file__).resolve().parent.parent / "external_repos" / "daeformer"
    )
    path = Path(path)
    if not path.is_dir():
        raise ImportError(
            "DAEFormer not found. Clone the repo:\n"
            "  git clone https://github.com/xmindflow/DAEFormer benchmark/external_repos/daeformer\n"
            "Or set DAEFORMER_PATH to the repo root."
        )
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    try:
        from networks.DAEFormer import DAEFormer
    except ImportError as e:
        raise ImportError(
            "DAEFormer repo found but import failed. "
            "Check benchmark/external_repos/daeformer/networks/DAEFormer.py."
        ) from e

    try:
        net = DAEFormer(num_classes=num_classes, img_size=img_size)
    except TypeError:
        net = DAEFormer(num_classes=num_classes)

    class _DAEFormerWrapper(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone

        def forward(self, x):
            out = self.backbone(x)
            if isinstance(out, (list, tuple)):
                out = out[0]
            if out.shape[2:] != x.shape[2:]:
                out = nn.functional.interpolate(
                    out, size=x.shape[2:], mode="bilinear", align_corners=False
                )
            return out

    return _DAEFormerWrapper(net)


# -----------------------------------------------------------------------------
# SETR – Segmentation TRansformer (CVPR 2021)
# Uses HF ViT backbone + PUP (Progressive UPsampling) decode head.
# pip install transformers
# encoder: "pup" (default) | "naive"
# backbone_size: "large" (ViT-L/16, default) | "base" (ViT-B/16)
# -----------------------------------------------------------------------------

def _get_setr(
    variant: str = "pup",
    num_classes: int = 210,
    in_channels: int = 3,
    img_size: int = 256,
    backbone_size: str = "large",
    **kwargs: Any,
) -> nn.Module:
    try:
        from transformers import ViTModel
    except ImportError:
        raise ImportError("SETR requires: pip install transformers")

    backbone_key = (backbone_size or "large").lower()
    if backbone_key == "base":
        model_id = "google/vit-base-patch16-224-in21k"
    else:
        model_id = "google/vit-large-patch16-224-in21k"

    vit = ViTModel.from_pretrained(model_id)
    return SETRWrapper(vit, num_classes=num_classes, img_size=img_size, variant=variant)


class SETRWrapper(nn.Module):
    """
    SETR: ViT encoder + PUP or Naive decoder.
    Input: [N, 3, H, W].  Output: [N, C, H, W] logits.
    ViT patch size is 16; at img_size=256 → 16×16 feature map.
    PUP decoder applies 4×(Conv→BN→ReLU→2×Upsample) to reach img_size.
    """

    def __init__(
        self,
        vit: nn.Module,
        num_classes: int,
        img_size: int = 256,
        variant: str = "pup",
    ) -> None:
        super().__init__()
        self.vit = vit
        self.num_classes = num_classes
        self.img_size = img_size
        self.patch_size = vit.config.patch_size      # 16
        hidden_size = vit.config.hidden_size          # 768 (Base) or 1024 (Large)

        if variant == "naive":
            # Direct 1×1 projection followed by bilinear upsample in forward()
            self.head = nn.Conv2d(hidden_size, num_classes, 1)
        else:
            # PUP: 4 stages of Conv→BN→ReLU→2× upsample (as in SETR paper)
            mid = 256
            layers: list[nn.Module] = []
            in_ch = hidden_size
            for _ in range(4):
                layers += [
                    nn.Conv2d(in_ch, mid, 3, padding=1),
                    nn.BatchNorm2d(mid),
                    nn.ReLU(inplace=True),
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                ]
                in_ch = mid
            layers.append(nn.Conv2d(mid, num_classes, 1))
            self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, _, H, W = x.shape
        # Resize to img_size for consistent patch grid
        if H != self.img_size or W != self.img_size:
            x_in = torch.nn.functional.interpolate(
                x, size=(self.img_size, self.img_size),
                mode="bilinear", align_corners=False,
            )
        else:
            x_in = x

        seq = self.vit(pixel_values=x_in).last_hidden_state  # [N, 1+P, D]
        seq = seq[:, 1:]  # drop CLS token → [N, P, D]

        fh = fw = self.img_size // self.patch_size
        feat = seq.permute(0, 2, 1).reshape(N, -1, fh, fw)  # [N, D, fh, fw]

        out = self.head(feat)
        if out.shape[2:] != (H, W):
            out = torch.nn.functional.interpolate(
                out, size=(H, W), mode="bilinear", align_corners=False
            )
        return out


# -----------------------------------------------------------------------------
# nnUNet architecture (nnUNetv2) – PlainConvUNet / ResidualEncoderUNet
# pip install nnunetv2
# encoder: "plain" (default) | "residual"
# -----------------------------------------------------------------------------

def _get_nnunet(
    variant: str = "plain",
    num_classes: int = 210,
    in_channels: int = 3,
    img_size: int = 256,
    **kwargs: Any,
) -> nn.Module:
    try:
        from dynamic_network_architectures.architectures.unet import PlainConvUNet, ResidualEncoderUNet
    except ImportError:
        raise ImportError(
            "nnUNet architecture requires: pip install nnunetv2\n"
            "  (installs dynamic-network-architectures with PlainConvUNet / ResidualEncoderUNet)"
        )

    UNetCls = ResidualEncoderUNet if (variant or "plain").lower() == "residual" else PlainConvUNet

    n_stages = 6
    features = [32, 64, 128, 256, 320, 320]

    try:
        net = UNetCls(
            input_channels=in_channels,
            n_stages=n_stages,
            features_per_stage=features,
            conv_op=nn.Conv2d,
            kernel_sizes=[[3, 3]] * n_stages,
            strides=[[1, 1]] + [[2, 2]] * (n_stages - 1),
            n_conv_per_stage=[2] * n_stages,
            num_classes=num_classes,
            n_conv_per_stage_decoder=[2] * (n_stages - 1),
            conv_bias=True,
            norm_op=nn.InstanceNorm2d,
            norm_op_kwargs={"eps": 1e-5, "affine": True},
            dropout_op=None,
            dropout_op_kwargs=None,
            nonlin=nn.LeakyReLU,
            nonlin_kwargs={"inplace": True},
            deep_supervision=False,
        )
    except TypeError:
        # Fallback for older nnunetv2 API
        net = UNetCls(
            input_channels=in_channels,
            n_stages=n_stages,
            features_per_stage=features,
            conv_op=nn.Conv2d,
            kernel_sizes=[[3, 3]] * n_stages,
            strides=[[1, 1]] + [[2, 2]] * (n_stages - 1),
            n_conv_per_stage=[2] * n_stages,
            num_classes=num_classes,
            n_conv_per_stage_decoder=[2] * (n_stages - 1),
            deep_supervision=False,
        )
    return NNUNetWrapper(net)


class NNUNetWrapper(nn.Module):
    """nnUNet PlainConvUNet / ResidualEncoderUNet wrapper; returns [N, C, H, W] logits."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x)
        if isinstance(out, (list, tuple)):
            out = out[0]  # deep_supervision=False but guard anyway
        if out.shape[2:] != x.shape[2:]:
            out = torch.nn.functional.interpolate(
                out, size=x.shape[2:], mode="bilinear", align_corners=False
            )
        return out


# -----------------------------------------------------------------------------
# OneFormer (CVPR 2023) – HF transformers
# pip install 'transformers>=4.33'
# encoder: "swin_tiny" (default) | "swin_large" | "dinat_large"
# -----------------------------------------------------------------------------

_ONEFORMER_HF_IDS: dict[str, str] = {
    "swin_tiny":   "shi-labs/oneformer_ade20k_swin_tiny",
    "swin_large":  "shi-labs/oneformer_ade20k_swin_large",
    "dinat_large": "shi-labs/oneformer_coco_dinat_large",
}


def _get_oneformer(
    variant: str = "swin_tiny",
    num_classes: int = 210,
    **kwargs: Any,
) -> nn.Module:
    try:
        from transformers import (
            OneFormerForUniversalSegmentation,
            OneFormerProcessor,
        )
    except ImportError:
        raise ImportError("OneFormer requires: pip install 'transformers>=4.33'")

    model_id = _ONEFORMER_HF_IDS.get(variant or "swin_tiny", _ONEFORMER_HF_IDS["swin_tiny"])

    model = OneFormerForUniversalSegmentation.from_pretrained(
        model_id,
        num_labels=num_classes,
        ignore_mismatched_sizes=True,
    )
    processor = OneFormerProcessor.from_pretrained(model_id)
    return OneFormerWrapper(model, processor, num_classes)


class OneFormerWrapper(nn.Module):
    """
    OneFormer wrapper: fine-tunable, returns [N, C, H, W] logits.
    Task token for 'semantic segmentation' is pre-computed and cached.
    """

    def __init__(
        self,
        hf_model: nn.Module,
        processor: Any,
        num_classes: int,
    ) -> None:
        super().__init__()
        self.hf_model = hf_model
        self.num_classes = num_classes

        # Pre-tokenize "the task is semantic segmentation" once
        seq_len = getattr(processor, "task_seq_length", 77)
        task_tokens = processor.tokenizer(
            ["the task is semantic segmentation"],
            padding="max_length",
            max_length=seq_len,
            truncation=True,
            return_tensors="pt",
        ).input_ids  # [1, seq_len]
        self.register_buffer("_task_tokens", task_tokens)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, _, H, W = x.shape
        task_inputs = self._task_tokens.expand(N, -1)  # [N, seq_len]

        outputs = self.hf_model(pixel_values=x, task_inputs=task_inputs)

        masks_logits = outputs.masks_queries_logits   # [N, Q, h, w]
        class_logits = outputs.class_queries_logits   # [N, Q, C+1]

        masks_up = torch.nn.functional.interpolate(
            masks_logits, size=(H, W), mode="bilinear", align_corners=False
        )

        class_probs = torch.softmax(class_logits[..., :-1], dim=-1)  # [N, Q, C]
        masks_flat = masks_up.flatten(2)                # [N, Q, HW]
        class_probs_t = class_probs.permute(0, 2, 1)   # [N, C, Q]
        out = torch.bmm(class_probs_t, masks_flat)      # [N, C, HW]
        return out.view(N, self.num_classes, H, W)


# =============================================================================
# Segmenter (ICCV 2021) – ViT backbone + linear decode head (Seg-Lin)
# Strudel et al., "Segmenter: Transformer for Semantic Segmentation"
# pip install timm
# encoder: "tiny" | "small" (default) | "base" | "large"
# =============================================================================

class SegmenterWrapper(nn.Module):
    """ViT backbone + linear decode head."""

    def __init__(self, backbone: nn.Module, num_classes: int, patch_size: int = 16):
        super().__init__()
        self.backbone = backbone
        self.patch_size = patch_size
        self.head = nn.Linear(backbone.embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        features = self.backbone.forward_features(x)        # [B, 1+N, D]
        patch_tokens = features[:, 1:]                      # drop CLS token → [B, N, D]
        h_p = H // self.patch_size
        w_p = W // self.patch_size
        logits = self.head(patch_tokens)                    # [B, N, num_classes]
        logits = logits.reshape(B, h_p, w_p, -1).permute(0, 3, 1, 2)
        return F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)


def _get_segmenter(
    variant: str = "small",
    num_classes: int = 210,
    in_channels: int = 3,
    img_size: int = 256,
    **kwargs: Any,
) -> nn.Module:
    try:
        import timm
    except ImportError:
        raise ImportError("Segmenter requires: pip install timm")
    _model_ids = {
        "tiny":  "vit_tiny_patch16_224",
        "small": "vit_small_patch16_224",
        "base":  "vit_base_patch16_224",
        "large": "vit_large_patch16_224",
    }
    model_id = _model_ids.get((variant or "small").lower(), "vit_small_patch16_224")
    backbone = timm.create_model(
        model_id, pretrained=False, num_classes=0, global_pool="",
        in_chans=in_channels, img_size=img_size,
    )
    return SegmenterWrapper(backbone, num_classes=num_classes, patch_size=16)


# =============================================================================
# TopFormer (CVPR 2022) – Token Pyramid Transformer
# Zhang et al., "TopFormer: Token Pyramid Transformer for Mobile Semantic Segmentation"
# standalone (no mmcv); uses timm MobileNetV2 backbone
# encoder: "tiny" (default) | "small" | "base"
# =============================================================================

class _TransformerBlock(nn.Module):
    """Single pre-norm transformer block (MHSA + FFN)."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.ffn(self.norm2(x))
        return x


class _ContextInjection(nn.Module):
    """Add spatially-upsampled context tokens to a feature map."""

    def __init__(self, ctx_dim: int, feat_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(ctx_dim, feat_dim, 1, bias=False),
            nn.BatchNorm2d(feat_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, feat: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        # ctx: [B, C_ctx, P, P]  feat: [B, C_feat, H, W]
        ctx_up = F.interpolate(ctx, size=feat.shape[-2:], mode="bilinear", align_corners=False)
        return feat + self.proj(ctx_up)


class TopFormerWrapper(nn.Module):
    """TopFormer: MobileNetV2 backbone + Token Pyramid + Transformer + Context Injection."""

    _CFGS = {
        "tiny":  dict(mv2="mobilenetv2_050", feat_idx=(1, 2, 3, 4), depth=4, heads=4),
        "small": dict(mv2="mobilenetv2_075", feat_idx=(1, 2, 3, 4), depth=4, heads=8),
        "base":  dict(mv2="mobilenetv2_100", feat_idx=(1, 2, 3, 4), depth=6, heads=8),
    }

    def __init__(
        self,
        backbone: nn.Module,
        channels: list[int],
        num_classes: int,
        depth: int = 4,
        heads: int = 4,
        pool_size: int = 16,
    ):
        super().__init__()
        self.backbone  = backbone
        self.pool_size = pool_size
        total_dim = sum(channels)

        self.tpm_pools = nn.ModuleList([nn.AdaptiveAvgPool2d(pool_size) for _ in channels])
        self.transformer = nn.Sequential(*[_TransformerBlock(total_dim, heads) for _ in range(depth)])
        self.cims = nn.ModuleList([_ContextInjection(c, c) for c in channels])

        # Project all scales to channels[0] before fusing
        fuse_dim = channels[0]
        self.fuse_projs = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c, fuse_dim, 1, bias=False), nn.BatchNorm2d(fuse_dim), nn.ReLU(inplace=True))
            if c != fuse_dim else nn.Identity()
            for c in channels
        ])
        self.head = nn.Conv2d(fuse_dim, num_classes, 1)
        self._channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        feats = self.backbone(x)                        # list of 4 feature maps

        # Token Pyramid Module: pool each scale → [B, P*P, C_i], concat
        tokens = torch.cat(
            [pool(f).flatten(2).transpose(1, 2) for pool, f in zip(self.tpm_pools, feats)],
            dim=-1,
        )                                               # [B, P*P, sum_C]

        tokens = self.transformer(tokens)               # [B, P*P, sum_C]

        # Context Injection: split tokens back per scale and add to features
        offset = 0
        P = self.pool_size
        enhanced = []
        for cim, feat, c in zip(self.cims, feats, self._channels):
            ctx = tokens[:, :, offset : offset + c]     # [B, P*P, c]
            ctx = ctx.transpose(1, 2).reshape(B, c, P, P)
            enhanced.append(cim(feat, ctx))
            offset += c

        # Fuse: project all scales to fuse_dim, upsample to finest resolution, sum
        out = self.fuse_projs[0](enhanced[0])
        for proj, f in zip(self.fuse_projs[1:], enhanced[1:]):
            out = out + F.interpolate(proj(f), size=out.shape[-2:], mode="bilinear", align_corners=False)

        out = self.head(out)
        return F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)


def _get_topformer(
    variant: str = "tiny",
    num_classes: int = 210,
    in_channels: int = 3,
    img_size: int = 256,
    **kwargs: Any,
) -> nn.Module:
    try:
        import timm
    except ImportError:
        raise ImportError("TopFormer requires: pip install timm")
    cfg = TopFormerWrapper._CFGS.get((variant or "tiny").lower(), TopFormerWrapper._CFGS["tiny"])
    backbone = timm.create_model(
        cfg["mv2"], pretrained=False, features_only=True,
        out_indices=cfg["feat_idx"], in_chans=in_channels,
    )
    channels = backbone.feature_info.channels()
    return TopFormerWrapper(
        backbone=backbone,
        channels=list(channels),
        num_classes=num_classes,
        depth=cfg["depth"],
        heads=cfg["heads"],
    )


# =============================================================================
# SeaFormer (ICLR 2023) – Squeeze-Enhanced Axial Transformer
# Wan et al., "SeaFormer: Squeeze-Enhanced Axial Transformer for Mobile Semantic Segmentation"
# standalone (no mmcv); uses timm MobileNetV2 backbone
# encoder: "tiny" (default) | "base" | "large"
# =============================================================================

class _SEAA(nn.Module):
    """Squeeze-Enhanced Axial Attention block.

    Squeezes the feature map to a small context, runs cross-attention between
    the full feature and the squeezed context, then restores the resolution.
    """

    def __init__(self, dim: int, squeeze_size: int = 8, heads: int = 4):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(squeeze_size)
        self.norm_q  = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn    = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.proj    = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False), nn.BatchNorm2d(dim), nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        # Squeeze global context
        ctx = self.squeeze(x).flatten(2).transpose(1, 2)   # [B, sq*sq, C]
        q   = self.norm_q(x.flatten(2).transpose(1, 2))    # [B, H*W, C]
        kv  = self.norm_kv(ctx)
        out, _ = self.attn(q, kv, kv, need_weights=False)  # [B, H*W, C]
        out = out.transpose(1, 2).reshape(B, C, H, W)
        return x + self.proj(out)


class SeaFormerWrapper(nn.Module):
    """SeaFormer: MobileNetV2 backbone + SEAA at each scale + fusion head."""

    _CFGS = {
        "tiny":  dict(mv2="mobilenetv2_050", feat_idx=(1, 2, 3, 4), heads=4, squeeze=4),
        "base":  dict(mv2="mobilenetv2_075", feat_idx=(1, 2, 3, 4), heads=4, squeeze=6),
        "large": dict(mv2="mobilenetv2_100", feat_idx=(1, 2, 3, 4), heads=8, squeeze=8),
    }

    def __init__(
        self,
        backbone: nn.Module,
        channels: list[int],
        num_classes: int,
        heads: int = 4,
        squeeze_size: int = 8,
    ):
        super().__init__()
        self.backbone = backbone
        self.seaa_blocks = nn.ModuleList(
            [_SEAA(c, squeeze_size=squeeze_size, heads=min(heads, c // 32) or 1)
             for c in channels]
        )
        # Fuse all scales to finest resolution
        fused_dim = channels[0]
        self.fuse_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, fused_dim, 1, bias=False),
                nn.BatchNorm2d(fused_dim),
                nn.ReLU(inplace=True),
            ) for c in channels[1:]
        ])
        self.head = nn.Conv2d(fused_dim, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        feats = self.backbone(x)

        # Apply SEAA at each scale
        feats = [seaa(f) for seaa, f in zip(self.seaa_blocks, feats)]

        # Fuse: upsample coarser scales to finest, then sum
        fine = feats[0]
        for conv, f in zip(self.fuse_convs, feats[1:]):
            fine = fine + F.interpolate(conv(f), size=fine.shape[-2:],
                                        mode="bilinear", align_corners=False)

        out = self.head(fine)
        return F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)


def _get_seaformer(
    variant: str = "tiny",
    num_classes: int = 210,
    in_channels: int = 3,
    img_size: int = 256,
    **kwargs: Any,
) -> nn.Module:
    try:
        import timm
    except ImportError:
        raise ImportError("SeaFormer requires: pip install timm")
    cfg = SeaFormerWrapper._CFGS.get((variant or "tiny").lower(), SeaFormerWrapper._CFGS["tiny"])
    backbone = timm.create_model(
        cfg["mv2"], pretrained=False, features_only=True,
        out_indices=cfg["feat_idx"], in_chans=in_channels,
    )
    channels = backbone.feature_info.channels()
    return SeaFormerWrapper(
        backbone=backbone,
        channels=list(channels),
        num_classes=num_classes,
        heads=cfg["heads"],
        squeeze_size=cfg["squeeze"],
    )
