"""
models/sam.py

SAM (Segment Anything Model) zero-shot wrapper for multi-label anatomy segmentation.

Two inference modes
-------------------
1. AMG  (Automatic Mask Generation) — no prompts; generates all masks, then assigns
   each mask to the label whose GT centroid is closest (used only when GT is available
   at eval time; see evaluate.py).

2. Oracle-point — for each GT label channel supply a single point prompt at the
   GT centroid; this gives an upper-bound on SAM zero-shot performance.

Both modes return [N, C, H, W] float tensors compatible with SegmentationMetrics.

Usage::

    wrapper = SAMWrapper.from_pretrained("vit_h", "/path/to/sam_vit_h.pth")
    # oracle-point forward (needs gt_masks at eval time):
    pred = wrapper.forward_oracle(images, gt_masks)   # [N, C, H, W] binary float

    # AMG forward (no GT needed; slower):
    pred = wrapper.forward_amg(images, num_classes=210)  # [N, C, H, W]

Note: SAM is always zero-shot (is_zero_shot = True).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseSegmentor


# ── helpers ───────────────────────────────────────────────────────────────────

def _denorm(x: torch.Tensor) -> torch.Tensor:
    """ImageNet denormalise → [0, 1]."""
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0, 1)


def _to_uint8_hwc(t: torch.Tensor) -> np.ndarray:
    """[3, H, W] float tensor → (H, W, 3) uint8 numpy array."""
    arr = (t.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    return arr


def _gt_centroids(mask_chw: np.ndarray) -> list[tuple[float, float] | None]:
    """
    For each class channel return (x, y) centroid of foreground pixels, or None.
    mask_chw: [C, H, W] bool/float.
    """
    C = mask_chw.shape[0]
    centroids: list[tuple[float, float] | None] = []
    for c in range(C):
        ys, xs = np.where(mask_chw[c] > 0.5)
        if len(ys) == 0:
            centroids.append(None)
        else:
            centroids.append((float(xs.mean()), float(ys.mean())))
    return centroids


# ── main wrapper ───────────────────────────────────────────────────────────────

class SAMWrapper(BaseSegmentor):
    """
    Zero-shot SAM wrapper.

    Args:
        predictor: sam.SamPredictor instance.
        num_classes: number of anatomy labels.
        mode: "oracle_point" | "amg".
              oracle_point needs gt_masks at eval time (passed via forward_oracle).
              amg runs fully automatic mask generation (no GT needed).
        amg_points_per_side: AMG density (default 32 for speed; use 64 for quality).
    """

    def __init__(
        self,
        predictor,  # SamPredictor
        num_classes: int,
        mode: str = "oracle_point",
        amg_points_per_side: int = 32,
    ) -> None:
        super().__init__()
        self.predictor = predictor
        self.num_classes = num_classes
        self.mode = mode
        self.amg_points_per_side = amg_points_per_side
        self._amg_generator = None  # lazy-init

    @property
    def is_zero_shot(self) -> bool:
        return True

    # ── factory ──────────────────────────────────────────────────────────────

    @classmethod
    def from_pretrained(
        cls,
        model_type: str = "vit_h",
        checkpoint: str = "",
        num_classes: int = 210,
        mode: str = "oracle_point",
        device: str | torch.device = "cuda",
        amg_points_per_side: int = 32,
    ) -> "SAMWrapper":
        """
        Build SAMWrapper from a SAM checkpoint.

        model_type: "vit_h" | "vit_l" | "vit_b"
        checkpoint: path to .pth file (download from Meta/SAM release).
                    If empty string, attempts to use segment_anything default paths.
        """
        try:
            from segment_anything import sam_model_registry, SamPredictor
        except ImportError:
            raise ImportError(
                "segment-anything not installed.\n"
                "  pip install git+https://github.com/facebookresearch/segment-anything.git"
            )

        if not checkpoint:
            raise ValueError(
                "SAM requires a checkpoint. Download from:\n"
                "  https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth\n"
                "Then pass checkpoint='/path/to/sam_vit_h_4b8939.pth'."
            )

        sam = sam_model_registry[model_type](checkpoint=checkpoint)
        sam = sam.to(device)
        sam.eval()
        predictor = SamPredictor(sam)
        return cls(
            predictor=predictor,
            num_classes=num_classes,
            mode=mode,
            amg_points_per_side=amg_points_per_side,
        )

    # ── forward (train compat; returns zeros — not used in training) ──────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Standard forward stub (not useful without prompts).
        Use forward_oracle or forward_amg for real inference.
        Returns zeros [N, C, H, W] — call forward_oracle instead.
        """
        N, _, H, W = x.shape
        return torch.zeros(N, self.num_classes, H, W, device=x.device)

    # ── oracle-point inference ────────────────────────────────────────────────

    @torch.no_grad()
    def forward_oracle(
        self,
        images: torch.Tensor,    # [N, 3, H, W] ImageNet-norm
        gt_masks: torch.Tensor,  # [N, C, H, W] binary float GT
    ) -> torch.Tensor:
        """
        For each class channel with a foreground GT region, issue a single point
        prompt at the GT centroid and collect SAM's best mask.
        Returns [N, C, H, W] binary float predictions.
        """
        N, C, H, W = gt_masks.shape
        out = torch.zeros(N, C, H, W, dtype=torch.float32)

        imgs_rgb = _denorm(images)  # [N, 3, H, W] in [0,1]

        for b in range(N):
            img_np = _to_uint8_hwc(imgs_rgb[b])  # (H, W, 3)
            self.predictor.set_image(img_np)

            gt_np = gt_masks[b].cpu().numpy()       # [C, H, W]
            centroids = _gt_centroids(gt_np)

            for c, pt in enumerate(centroids):
                if pt is None:
                    continue  # class absent in GT — leave zeros
                # SAM expects [[x, y]], labels [[1]]
                point_coords = np.array([[pt[0], pt[1]]], dtype=np.float32)
                point_labels = np.array([1], dtype=np.int32)

                masks, scores, _ = self.predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    multimask_output=True,
                )
                # pick highest-score mask
                best = masks[scores.argmax()]  # (H, W) bool
                out[b, c] = torch.from_numpy(best.astype(np.float32))

        return out.to(images.device)

    # ── AMG inference ─────────────────────────────────────────────────────────

    @torch.no_grad()
    def forward_amg(
        self,
        images: torch.Tensor,    # [N, 3, H, W] ImageNet-norm
        gt_masks: Optional[torch.Tensor] = None,  # [N, C, H, W] for label assignment
    ) -> torch.Tensor:
        """
        Run Automatic Mask Generation for each image.
        If gt_masks is provided, assigns each generated mask to the GT class whose
        centroid is inside that mask (greedy, first match).
        Otherwise returns a dense multi-channel output where channels correspond to
        the top-K AMG masks sorted by predicted IoU (no semantic meaning).

        Returns [N, C, H, W] binary float predictions.
        """
        try:
            from segment_anything import SamAutomaticMaskGenerator
        except ImportError:
            raise ImportError("segment-anything not installed.")

        if self._amg_generator is None:
            self._amg_generator = SamAutomaticMaskGenerator(
                self.predictor.model,
                points_per_side=self.amg_points_per_side,
                pred_iou_thresh=0.88,
                stability_score_thresh=0.95,
                crop_n_layers=0,
                min_mask_region_area=100,
            )

        N = images.shape[0]
        _, _, H, W = images.shape
        out = torch.zeros(N, self.num_classes, H, W, dtype=torch.float32)
        imgs_rgb = _denorm(images)

        for b in range(N):
            img_np = _to_uint8_hwc(imgs_rgb[b])
            masks_info = self._amg_generator.generate(img_np)
            # masks_info: list of dicts with keys: segmentation, predicted_iou, ...

            if gt_masks is not None:
                # label assignment: for each GT class centroid, find AMG mask that contains it
                gt_np = gt_masks[b].cpu().numpy()
                centroids = _gt_centroids(gt_np)
                used = set()
                for c, pt in enumerate(centroids):
                    if pt is None:
                        continue
                    px, py = int(round(pt[0])), int(round(pt[1]))
                    px = max(0, min(W - 1, px))
                    py = max(0, min(H - 1, py))
                    best_iou = -1.0
                    best_seg = None
                    for i, mi in enumerate(masks_info):
                        if i in used:
                            continue
                        if mi["segmentation"][py, px]:
                            if mi["predicted_iou"] > best_iou:
                                best_iou = mi["predicted_iou"]
                                best_seg = mi["segmentation"]
                                best_i = i
                    if best_seg is not None:
                        out[b, c] = torch.from_numpy(best_seg.astype(np.float32))
                        used.add(best_i)
            else:
                # fill first min(num_generated, num_classes) channels by IoU rank
                ranked = sorted(masks_info, key=lambda m: -m["predicted_iou"])
                for c, mi in enumerate(ranked[: self.num_classes]):
                    out[b, c] = torch.from_numpy(mi["segmentation"].astype(np.float32))

        return out.to(images.device)


# ── SAM-HQ wrapper ─────────────────────────────────────────────────────────────

class SAMHQWrapper(SAMWrapper):
    """
    SAM-HQ (NeurIPS 2023): drop-in SAM replacement with higher-quality masks.
    pip install segment-anything-hq
    Checkpoints: https://huggingface.co/lkeab/hq-sam
    """

    @classmethod
    def from_pretrained(
        cls,
        model_type: str = "vit_h",
        checkpoint: str = "",
        num_classes: int = 210,
        mode: str = "oracle_point",
        device: str | torch.device = "cuda",
        amg_points_per_side: int = 32,
    ) -> "SAMHQWrapper":
        try:
            from segment_anything_hq import sam_model_registry, SamPredictor
        except ImportError:
            raise ImportError(
                "segment-anything-hq not installed.\n"
                "  pip install segment-anything-hq"
            )
        if not checkpoint:
            raise ValueError(
                "SAM-HQ requires a checkpoint. Download from:\n"
                "  https://huggingface.co/lkeab/hq-sam\n"
                "Then set sam_checkpoint in configs/sam_hq.yaml."
            )
        sam = sam_model_registry[model_type](checkpoint=checkpoint)
        sam = sam.to(device)
        sam.eval()
        predictor = SamPredictor(sam)
        return cls(
            predictor=predictor,
            num_classes=num_classes,
            mode=mode,
            amg_points_per_side=amg_points_per_side,
        )


# ── EfficientSAM wrapper ───────────────────────────────────────────────────────

class EfficientSAMWrapper(SAMWrapper):
    """
    EfficientSAM (CVPR 2024): lightweight SAM with masked image pretraining.
    Clone: git clone https://github.com/yformer/EfficientSAM external_repos/efficientsam
    Weights bundled in repo: weights/efficient_sam_vitt.pt / efficient_sam_vits.pt
    """

    @classmethod
    def from_pretrained(
        cls,
        variant: str = "vits",
        checkpoint: str = "",
        num_classes: int = 210,
        mode: str = "oracle_point",
        device: str | torch.device = "cuda",
        amg_points_per_side: int = 32,
    ) -> "EfficientSAMWrapper":
        import sys
        from pathlib import Path as _Path

        repo_path = _Path(__file__).resolve().parent.parent / "external_repos" / "efficientsam"
        if not repo_path.is_dir():
            raise ImportError(
                "EfficientSAM not found. Clone it:\n"
                "  git clone https://github.com/yformer/EfficientSAM "
                "benchmark/external_repos/efficientsam"
            )
        if str(repo_path) not in sys.path:
            sys.path.insert(0, str(repo_path))

        # Unzip bundled weights if needed (vits ships as .zip in the repo)
        weights_dir = repo_path / "weights"
        for fname in [f"efficient_sam_{variant}.pt"]:
            pt_path = weights_dir / fname
            zip_path = weights_dir / f"{fname}.zip"
            if not pt_path.exists() and zip_path.exists():
                import zipfile as _zf
                print(f"  [unzip] {zip_path.name} -> {pt_path.name}")
                with _zf.ZipFile(str(zip_path), "r") as zf:
                    zf.extractall(str(weights_dir))

        import os as _os
        _orig_dir = _os.getcwd()
        try:
            _os.chdir(str(repo_path))
            if variant == "vitt":
                from efficient_sam.build_efficient_sam import build_efficient_sam_vitt
                sam = build_efficient_sam_vitt()
            else:
                from efficient_sam.build_efficient_sam import build_efficient_sam_vits
                sam = build_efficient_sam_vits()
        except ImportError as e:
            raise ImportError(
                "EfficientSAM import failed. Check external_repos/efficientsam."
            ) from e
        finally:
            _os.chdir(_orig_dir)

        # Load checkpoint if provided (weights are also auto-loaded via the builder)
        if checkpoint:
            import torch as _torch
            state = _torch.load(checkpoint, map_location="cpu")
            sam.load_state_dict(state if "model" not in state else state["model"])

        sam = sam.to(device)
        sam.eval()

        # Build instance without SamPredictor (EfficientSAM has its own API)
        instance = cls.__new__(cls)
        torch.nn.Module.__init__(instance)
        instance.num_classes = num_classes
        instance.mode = mode
        instance.amg_points_per_side = amg_points_per_side
        instance._efficientsam = sam
        instance.predictor = None
        instance._amg_generator = None
        return instance

    @property
    def is_zero_shot(self) -> bool:
        return True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, _, H, W = x.shape
        return torch.zeros(N, self.num_classes, H, W, device=x.device)

    @torch.no_grad()
    def forward_oracle(
        self,
        images: torch.Tensor,
        gt_masks: torch.Tensor,
    ) -> torch.Tensor:
        """Oracle-point inference via EfficientSAM predict_masks."""
        N, C, H, W = gt_masks.shape
        out = torch.zeros(N, C, H, W, dtype=torch.float32)
        sam = self._efficientsam
        device = images.device
        imgs_norm = _denorm(images)

        for b in range(N):
            img_t = imgs_norm[b].unsqueeze(0).to(device)
            with torch.no_grad():
                img_emb = sam.get_image_embeddings(img_t)

            gt_np = gt_masks[b].cpu().numpy()
            for c in range(C):
                mask = gt_np[c]
                if mask.sum() == 0:
                    continue
                ys, xs = np.where(mask > 0.5)
                cx = float(xs.mean())
                cy = float(ys.mean())
                pt = torch.tensor([[[[cx, cy]]]], dtype=torch.float32, device=device)
                label = torch.ones(1, 1, 1, dtype=torch.long, device=device)
                with torch.no_grad():
                    pred_masks, _ = sam.predict_masks(
                        img_emb, pt, label,
                        multimask_output=False,
                        input_h=H, input_w=W,
                    )
                m = pred_masks[0, 0, 0]
                if m.shape[0] != H or m.shape[1] != W:
                    m = torch.nn.functional.interpolate(
                        m.float().unsqueeze(0).unsqueeze(0),
                        size=(H, W), mode="bilinear", align_corners=False,
                    ).squeeze()
                out[b, c] = (m > 0).float().cpu()

        return out.to(device)
