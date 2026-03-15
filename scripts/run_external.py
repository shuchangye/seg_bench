#!/usr/bin/env python3
"""
Run or stub an external SOTA model. Writes metrics.json to output_dir so report.py can list the run.
When no external runner is implemented, writes a placeholder so "run all" still produces a full report.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


# Map run_name (config stem) -> (model_display_name, repo_url). Used for placeholder and docs.
EXTERNAL_MODELS = {
    "setr": ("SETR", "https://github.com/rawmean/SETR"),
    "segmenter": ("Segmenter", "https://github.com/rstrudel/segmenter"),
    "mask2former": ("Mask2Former", "https://github.com/facebookresearch/Mask2Former"),
    "maskformer": ("MaskFormer", "https://github.com/facebookresearch/MaskFormer"),
    "knet": ("K-Net", "https://github.com/ZwwWayne/K-Net"),
    "nnunet": ("nnUNet", "https://github.com/MIC-DKFZ/nnUNet"),
    "unext": ("UNeXt", "https://github.com/jeya-maria-jose/UNeXt-pytorch"),
    "utnet": ("UTNet", "https://github.com/yhygao/UTNet"),
    "pidnet": ("PIDNet", "https://github.com/XuJiacong/PIDNet"),
    "oneformer": ("OneFormer", "https://github.com/SHI-Labs/OneFormer"),
    "sam": ("Segment Anything (SAM)", "https://github.com/facebookresearch/segment-anything"),
    "sam2": ("SAM 2", "https://github.com/facebookresearch/sam2"),
    "mednext": ("MedNeXt", "https://github.com/MIC-DKFZ/mednext"),
    "topformer": ("TopFormer", "https://github.com/hustvl/TopFormer"),
    "seaformer": ("SeaFormer", "https://github.com/fudan-zvg/SeaFormer"),
    "twins": ("Twins", "https://github.com/LvanAI/Twins"),
    "lawin": ("Lawin", "https://github.com/mikehaku/lawin_train_master"),
    "hrnet_ocr": ("HRNet+OCR", "https://github.com/HRNet/HRNet-Semantic-Segmentation"),
    "medsam": ("MedSAM", "https://github.com/bowang-lab/MedSAM"),
    "medsam2": ("MedSAM2", "https://github.com/SuperMedIntel/Medical-SAM2"),
    "bisenet": ("BiSeNet", "https://github.com/KudoKhang/BiSeNet"),
    "pointrend": ("PointRend", "https://github.com/facebookresearch/detectron2"),
    "nnsam": ("nnSAM", "https://github.com/Kent0n-Li/nnSAM_v0"),
    "danet": ("DANet", "https://github.com/open-mmlab/mmsegmentation"),
    "emanet": ("EMANet", "https://github.com/open-mmlab/mmsegmentation"),
    "gated_scnn": ("Gated-SCNN", "https://github.com/nvidia/nvidia-semantic-segmentation"),
}


def write_placeholder_metrics(output_dir: Path, run_name: str, config: dict) -> None:
    """Write metrics.json so report.py lists this run; metrics are null until run externally."""
    display_name, repo_url = EXTERNAL_MODELS.get(
        run_name.lower(), (run_name, "")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "best_val_dice": None,
        "best_val_iou": None,
        "status": "external_placeholder",
        "message": f"Run externally: {repo_url}",
        "config": {
            **config,
            "model": {
                "name": display_name,
                "encoder": "external",
            },
        },
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"  [external] {display_name}: placeholder written. To run: {repo_url}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run or stub external SOTA model.")
    parser.add_argument("--run-name", type=str, required=True, help="Config stem (e.g. setr).")
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML (optional).")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    config = {}
    if args.config and Path(args.config).is_file():
        import yaml
        with open(args.config, encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}

    # For now we only write placeholder. You can add per-model subprocess calls here later.
    write_placeholder_metrics(output_dir, args.run_name, config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
