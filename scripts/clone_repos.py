#!/usr/bin/env python3
"""
Clone repos required for the benchmark (TransUNet, Swin-UNet) and optionally all external SOTA repos.
Run from project root or benchmark/:  python benchmark/scripts/clone_repos.py [--all]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# Repos that the benchmark imports directly (required for run.py to train these models)
# TransUNet, Swin-UNet -> benchmark/models/; UNeXt, UTNet, PIDNet -> benchmark/external_repos/
BENCHMARK_REPOS = [
    ("transunet_repo", "https://github.com/Beckschen/TransUNet.git"),  # -> models/
    ("swinunet_repo", "https://github.com/HuCaoFighting/Swin-Unet.git"),  # -> models/
]
BENCHMARK_EXTERNAL_REPOS = [
    ("unext",        "https://github.com/jeya-maria-jose/UNeXt-pytorch.git"),
    ("utnet",        "https://github.com/yhygao/UTNet.git"),
    ("pidnet",       "https://github.com/XuJiacong/PIDNet.git"),
    ("vmunet",       "https://github.com/JCruan519/VM-UNet.git"),
    ("daeformer",    "https://github.com/xmindflow/DAEFormer.git"),
    ("efficientsam", "https://github.com/yformer/EfficientSAM.git"),
    # nnUNet / SETR / OneFormer: integrated via pip packages (nnunetv2, transformers).
    # Repos are cloned here for reference / paper assets only; run.py uses pip imports.
    ("nnunet",    "https://github.com/MIC-DKFZ/nnUNet.git"),
    ("setr",      "https://github.com/fudan-zvg/SETR.git"),
    ("oneformer", "https://github.com/SHI-Labs/OneFormer.git"),
    # Segmenter / TopFormer / SeaFormer: integrated via standalone timm-based wrappers.
    # Repos cloned here for reference only; run.py uses the wrappers directly.
    ("segmenter", "https://github.com/rstrudel/segmenter.git"),
    ("topformer", "https://github.com/hustvl/TopFormer.git"),
    ("seaformer", "https://github.com/fudan-zvg/SeaFormer.git"),
]

# Pip packages required for the newly-integrated models
PIP_PACKAGES: dict[str, str] = {
    "nnunet":    "nnunetv2",
    "setr":      "transformers",   # already likely installed; ensures >=4.33
    "oneformer": "transformers>=4.33",
}

# External SOTA models (configs with external: true); clone to external_repos/<name>/
# UNeXt, UTNet, PIDNet are cloned above (BENCHMARK_EXTERNAL_REPOS) and integrated in run.py
EXTERNAL_REPOS = [
    ("mask2former", "https://github.com/facebookresearch/Mask2Former"),
    ("maskformer", "https://github.com/facebookresearch/MaskFormer"),
    ("knet", "https://github.com/ZwwWayne/K-Net"),
    ("sam", "https://github.com/facebookresearch/segment-anything"),
    ("sam2", "https://github.com/facebookresearch/sam2"),
    ("mednext", "https://github.com/MIC-DKFZ/mednext"),
    ("twins", "https://github.com/LvanAI/Twins"),
    ("lawin", "https://github.com/mikehaku/lawin_train_master"),
    ("hrnet_ocr", "https://github.com/HRNet/HRNet-Semantic-Segmentation"),
    ("medsam", "https://github.com/bowang-lab/MedSAM"),
    ("medsam2", "https://github.com/SuperMedIntel/Medical-SAM2"),
    ("bisenet", "https://github.com/KudoKhang/BiSeNet"),
    ("pointrend", "https://github.com/facebookresearch/detectron2"),
    ("nnsam", "https://github.com/Kent0n-Li/nnSAM_v0"),
    ("mmsegmentation", "https://github.com/open-mmlab/mmsegmentation"),  # DANet, EMANet, BiSeNet, etc.
    ("gated_scnn", "https://github.com/nvidia/nvidia-semantic-segmentation"),
]


def find_benchmark_dir() -> Path:
    """Resolve benchmark/ from script location."""
    script = Path(__file__).resolve()
    # script is benchmark/scripts/clone_repos.py
    return script.parent.parent


def run(cmd: list[str], cwd: Path | None = None) -> bool:
    r = subprocess.run(cmd, cwd=cwd)
    return r.returncode == 0


def clone_if_missing(dest: Path, url: str, name: str) -> bool:
    if dest.is_dir() and (dest / ".git").is_dir():
        print(f"  [skip] {name} already at {dest}")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"  [skip] {dest} exists but is not a git repo; remove it to re-clone")
        return False
    print(f"  [clone] {name} -> {dest}")
    return run(["git", "clone", "--depth", "1", url, str(dest)])


def main() -> int:
    ap = argparse.ArgumentParser(description="Clone repos for the segmentation benchmark.")
    ap.add_argument(
        "--all",
        action="store_true",
        help="Also clone all external SOTA repos into benchmark/external_repos/.",
    )
    ap.add_argument(
        "--install-requirements",
        action="store_true",
        help="Run pip install -r requirements.txt in TransUNet and Swin-UNet after cloning.",
    )
    ap.add_argument(
        "--install-packages",
        action="store_true",
        help="pip install nnunetv2 and ensure transformers>=4.33 (for nnUNet/SETR/OneFormer).",
    )
    args = ap.parse_args()

    benchmark_dir = find_benchmark_dir()
    models_dir = benchmark_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print("Cloning benchmark-required repos (for TransUNet & Swin-UNet configs)...")
    for folder, url in BENCHMARK_REPOS:
        dest = models_dir / folder
        if not clone_if_missing(dest, url, folder):
            return 1
        if args.install_requirements:
            req = dest / "requirements.txt"
            if req.is_file():
                print(f"  [pip] install -r {req}")
                run([sys.executable, "-m", "pip", "install", "-r", str(req)])

    external_dir = benchmark_dir / "external_repos"
    external_dir.mkdir(parents=True, exist_ok=True)
    print("\nCloning integrated external repos (UNeXt, UTNet, PIDNet)...")
    for name, url in BENCHMARK_EXTERNAL_REPOS:
        dest = external_dir / name
        if not clone_if_missing(dest, url, name):
            pass

    if args.install_packages:
        print("\nInstalling pip packages for nnUNet / SETR / OneFormer...")
        for name, pkg in PIP_PACKAGES.items():
            print(f"  [pip] install {pkg}  (for {name})")
            run([sys.executable, "-m", "pip", "install", pkg])

    if args.all:
        print("\nCloning remaining external SOTA repos (for manual run)...")
        for name, url in EXTERNAL_REPOS:
            dest = external_dir / name
            if not clone_if_missing(dest, url, name):
                # Non-fatal: some URLs may be private or renamed
                pass

    print("\nDone. In-benchmark models (TransUNet, Swin-UNet, UNeXt, UTNet, PIDNet, nnUNet, SETR, OneFormer) are ready to run.")
    if args.install_packages:
        print("nnUNet/SETR/OneFormer pip packages installed.")
    if args.all:
        print("External repos are in benchmark/external_repos/; run each from its folder.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
