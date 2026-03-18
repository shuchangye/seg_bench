#!/usr/bin/env python3
"""
scripts/setup.py — one-stop setup for the RadGenome-ChestCT segmentation benchmark.

What this script does:
  1. Install core pip requirements (requirements.txt or requirements-benchmark.txt)
  2. Install segment-anything + segment-anything-hq packages
  3. Download SAM and SAM-HQ checkpoint(s) to benchmark/checkpoints/
  4. Clone integrated model repos (TransUNet, Swin-UNet, UNeXt, UTNet, PIDNet,
     EfficientSAM, VM-UNet, DAEFormer)
  5. (Optional) Download the HuggingFace dataset to disk

Run from anywhere inside the project:
    python benchmark/scripts/setup.py
    python benchmark/scripts/setup.py --minimal       # core packages only, no transformers
    python benchmark/scripts/setup.py --sam vit_b     # download ViT-B SAM checkpoint (375 MB)
    python benchmark/scripts/setup.py --no-sam-hq     # skip SAM-HQ checkpoint download
    python benchmark/scripts/setup.py --no-clone      # skip repo cloning
    python benchmark/scripts/setup.py --download-dataset  # also download the HF dataset
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import urllib.request
from pathlib import Path

# ── checkpoint URLs ────────────────────────────────────────────────────────────

SAM_CHECKPOINTS = {
    "vit_h": (
        "sam_vit_h_4b8939.pth",
        "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
        "2.4 GB",
    ),
    "vit_l": (
        "sam_vit_l_0b3195.pth",
        "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
        "1.2 GB",
    ),
    "vit_b": (
        "sam_vit_b_01ec64.pth",
        "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
        "375 MB",
    ),
}

SAM_HQ_CHECKPOINTS = {
    "vit_h": (
        "sam_hq_vit_h.pth",
        "https://huggingface.co/lkeab/hq-sam/resolve/main/sam_hq_vit_h.pth",
        "2.4 GB",
    ),
    "vit_l": (
        "sam_hq_vit_l.pth",
        "https://huggingface.co/lkeab/hq-sam/resolve/main/sam_hq_vit_l.pth",
        "1.2 GB",
    ),
    "vit_b": (
        "sam_hq_vit_b.pth",
        "https://huggingface.co/lkeab/hq-sam/resolve/main/sam_hq_vit_b.pth",
        "375 MB",
    ),
    "vit_tiny": (
        "sam_hq_vit_tiny.pth",
        "https://huggingface.co/lkeab/hq-sam/resolve/main/sam_hq_vit_tiny.pth",
        "40 MB",
    ),
}

# ── helpers ────────────────────────────────────────────────────────────────────

def find_benchmark_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def run_pip(*args: str) -> bool:
    cmd = [sys.executable, "-m", "pip", "install", *args]
    print(f"  $ {' '.join(cmd)}")
    result = subprocess.run(cmd)
    return result.returncode == 0


def run_cmd(cmd: list[str], cwd: Path | None = None) -> bool:
    print(f"  $ {' '.join(str(c) for c in cmd)}")
    result = subprocess.run(cmd, cwd=cwd)
    return result.returncode == 0


def clone_if_missing(dest: Path, url: str, name: str) -> bool:
    if dest.is_dir() and (dest / ".git").is_dir():
        print(f"  [skip] {name} already cloned at {dest.relative_to(find_benchmark_dir())}")
        return True
    if dest.exists():
        print(f"  [skip] {dest} exists but is not a git repo; remove it to re-clone")
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [clone] {name}")
    return run_cmd(["git", "clone", "--depth", "1", url, str(dest)])


def download_with_progress(url: str, dest: Path) -> None:
    """Download url to dest with a simple progress indicator."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading {dest.name} …", flush=True)

    def _reporthook(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100, downloaded * 100 // total_size)
            mb = downloaded / 1_048_576
            total_mb = total_size / 1_048_576
            print(f"\r  {pct:3d}%  {mb:.0f}/{total_mb:.0f} MB", end="", flush=True)

    urllib.request.urlretrieve(url, str(dest), reporthook=_reporthook)
    print()  # newline after progress


# ── steps ─────────────────────────────────────────────────────────────────────

def step_pip(benchmark_dir: Path, minimal: bool) -> None:
    print("\n[1/4] Installing pip packages …")
    req = benchmark_dir / ("requirements-benchmark.txt" if minimal else "requirements.txt")
    if not req.is_file():
        # fallback
        req = benchmark_dir / "requirements-benchmark.txt"
    if req.is_file():
        run_pip("-r", str(req))
    else:
        print(f"  [warn] requirements file not found at {req}; skipping")



def step_sam_package() -> None:
    print("\n[2/4] Installing segment-anything packages …")
    try:
        import segment_anything  # noqa: F401
        print("  [skip] segment-anything already installed")
    except ImportError:
        run_pip("git+https://github.com/facebookresearch/segment-anything.git")
    try:
        import segment_anything_hq  # noqa: F401
        print("  [skip] segment-anything-hq already installed")
    except ImportError:
        run_pip("segment-anything-hq")


def step_sam_checkpoint(benchmark_dir: Path, variants: list[str]) -> None:
    print("\n[3/4] Downloading SAM checkpoint(s) …")
    checkpoints_dir = benchmark_dir / "checkpoints"
    checkpoints_dir.mkdir(exist_ok=True)

    for variant in variants:
        if variant not in SAM_CHECKPOINTS:
            print(f"  [warn] Unknown SAM variant '{variant}'. Choose from: {list(SAM_CHECKPOINTS)}")
            continue
        filename, url, size = SAM_CHECKPOINTS[variant]
        dest = checkpoints_dir / filename
        if dest.is_file():
            print(f"  [skip] {filename} already exists ({dest})")
        else:
            print(f"  Fetching {variant} ({size})")
            download_with_progress(url, dest)
            print(f"  Saved to {dest}")

    # Patch sam.yaml to point to the first downloaded checkpoint
    sam_yaml = benchmark_dir / "configs" / "sam.yaml"
    if sam_yaml.is_file() and variants:
        first_variant = variants[0]
        if first_variant in SAM_CHECKPOINTS:
            filename = SAM_CHECKPOINTS[first_variant][0]
            ckpt_rel = f"checkpoints/{filename}"
            text = sam_yaml.read_text()
            import re
            text = re.sub(
                r"(sam_checkpoint:\s*).*",
                f"\\g<1>{ckpt_rel}  # downloaded by scripts/setup.py",
                text,
            )
            # also set encoder to match variant
            text = re.sub(r"(encoder:\s*)\S+", f"\\g<1>{first_variant}", text)
            sam_yaml.write_text(text)
            print(f"  Updated configs/sam.yaml → sam_checkpoint: {ckpt_rel}")


def step_sam_hq_checkpoint(benchmark_dir: Path, variants: list[str]) -> None:
    print("\n  [SAM-HQ] Downloading SAM-HQ checkpoint(s) …")
    checkpoints_dir = benchmark_dir / "checkpoints"
    checkpoints_dir.mkdir(exist_ok=True)

    for variant in variants:
        if variant not in SAM_HQ_CHECKPOINTS:
            print(f"  [warn] Unknown SAM-HQ variant '{variant}'. Choose from: {list(SAM_HQ_CHECKPOINTS)}")
            continue
        filename, url, size = SAM_HQ_CHECKPOINTS[variant]
        dest = checkpoints_dir / filename
        if dest.is_file():
            print(f"  [skip] {filename} already exists")
        else:
            print(f"  Fetching SAM-HQ {variant} ({size})")
            download_with_progress(url, dest)
            print(f"  Saved to {dest}")

    # Patch configs/sam_hq.yaml to point to downloaded checkpoint
    sam_hq_yaml = benchmark_dir / "configs" / "sam_hq.yaml"
    if sam_hq_yaml.is_file() and variants:
        first_variant = variants[0]
        if first_variant in SAM_HQ_CHECKPOINTS:
            filename = SAM_HQ_CHECKPOINTS[first_variant][0]
            ckpt_rel = f"checkpoints/{filename}"
            import re
            text = sam_hq_yaml.read_text()
            text = re.sub(r"(sam_checkpoint:\s*).*", f"\\g<1>{ckpt_rel}", text)
            text = re.sub(r"(encoder:\s*)\S+", f"\\g<1>{first_variant}", text)
            sam_hq_yaml.write_text(text)
            print(f"  Updated configs/sam_hq.yaml → sam_checkpoint: {ckpt_rel}")


def step_clone_repos(benchmark_dir: Path) -> None:
    print("\n[4/4] Cloning integrated model repos …")
    models_dir = benchmark_dir / "models"
    external_dir = benchmark_dir / "external_repos"

    repos = [
        (models_dir / "transunet_repo",    "https://github.com/Beckschen/TransUNet.git",             "TransUNet"),
        (models_dir / "swinunet_repo",     "https://github.com/HuCaoFighting/Swin-Unet.git",          "Swin-UNet"),
        (external_dir / "unext",           "https://github.com/jeya-maria-jose/UNeXt-pytorch.git",   "UNeXt"),
        (external_dir / "utnet",           "https://github.com/yhygao/UTNet.git",                     "UTNet"),
        (external_dir / "pidnet",          "https://github.com/XuJiacong/PIDNet.git",                 "PIDNet"),
        (external_dir / "efficientsam",    "https://github.com/yformer/EfficientSAM.git",             "EfficientSAM"),
        (external_dir / "vmunet",          "https://github.com/JCruan519/VM-UNet.git",                "VM-UNet"),
        (external_dir / "daeformer",       "https://github.com/xmindflow/DAEFormer.git",              "DAEFormer"),
    ]
    for dest, url, name in repos:
        clone_if_missing(dest, url, name)

    # TransUNet pins an old torch in its requirements.txt — skip it
    tu_req = models_dir / "transunet_repo" / "requirements.txt"
    if tu_req.is_file():
        print("  [info] TransUNet requirements.txt skipped (pins old torch; your install is fine)")


def step_extra_model_packages() -> None:
    """Install packages required by models that aren't in requirements.txt."""
    print("\n[extra] Installing extra model packages …")
    extra = {
        "dynamic_network_architectures": "nnunetv2",  # nnunetv2 installs this dep
        "transformers": "transformers>=4.33",
    }
    for import_name, pip_spec in extra.items():
        try:
            __import__(import_name)
            print(f"  [skip] {import_name} already installed")
        except ImportError:
            ok = run_pip(pip_spec)
            if not ok:
                print(f"  [warn] Failed to install {pip_spec} — dependent models will be skipped at runtime.")


def step_download_dataset(benchmark_dir: Path) -> None:
    print("\nDownloading RadGenome-ChestCT dataset from HuggingFace …")
    dataset_dir = benchmark_dir.parent / "radgenome_views_hf"
    if dataset_dir.is_dir():
        print(f"  [skip] dataset directory already exists: {dataset_dir}")
        return
    script = """\
from datasets import load_dataset
import shutil, json
from huggingface_hub import hf_hub_download
import pathlib

out = pathlib.Path('{out}')
ds = load_dataset('EvidenceAIResearch/radgenome-anatomy', name='default')
ds.save_to_disk(str(out))
p = hf_hub_download('EvidenceAIResearch/radgenome-anatomy',
                     'label_universe.json', repo_type='dataset')
shutil.copy(p, out / 'label_universe.json')
print('Done:', out)
""".format(out=dataset_dir)
    result = subprocess.run([sys.executable, "-c", script])
    if result.returncode != 0:
        print("  [error] dataset download failed — check your HuggingFace credentials / network")
    else:
        print(f"  Saved to {dataset_dir}")


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(
        description="One-stop setup for the RadGenome-ChestCT segmentation benchmark.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full setup (recommended):
  python benchmark/scripts/setup.py

  # Minimal packages only (no transformer extras), ViT-B checkpoint (375 MB):
  python benchmark/scripts/setup.py --minimal --sam vit_b

  # Skip repo cloning (if already done):
  python benchmark/scripts/setup.py --no-clone

  # Also download the HF dataset (~10 GB):
  python benchmark/scripts/setup.py --download-dataset
        """,
    )
    ap.add_argument(
        "--minimal",
        action="store_true",
        help="Install requirements-benchmark.txt instead of requirements.txt (skips transformers).",
    )
    ap.add_argument(
        "--sam",
        nargs="+",
        metavar="VARIANT",
        default=["vit_h"],
        choices=list(SAM_CHECKPOINTS),
        help="SAM checkpoint variant(s) to download. Default: vit_h (2.4 GB). "
             "Options: vit_h vit_l vit_b.",
    )
    ap.add_argument(
        "--no-sam",
        action="store_true",
        help="Skip SAM package install and checkpoint download.",
    )
    ap.add_argument(
        "--sam-hq",
        nargs="+",
        metavar="VARIANT",
        default=["vit_h"],
        choices=list(SAM_HQ_CHECKPOINTS),
        help="SAM-HQ checkpoint variant(s) to download. Default: vit_h (2.4 GB). "
             "Options: vit_h vit_l vit_b vit_tiny.",
    )
    ap.add_argument(
        "--no-sam-hq",
        action="store_true",
        help="Skip SAM-HQ checkpoint download.",
    )
    ap.add_argument(
        "--no-clone",
        action="store_true",
        help="Skip cloning model repos (TransUNet, Swin-UNet, UNeXt, UTNet, PIDNet).",
    )
    ap.add_argument(
        "--download-dataset",
        action="store_true",
        help="Also download the RadGenome-ChestCT dataset from HuggingFace (~10 GB).",
    )
    args = ap.parse_args()

    benchmark_dir = find_benchmark_dir()
    print(f"Benchmark directory: {benchmark_dir}")

    step_pip(benchmark_dir, minimal=args.minimal)
    step_extra_model_packages()

    if not args.no_sam:
        step_sam_package()
        step_sam_checkpoint(benchmark_dir, args.sam)
        if not args.no_sam_hq:
            step_sam_hq_checkpoint(benchmark_dir, args.sam_hq)
        else:
            print("  [SAM-HQ] skipped (--no-sam-hq)")
    else:
        print("\n[2/4] SAM install — skipped (--no-sam)")
        print("[3/4] SAM checkpoint — skipped (--no-sam)")

    if not args.no_clone:
        step_clone_repos(benchmark_dir)
    else:
        print("\n[4/4] Repo cloning — skipped (--no-clone)")

    if args.download_dataset:
        step_download_dataset(benchmark_dir)

    print("\n✓ Setup complete.")
    print("  Run a quick trial:  python run.py --config configs/unet.yaml \\")
    print("                          --dataset-dir ../radgenome_views_hf \\")
    print("                          --override train.epochs=1 train.max_train=100")
    return 0


if __name__ == "__main__":
    sys.exit(main())
