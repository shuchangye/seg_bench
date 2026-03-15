# RadGenome-ChestCT Segmentation Benchmark

A config-driven pipeline to train, evaluate, and compare 35+ segmentation models on the **RadGenome-ChestCT** anatomy dataset — 210 anatomy classes across PA and LL chest X-ray projections.

---

## Table of Contents

1. [Overview](#overview)
2. [Repository Layout](#repository-layout)
3. [Installation](#installation)
4. [Prepare the Dataset](#prepare-the-dataset)
5. [Train a Model](#train-a-model)
6. [Multi-GPU Training](#multi-gpu-training)
7. [Evaluate a Model](#evaluate-a-model)
8. [SAM Zero-Shot Evaluation](#sam-zero-shot-evaluation)
9. [Generate a Report](#generate-a-report)
10. [Config Reference](#config-reference)
11. [All Supported Models](#all-supported-models)
12. [Optional: Clone External Repos](#optional-clone-external-repos)
13. [Adding a New Model](#adding-a-new-model)
14. [Outputs](#outputs)
15. [Fair Comparison Notes](#fair-comparison-notes)

---

## Overview

| What | Detail |
|------|--------|
| Dataset | [EvidenceAIResearch/radgenome-anatomy](https://huggingface.co/datasets/EvidenceAIResearch/radgenome-anatomy) |
| Task | Multi-label binary segmentation — 210 anatomy classes per image |
| Views | PA (postero-anterior) and LL (lateral) chest X-rays |
| Input | `[3, H, W]` ImageNet-normalised RGB, default 256×256 |
| Target | `[210, H, W]` binary masks |
| Metrics | Dice, IoU, Precision, Recall, F1, Specificity (per class + macro/micro) |
| Configs | 35+ YAML configs in `configs/` |

---

## Repository Layout

```
benchmark/
├── run.py                  # train + evaluate one or all models
├── train_eval.py           # core training / evaluation loop
├── evaluate.py             # standalone eval (zero-shot SAM, fine-tuned checkpoints)
├── dataset.py              # PyTorch Dataset (loads from local HF save_to_disk)
├── metrics.py              # Dice, IoU per-class and macro/micro
├── report.py               # aggregate runs/ → CSV or HTML table
│
├── data/                   # optional HF-Hub streaming loader
│   ├── __init__.py
│   └── loader.py           # RadGenomeDataset — loads directly from HF Hub
│
├── metrics/                # extended metrics module
│   ├── __init__.py
│   └── segmentation.py     # SegmentationMetrics accumulator + Hausdorff / NSD
│
├── models/
│   ├── __init__.py
│   ├── base.py             # BaseSegmentor abstract class
│   ├── registry.py         # get_model() factory (SMP + SOTA)
│   ├── sota.py             # SegFormer, DPT, UPerNet, TransUNet, Swin-UNet,
│   │                       #   UNeXt, UTNet, PIDNet, Mask2Former, SAM
│   ├── sam.py              # SAMWrapper — oracle-point and AMG zero-shot
│   ├── mask2former.py      # Mask2FormerWrapper — fine-tunable via HF
│   ├── transunet_repo/     # cloned by scripts/clone_repos.py
│   └── swinunet_repo/      # cloned by scripts/clone_repos.py
│
├── configs/                # one YAML per model (35+)
│   ├── unet.yaml
│   ├── segformer_b0.yaml
│   ├── mask2former.yaml
│   ├── sam.yaml
│   └── ...
│
├── scripts/
│   ├── clone_repos.py      # clone TransUNet, Swin-UNet, UNeXt, UTNet, PIDNet
│   └── run_external.py     # write placeholder metrics for truly external models
│
├── external_repos/         # cloned by clone_repos.py
│   ├── unext/
│   ├── utnet/
│   └── pidnet/
│
├── runs/                   # outputs (created at runtime)
├── requirements.txt        # full dependency list
└── requirements-benchmark.txt  # minimal list
```

---

## Installation

### Prerequisites

- Python ≥ 3.9
- PyTorch ≥ 2.0 with CUDA (recommended) or CPU
- ~10 GB disk for the full dataset, ~2–20 GB for model checkpoints

### One-command setup (recommended)

`scripts/setup.py` handles everything: pip packages, SAM install, SAM checkpoint download, and model repo cloning.

```bash
cd RadGenome_ChestCT_full/benchmark

# Full setup — installs all packages + downloads SAM ViT-H checkpoint (2.4 GB)
python scripts/setup.py

# Lighter option — minimal packages + SAM ViT-B checkpoint (375 MB)
python scripts/setup.py --minimal --sam vit_b

# Skip SAM entirely (if you don't plan to evaluate SAM)
python scripts/setup.py --no-sam

# Skip repo cloning (if already done)
python scripts/setup.py --no-clone

# Also download the HF dataset (~10 GB)
python scripts/setup.py --download-dataset
```

What it installs:

| Step | What | Notes |
|------|------|-------|
| 1 | `requirements.txt` (or `requirements-benchmark.txt`) | torch, transformers, smp, albumentations, … |
| 2 | `segment-anything` | pip from GitHub |
| 3 | SAM checkpoint | `checkpoints/sam_vit_h_4b8939.pth` (or ViT-L/B) |
| 4 | TransUNet, Swin-UNet, UNeXt, UTNet, PIDNet | shallow clones into `models/` and `external_repos/` |

After setup, `configs/sam.yaml` is automatically updated to point to the downloaded checkpoint.

### Manual install (alternative)

```bash
pip install -r requirements.txt
pip install git+https://github.com/facebookresearch/segment-anything.git
python scripts/clone_repos.py --install-requirements
```

### GPU check

```python
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## Prepare the Dataset

The benchmark loads data from a **local copy** saved with HuggingFace `save_to_disk`.

### Step 1 — Download and save the dataset

```bash
python - <<'EOF'
from datasets import load_dataset
ds = load_dataset("EvidenceAIResearch/radgenome-anatomy", name="default")
ds.save_to_disk("../radgenome_views_hf")
print("Done:", ds)
EOF
```

This creates `../radgenome_views_hf/train/` and `../radgenome_views_hf/validation/`.

### Step 2 — Download label_universe.json

```bash
python - <<'EOF'
import shutil
from huggingface_hub import hf_hub_download
p = hf_hub_download(
    "EvidenceAIResearch/radgenome-anatomy",
    "label_universe.json",
    repo_type="dataset",
)
shutil.copy(p, "../radgenome_views_hf/label_universe.json")
print("Saved label_universe.json")
EOF
```

### Expected directory structure

```
../radgenome_views_hf/
├── train/
│   ├── dataset_info.json
│   ├── state.json
│   └── data-*.arrow
├── validation/
│   └── ...
└── label_universe.json        ← 210 anatomy class names in canonical order
```

### Verify

```bash
python - <<'EOF'
from datasets import load_from_disk
import json
ds = load_from_disk("../radgenome_views_hf")
labels = json.load(open("../radgenome_views_hf/label_universe.json"))
print(f"train: {len(ds['train'])} rows, validation: {len(ds['validation'])} rows")
print(f"classes: {len(labels)}")
print("columns:", ds["train"].column_names)
EOF
```

---

## Train a Model

All training is driven by YAML configs in `configs/`. Run scripts from inside `benchmark/`.

### Single model

```bash
cd RadGenome_ChestCT_full/benchmark

python run.py \
  --config configs/unet.yaml \
  --dataset-dir ../radgenome_views_hf \
  --output-dir runs
```

### All models at once (35+ configs)

```bash
python run.py \
  --config configs/ \
  --dataset-dir ../radgenome_views_hf \
  --output-dir runs
```

This iterates every `.yaml` in `configs/`. Models marked `external: true` (SETR, nnUNet, etc.) write placeholder `metrics.json` files — see [Optional: Clone External Repos](#optional-clone-external-repos).

### Trial run — override config values on the command line

Use `--override key=value` to change any config field without editing YAML. Values are YAML-parsed, so integers, floats, `null`, `true`, and `false` all work. Dotted paths resolve into nested blocks (`train.*`, `model.*`, etc.).

**One epoch, 100 train / 50 val samples — any single model:**

```bash
python run.py \
  --config configs/unet.yaml \
  --dataset-dir ../radgenome_views_hf \
  --output-dir runs/trial \
  --override train.epochs=1 train.max_train=100 train.max_val=50
```

**One epoch trial across ALL models at once:**

```bash
python run.py \
  --config configs/ \
  --dataset-dir ../radgenome_views_hf \
  --output-dir runs/trial \
  --override train.epochs=1 train.max_train=100 train.max_val=50
```

**Other useful overrides:**

```bash
# Smaller batch size if you get OOM
--override train.batch_size=4

# Smaller image size for faster iteration
--override train.image_size=[128,128]

# Change learning rate
--override train.lr=5.0e-4

# PA view only
--override train.view_type=PA

# Multiple overrides at once
--override train.epochs=3 train.batch_size=4 train.max_train=500 train.lr=1.0e-4
```

> **Tip:** `--override` values take priority over anything in the YAML file. Use it for quick experiments without creating new config files.

### Common model configs

| Config file | Model | Notes |
|-------------|-------|-------|
| `unet.yaml` | U-Net | ResNet34 encoder |
| `unetplusplus.yaml` | U-Net++ | ResNet34 encoder |
| `fpn.yaml` | FPN | ResNet34 encoder |
| `deeplabv3plus.yaml` | DeepLabV3+ | ResNet50 encoder |
| `pspnet.yaml` | PSPNet | ResNet34 encoder |
| `manet.yaml` | MAnet | ResNet34 encoder |
| `linknet.yaml` | Linknet | ResNet34 encoder |
| `segformer_b0.yaml` | SegFormer-B0 | pip: `transformers` |
| `dpt_hybrid.yaml` | DPT (ViT-Hybrid) | pip: `transformers` |
| `upernet_convnext_tiny.yaml` | UPerNet | pip: `transformers` |
| `transunet.yaml` | TransUNet | clone required (see below) |
| `swinunet.yaml` | Swin-UNet | clone required (see below) |
| `unext.yaml` | UNeXt | clone required (see below) |
| `utnet.yaml` | UTNet | clone required (see below) |
| `pidnet.yaml` | PIDNet | clone required (see below) |
| `mask2former.yaml` | Mask2Former | pip: `transformers>=4.34` |

---

## Multi-GPU Training

The benchmark supports multi-GPU training on a single node via PyTorch **DistributedDataParallel (DDP)**. No code changes are required — just launch with `torchrun` instead of `python`.

### Requirements

- PyTorch ≥ 2.0 (includes `torchrun`)
- Multiple CUDA GPUs on the same node

### Launch commands

```bash
# 2 GPUs
torchrun --nproc_per_node=2 run.py \
  --config configs/unet.yaml \
  --dataset-dir ../radgenome_views_hf

# 4 GPUs
torchrun --nproc_per_node=4 run.py \
  --config configs/unet.yaml \
  --dataset-dir ../radgenome_views_hf

# All configs, 4 GPUs
torchrun --nproc_per_node=4 run.py \
  --config configs/ \
  --dataset-dir ../radgenome_views_hf

# With overrides (same syntax as single-GPU)
torchrun --nproc_per_node=4 run.py \
  --config configs/deeplabv3plus.yaml \
  --dataset-dir ../radgenome_views_hf \
  --override train.batch_size=32 train.epochs=50
```

> **Tip:** `batch_size` in the config is the **per-GPU** batch size. With 4 GPUs and `batch_size: 8` the effective global batch size is 32. You may want to scale the learning rate linearly (e.g. `lr = base_lr × world_size`).

### How it works

| Aspect | Behaviour |
|--------|-----------|
| Data splitting | `DistributedSampler` divides train and val sets evenly across GPUs |
| Loss logging | All-reduced across ranks — `train_log.csv` shows the true average |
| Val metrics | All-reduced across ranks — accurate global Dice/IoU |
| Per-case results | Gathered from all ranks, deduplicated, sorted by sample index |
| Checkpoints / logs | Written by **rank 0 only** — no duplicate files |
| Model saving | `model.module.state_dict()` — checkpoints load identically on any number of GPUs |
| `world_size` | Recorded in `metrics.json` for reference |

### Loading a multi-GPU checkpoint on single GPU

Checkpoints save `model.module.state_dict()` (the raw weights without the DDP wrapper), so they load normally:

```python
import torch
ckpt = torch.load("runs/unet/checkpoint_best.pt", map_location="cpu")
model.load_state_dict(ckpt["model_state_dict"])
```

### Verify GPU visibility

```bash
python -c "import torch; print(torch.cuda.device_count(), 'GPUs available')"
```

---

## Evaluate a Model

Use `evaluate.py` to run evaluation independently from training (supports both fine-tuned checkpoints and zero-shot models).

### Evaluate a trained checkpoint

```bash
python evaluate.py \
  --config configs/segformer_b0.yaml \
  --checkpoint runs/segformer_b0/checkpoint_best.pt \
  --dataset-dir ../radgenome_views_hf \
  --output-dir runs/segformer_b0
```

### Options

| Argument | Default | Description |
|----------|---------|-------------|
| `--config` | required | Path to YAML config |
| `--dataset-dir` | required | Path to `save_to_disk` directory |
| `--checkpoint` | `""` | `.pt` file to load (skip for zero-shot) |
| `--output-dir` | `runs/eval` | Where to write `eval_metrics.json` |
| `--split` | `validation` | `train` or `validation` |
| `--batch-size` | `4` | Evaluation batch size |
| `--max-samples` | `None` | Cap validation samples for quick eval |
| `--num-workers` | `0` | DataLoader workers |
| `--sam-checkpoint` | `""` | SAM `.pth` checkpoint path |
| `--sam-mode` | `oracle_point` | SAM inference mode: `oracle_point` or `amg` |

### Output

`eval_metrics.json` contains:
- `val_dice_macro`, `val_iou_macro`
- `seg_metrics_summary` — macro/micro Dice, IoU, Precision, Recall, F1
- `per_class` — per-anatomy-class Dice, IoU, F1, etc. (210 rows)

---

## SAM Zero-Shot Evaluation

SAM (Segment Anything Model) runs without any fine-tuning.

### Download SAM checkpoint

The easiest way is via `scripts/setup.py` (run once during installation):

```bash
python scripts/setup.py --sam vit_h   # 2.4 GB, best quality
python scripts/setup.py --sam vit_b   # 375 MB, fastest
```

Or download manually:

```bash
# ViT-H (best quality, 2.4 GB)
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth -P checkpoints/

# ViT-L (1.2 GB)
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth -P checkpoints/

# ViT-B (fastest, 375 MB)
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth -P checkpoints/
```

### Install segment-anything

Handled automatically by `scripts/setup.py`. To install manually:

```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
```

### Oracle-point mode (upper-bound zero-shot)

Issues one point prompt per anatomy class at the GT centroid. Measures how well SAM localises anatomy when told where to look.

```bash
python evaluate.py \
  --config configs/sam.yaml \
  --sam-checkpoint ./sam_vit_h_4b8939.pth \
  --sam-mode oracle_point \
  --dataset-dir ../radgenome_views_hf \
  --output-dir runs/sam_oracle \
  --max-samples 200
```

### AMG mode (fully automatic, no labels used)

Generates all masks automatically, then assigns each mask to the GT class whose centroid falls inside it. No class labels are used during mask generation.

```bash
python evaluate.py \
  --config configs/sam.yaml \
  --sam-checkpoint ./sam_vit_h_4b8939.pth \
  --sam-mode amg \
  --dataset-dir ../radgenome_views_hf \
  --output-dir runs/sam_amg \
  --max-samples 200
```

### Use a smaller SAM model (ViT-B for speed)

Edit `configs/sam.yaml`:
```yaml
model:
  name: sam
  encoder: vit_b    # vit_h | vit_l | vit_b
```

---

## Generate a Report

After running one or more configs, aggregate results into a single report:

```bash
# HTML report (open in browser)
python report.py --runs-dir runs --output report.html

# CSV for spreadsheets
python report.py --runs-dir runs --output report.csv
```

`report.py` scans every `runs/<name>/metrics.json` and produces a table of model name, encoder, best validation Dice, and best validation IoU. External models appear with `-` in metric columns until you fill in their results.

For detailed per-class breakdowns (210 classes), open `runs/<name>/eval_metrics.json` (written by `evaluate.py`).

---

## Config Reference

Each YAML file in `configs/` has the following structure:

```yaml
seed: 42

model:
  name: unet           # model name — see full list below
  encoder: resnet34    # backbone / variant (model-specific)

train:
  batch_size: 8
  epochs: 10
  lr: 1.0e-3
  image_size: [256, 256]   # spatial resolution for all images and masks
  view_type: null           # "PA", "LL", or null (use both views)
  max_train: null           # cap training samples (null = use all)
  max_val: null             # cap validation samples (null = use all)
  num_workers: 4
```

### `model.name` reference

| Name | Source | `encoder` values |
|------|--------|-----------------|
| `unet` | segmentation-models-pytorch | any SMP encoder |
| `unetplusplus` | segmentation-models-pytorch | any SMP encoder |
| `fpn` | segmentation-models-pytorch | any SMP encoder |
| `pan` | segmentation-models-pytorch | any SMP encoder |
| `linknet` | segmentation-models-pytorch | any SMP encoder |
| `manet` | segmentation-models-pytorch | any SMP encoder |
| `deeplabv3` | segmentation-models-pytorch | any SMP encoder |
| `deeplabv3plus` | segmentation-models-pytorch | any SMP encoder |
| `pspnet` | segmentation-models-pytorch | any SMP encoder |
| `segformer` | HF transformers | `b0` `b1` `b2` `b3` `b4` `b5` |
| `dpt` | HF transformers | `hybrid` `large` |
| `upernet` | HF transformers | `convnext-tiny` `convnext-base` `swin-tiny` `swin-base` |
| `transunet` | local clone | `default` |
| `swinunet` | local clone | `default` |
| `unext` | local clone | `default` `s` |
| `utnet` | local clone | integer (base_chan, e.g. `32`) |
| `pidnet` | local clone | `s` `m` `l` |
| `mask2former` | HF transformers | `tiny` `small` `base` `large` |
| `sam` | segment-anything | `vit_h` `vit_l` `vit_b` |

**Common SMP encoders:** `resnet34` (default), `resnet50`, `efficientnet-b3`, `mobilenet_v2`.

List all available SMP encoders:
```bash
python -c "import segmentation_models_pytorch as smp; print(smp.encoders.get_encoder_names())"
```

---

## All Supported Models

### In-benchmark (train + eval via `run.py` / `evaluate.py`)

| # | Model | Venue | Year | Config |
|---|-------|-------|------|--------|
| 1 | U-Net | MICCAI | 2015 | `unet.yaml` |
| 2 | U-Net++ | TMI | 2020 | `unetplusplus.yaml` |
| 3 | FPN | CVPR | 2017 | `fpn.yaml` |
| 4 | DeepLabV3+ | ECCV | 2018 | `deeplabv3plus.yaml` |
| 5 | PSPNet | CVPR | 2017 | `pspnet.yaml` |
| 6 | MAnet | Front. Neuroinfo. | 2020 | `manet.yaml` |
| 7 | Linknet | ZISC | 2017 | `linknet.yaml` |
| 8 | PAN | arXiv | 2018 | `pan.yaml` |
| 9 | SegFormer | NeurIPS | 2021 | `segformer_b0.yaml` |
| 10 | DPT | ICCV | 2021 | `dpt_hybrid.yaml` |
| 11 | UPerNet | ECCV | 2018 | `upernet_convnext_tiny.yaml` |
| 12 | TransUNet | MICCAI | 2021 | `transunet.yaml` |
| 13 | Swin-UNet | ECCVW | 2022 | `swinunet.yaml` |
| 14 | UNeXt | MICCAI | 2022 | `unext.yaml` |
| 15 | UTNet | MICCAI | 2021 | `utnet.yaml` |
| 16 | PIDNet | CVPR | 2023 | `pidnet.yaml` |
| 17 | Mask2Former | CVPR | 2022 | `mask2former.yaml` |
| 18 | SAM (zero-shot) | ICCV | 2023 | `sam.yaml` |

### External (placeholder; run from official repo)

| # | Model | Venue | Year | Official Repo |
|---|-------|-------|------|---------------|
| 19 | SETR | CVPR | 2021 | [rawmean/SETR](https://github.com/rawmean/SETR) |
| 20 | Segmenter | ICCV | 2021 | [rstrudel/segmenter](https://github.com/rstrudel/segmenter) |
| 21 | MaskFormer | NeurIPS | 2021 | [facebookresearch/MaskFormer](https://github.com/facebookresearch/MaskFormer) |
| 22 | K-Net | NeurIPS | 2021 | [ZwwWayne/K-Net](https://github.com/ZwwWayne/K-Net) |
| 23 | nnUNet | Nature Methods | 2021 | [MIC-DKFZ/nnUNet](https://github.com/MIC-DKFZ/nnUNet) |
| 24 | OneFormer | CVPR | 2023 | [SHI-Labs/OneFormer](https://github.com/SHI-Labs/OneFormer) |
| 25 | SAM 2 | arXiv | 2024 | [facebookresearch/sam2](https://github.com/facebookresearch/sam2) |
| 26 | MedNeXt | MIDL | 2023 | [MIC-DKFZ/mednext](https://github.com/MIC-DKFZ/mednext) |
| 27 | TopFormer | CVPR | 2022 | [hustvl/TopFormer](https://github.com/hustvl/TopFormer) |
| 28 | SeaFormer | ICLR | 2023 | [fudan-zvg/SeaFormer](https://github.com/fudan-zvg/SeaFormer) |
| 29 | Twins | NeurIPS | 2021 | [LvanAI/Twins](https://github.com/LvanAI/Twins) |
| 30 | Lawin | arXiv | 2022 | [mikehaku/lawin_train_master](https://github.com/mikehaku/lawin_train_master) |
| 31 | HRNet+OCR | ECCV | 2020 | [HRNet/HRNet-Semantic-Segmentation](https://github.com/HRNet/HRNet-Semantic-Segmentation) |
| 32 | MedSAM | Nature Commun. | 2024 | [bowang-lab/MedSAM](https://github.com/bowang-lab/MedSAM) |
| 33 | MedSAM2 | arXiv | 2024 | [SuperMedIntel/Medical-SAM2](https://github.com/SuperMedIntel/Medical-SAM2) |
| 34 | BiSeNet | ECCV | 2018 | [KudoKhang/BiSeNet](https://github.com/KudoKhang/BiSeNet) |
| 35 | PointRend | CVPR | 2020 | [facebookresearch/detectron2](https://github.com/facebookresearch/detectron2) |
| 36 | nnSAM | arXiv | 2024 | [Kent0n-Li/nnSAM_v0](https://github.com/Kent0n-Li/nnSAM_v0) |
| 37 | DANet | CVPR | 2019 | [open-mmlab/mmsegmentation](https://github.com/open-mmlab/mmsegmentation) |
| 38 | EMANet | CVPR | 2019 | [open-mmlab/mmsegmentation](https://github.com/open-mmlab/mmsegmentation) |
| 39 | Gated-SCNN | ICCV | 2019 | [nvidia/nvidia-semantic-segmentation](https://github.com/nvidia/nvidia-semantic-segmentation) |

For external models, `run.py --config configs/` writes a placeholder `runs/<name>/metrics.json` (with `best_val_dice: null`) so they appear in the report. To fill in real numbers, run each model from its official repo and update `runs/<name>/metrics.json`.

---

## Optional: Clone External Repos

### TransUNet, Swin-UNet, UNeXt, UTNet, PIDNet

These models are directly integrated into `run.py` but their source code is not bundled. Clone from the **project root**:

```bash
python benchmark/scripts/clone_repos.py --install-requirements
```

This clones:

| Repo | Destination |
|------|-------------|
| [Beckschen/TransUNet](https://github.com/Beckschen/TransUNet) | `benchmark/models/transunet_repo/` |
| [HuCaoFighting/Swin-Unet](https://github.com/HuCaoFighting/Swin-Unet) | `benchmark/models/swinunet_repo/` |
| [jeya-maria-jose/UNeXt-pytorch](https://github.com/jeya-maria-jose/UNeXt-pytorch) | `benchmark/external_repos/unext/` |
| [yhygao/UTNet](https://github.com/yhygao/UTNet) | `benchmark/external_repos/utnet/` |
| [XuJiacong/PIDNet](https://github.com/XuJiacong/PIDNet) | `benchmark/external_repos/pidnet/` |

> **Note:** TransUNet pins an old PyTorch in its `requirements.txt`. If `pip install` fails, simply delete its `requirements.txt` and proceed — your existing torch installation will work.

### Clone all external SOTA repos

```bash
python benchmark/scripts/clone_repos.py --all
```

Clones all remaining external repos into `benchmark/external_repos/`.

### Environment variable overrides

If you have repos at custom locations:

```bash
export TRANSUNET_PATH=/path/to/TransUNet
export SWINUNET_PATH=/path/to/Swin-Unet
export UNEXT_PATH=/path/to/UNeXt-pytorch
export UTNET_PATH=/path/to/UTNet
export PIDNET_PATH=/path/to/PIDNet
```

---

## Adding a New Model

### 1. Add a YAML config

Copy `configs/unet.yaml` and change `model.name`:

```yaml
# configs/mymodel.yaml
seed: 42
model:
  name: mymodel
  encoder: resnet34
train:
  batch_size: 8
  epochs: 10
  lr: 1.0e-3
  image_size: [256, 256]
```

### 2. Implement the wrapper

Subclass `BaseSegmentor` — the only requirement is that `forward()` returns `[N, C, H, W]` logits:

```python
# models/mymodel.py
import torch
from .base import BaseSegmentor

class MyModelWrapper(BaseSegmentor):
    def __init__(self, num_classes: int):
        super().__init__()
        self.net = ...   # your model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : [N, 3, H, W]  ImageNet-normalised
        # out: [N, num_classes, H, W]  raw logits
        return self.net(x)
```

### 3. Register in the factory

Add a branch in `models/sota.py` inside `get_sota_model()`:

```python
if name_lower == "mymodel":
    from .mymodel import MyModelWrapper
    return MyModelWrapper(num_classes=num_classes)
```

### 4. Run it

```bash
python run.py \
  --config configs/mymodel.yaml \
  --dataset-dir ../radgenome_views_hf
```

---

## Outputs

### From `run.py` (training)

Written to `runs/<config_stem>/`:

| File | Contents |
|------|----------|
| `config.yaml` | Resolved config snapshot (for reproducibility) |
| `checkpoint_best.pt` | Model weights at best validation Dice |
| `checkpoint_last.pt` | Model weights from the most recent epoch (allows resumption) |
| `train_log.csv` | Per-step: `step, epoch, train_loss` |
| `val_log.csv` | Per-epoch: `step, epoch, val_dice, val_iou` |
| `training_curve.png` | Loss and val Dice/IoU curves (x-axis = global step) |
| `metrics.json` | Best scores, full history, per-case Dice/IoU, config |

### From `evaluate.py` (evaluation)

Written to `--output-dir`:

| File | Contents |
|------|----------|
| `eval_metrics.json` | Macro/micro Dice & IoU, full per-class table (210 rows) |

### From `report.py`

| File | Contents |
|------|----------|
| `report.html` | Sortable HTML table — one row per run |
| `report.csv` | Same data as CSV |

### Example `metrics.json`

```json
{
  "best_val_dice": 0.6234,
  "best_val_iou":  0.5178,
  "total_steps":   4500,
  "world_size":    1,
  "train_loss": [0.42, 0.31, 0.27],
  "val_dice":   [0.54, 0.60, 0.62],
  "val_iou":    [0.43, 0.49, 0.51],
  "val_steps":  [1500, 3000, 4500],
  "per_case": [
    {"sample_idx": 0, "dice_macro": 0.71, "iou_macro": 0.60,
     "dice_per_class": [0.92, null, 0.65, ...], "iou_per_class": [0.85, null, 0.52, ...]},
    ...
  ],
  "config": { "model": {"name": "unet", "encoder": "resnet34"}, "train": {...} }
}
```

### Example `eval_metrics.json` (partial)

```json
{
  "val_dice_macro": 0.6234,
  "val_iou_macro":  0.5178,
  "seg_metrics_summary": {
    "n_samples": 1304,
    "macro_dice": 0.6234,  "micro_dice": 0.6891,
    "macro_iou":  0.5178,  "macro_precision": 0.7012,
    "macro_recall": 0.5943, "macro_f1": 0.6430
  },
  "per_class": [
    {"label": "right lung",  "dice": 0.92, "iou": 0.86, "f1": 0.92, "precision": 0.93, "recall": 0.91},
    {"label": "left lung",   "dice": 0.91, "iou": 0.84, "f1": 0.91, ...},
    ...
  ]
}
```

---

## Fair Comparison Notes

The default configs use **per-model hyperparameters** (transformers get smaller batch size and lower LR) to reflect each model's recommended setup and avoid OOM. This is appropriate for reporting *best achievable performance* per model.

For a **strictly fair comparison** (identical compute budget so differences reflect architecture only):

- Use the same `batch_size`, `epochs`, `lr`, and `image_size` in every config.
- Suggested shared values: `batch_size: 8`, `epochs: 10`, `lr: 1.0e-3`, `image_size: [256, 256]`.
- If transformers OOM at `batch_size: 8`, use `batch_size: 4` + `lr: 5.0e-4` globally.

To override hyperparameters for a single run without editing the YAML, use `--override` (see [Trial run](#trial-run--override-config-values-on-the-command-line) above):

```bash
python run.py \
  --config configs/ \
  --dataset-dir ../radgenome_views_hf \
  --override train.batch_size=8 train.epochs=10 train.lr=1.0e-3 train.image_size=[256,256]
```
