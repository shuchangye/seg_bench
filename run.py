#!/usr/bin/env python3
"""
Run benchmark: train and evaluate one or all segmentation configs.
Configs with external: true run scripts/run_external.py (placeholder or external repo).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

from train_eval import run as train_eval_run


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_external(run_name: str, dataset_dir: Path, out_dir: Path, config: dict, scripts_dir: Path) -> None:
    """Run external model script (writes placeholder metrics or runs repo)."""
    script = scripts_dir / "run_external.py"
    if not script.is_file():
        raise SystemExit(f"External script not found: {script}")
    config_file = script.parent.parent / "configs" / f"{run_name}.yaml"
    cmd = [
        sys.executable,
        str(script),
        "--run-name", run_name,
        "--dataset-dir", str(dataset_dir),
        "--output-dir", str(out_dir),
        "--config", str(config_file),
    ]
    subprocess.run(cmd, check=True)


def apply_overrides(config: dict, overrides: list[str]) -> dict:
    """
    Apply key=value overrides to config dict.
    Supports dotted paths into train/model blocks, e.g.:
      train.epochs=1  train.batch_size=4  train.max_train=200
    Values are YAML-parsed so integers, floats, null, true/false all work.
    """
    import copy
    config = copy.deepcopy(config)
    for item in overrides:
        if "=" not in item:
            raise SystemExit(f"--override '{item}' must be key=value")
        key, _, val_str = item.partition("=")
        parsed_val = yaml.safe_load(val_str)
        parts = key.split(".")
        target = config
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = parsed_val
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run segmentation benchmark(s).")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/unet.yaml",
        help="Path to a single YAML config or a directory of configs (run all).",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default="../radgenome_views_hf",
        help="Path to HF dataset (with train/, validation/, label_universe.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="runs",
        help="Directory to write run outputs (one subdir per config).",
    )
    parser.add_argument(
        "--override",
        nargs="+",
        metavar="KEY=VALUE",
        default=[],
        help=(
            "Override config values, e.g.: "
            "--override train.epochs=1 train.max_train=200 train.batch_size=4"
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip any run whose output directory already contains metrics.json.",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if config_path.is_dir():
        config_files = sorted(config_path.glob("*.yaml"))
        if not config_files:
            raise SystemExit(f"No .yaml configs in {config_path}")
    else:
        config_files = [config_path]

    dataset_dir = Path(args.dataset_dir)
    if not dataset_dir.is_dir():
        raise SystemExit(f"Dataset dir not found: {dataset_dir}")

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    benchmark_dir = Path(__file__).resolve().parent
    scripts_dir = benchmark_dir / "scripts"

    failed: list[tuple[str, str]] = []
    for cf in config_files:
        config = load_config(cf)
        if args.override:
            config = apply_overrides(config, args.override)
        run_name = cf.stem
        out_dir = output_root / run_name
        print(f"\n--- Run: {run_name} ---")
        if args.resume and (out_dir / "metrics.json").is_file():
            print(f"  [skip] already done ({out_dir}/metrics.json exists)")
            continue
        try:
            if config.get("external") is True:
                run_external(run_name, dataset_dir, out_dir, config, scripts_dir)
            else:
                train_eval_run(dataset_dir, out_dir, config)
            print(f"Saved to {out_dir}")
        except (ImportError, ModuleNotFoundError) as exc:
            msg = str(exc).splitlines()[0]
            print(f"  [skip] {run_name}: missing dependency — {msg}")
            failed.append((run_name, f"missing dependency: {msg}"))
        except Exception as exc:
            print(f"  [error] {run_name}: {exc}")
            failed.append((run_name, str(exc)))

    if failed:
        print(f"\n{'─'*60}")
        print(f"  {len(failed)} run(s) failed or were skipped:")
        for name, reason in failed:
            print(f"    {name}: {reason}")
        print(f"{'─'*60}")


if __name__ == "__main__":
    main()
