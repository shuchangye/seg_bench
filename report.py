#!/usr/bin/env python3
"""
Aggregate benchmark results from runs/ and produce a report (CSV + optional HTML).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate benchmark results.")
    parser.add_argument(
        "--runs-dir",
        type=str,
        default="runs",
        help="Directory containing run subdirs with metrics.json.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="report.csv",
        help="Output path (e.g. report.csv or report.html).",
    )
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    if not runs_dir.is_dir():
        raise SystemExit(f"Runs dir not found: {runs_dir}")

    rows = []
    for sub in sorted(runs_dir.iterdir()):
        if not sub.is_dir():
            continue
        metrics_file = sub / "metrics.json"
        if not metrics_file.is_file():
            continue
        with open(metrics_file, encoding="utf-8") as f:
            data = json.load(f)
        model_name = data.get("config", {}).get("model", {}).get("name", "?")
        encoder = data.get("config", {}).get("model", {}).get("encoder", "?")
        rows.append({
            "run": sub.name,
            "model": model_name,
            "encoder": encoder,
            "best_val_dice": data.get("best_val_dice"),
            "best_val_iou": data.get("best_val_iou", data.get("best_val_dice")),
        })

    if not rows:
        print("No metrics.json found in run subdirs.")
        return

    out = Path(args.output)
    if out.suffix.lower() == ".csv":
        import csv
        csv_rows = [
            {**r, "best_val_dice": r.get("best_val_dice") if r.get("best_val_dice") is not None else "", "best_val_iou": r.get("best_val_iou") if r.get("best_val_iou") is not None else ""}
            for r in rows
        ]
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["run", "model", "encoder", "best_val_dice", "best_val_iou"])
            w.writeheader()
            w.writerows(csv_rows)
        print(f"Wrote {out}")
    elif out.suffix.lower() in (".html", ".htm"):
        lines = [
            "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Benchmark Report</title></head><body>",
            "<h1>Segmentation Benchmark Results</h1>",
            "<table border='1'><thead><tr><th>Run</th><th>Model</th><th>Encoder</th><th>Best Val Dice</th><th>Best Val IoU</th></tr></thead><tbody>",
        ]
        for r in rows:
            d = r.get("best_val_dice")
            i = r.get("best_val_iou")
            d_str = f"{d:.4f}" if d is not None else "-"
            i_str = f"{i:.4f}" if i is not None else "-"
            lines.append(
                f"<tr><td>{r['run']}</td><td>{r['model']}</td><td>{r['encoder']}</td>"
                f"<td>{d_str}</td><td>{i_str}</td></tr>"
            )
        lines.append("</tbody></table></body></html>")
        out.write_text("\n".join(lines), encoding="utf-8")
        print(f"Wrote {out}")
    else:
        # default: print table
        for r in rows:
            print(r)


if __name__ == "__main__":
    main()
