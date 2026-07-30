"""Carve a stratified validation split out of the training videos only.

Usage:
    python scripts/make_val_split.py --config configs/config.yaml --val-ratio 0.2

Writes ``data/splits/{train,val,test}_manifest.csv`` (video_path,label) so
every later experiment (hyperparameter search, ablations, ...) can be
reproduced against the exact same split. The *test* manifest is a 1:1 copy
of the original test/val folder scan - it must never be touched again until
the final reported numbers are produced (see docs/EXPERIMENTS_RUNBOOK.md).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from src.config import load_config
from src.data.dataset import DatasetScanner, split_train_val


def write_manifest(path: Path, items: list[tuple[Path, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["video_path", "label"])
        for video_path, label in items:
            writer.writerow([str(video_path), label])


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a train/val/test split manifest")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="data/splits")
    args = parser.parse_args()

    cfg = load_config(args.config)
    scanner = DatasetScanner(cfg.dataset["train_dir"], cfg.dataset["test_dir"])
    scans = scanner.scan()

    train_items, val_items = split_train_val(scans["train"], val_ratio=args.val_ratio, seed=args.seed)
    test_items = scans["test"]

    output_dir = Path(args.output_dir)
    write_manifest(output_dir / "train_manifest.csv", train_items)
    write_manifest(output_dir / "val_manifest.csv", val_items)
    write_manifest(output_dir / "test_manifest.csv", test_items)

    def count_by_label(items: list[tuple[Path, str]]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for _, label in items:
            counts[label] = counts.get(label, 0) + 1
        return counts

    print(f"train: {len(train_items)} videos {count_by_label(train_items)}")
    print(f"val:   {len(val_items)} videos {count_by_label(val_items)}")
    print(f"test:  {len(test_items)} videos {count_by_label(test_items)}")
    print(f"Manifests written to {output_dir}/")
    print("IMPORTANT: from now on, only touch the test manifest once, at the very end.")


if __name__ == "__main__":
    main()
