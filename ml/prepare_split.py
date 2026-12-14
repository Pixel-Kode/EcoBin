"""
Create deterministic stratified 70/15/15 train/val/test splits and class weights.

Saves:
  - data/splits/train.csv
  - data/splits/val.csv
  - data/splits/test.csv
  - data/splits/split_summary.json (counts + inverse-frequency class weights)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.common.preprocess import CLASSES

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def collect_samples(raw_dir: Path) -> Tuple[List[str], List[int]]:
    """Scan data/raw/<class>/ and return sorted relative paths + integer labels."""
    paths: List[str] = []
    labels: List[int] = []
    for label_idx, cls_name in enumerate(CLASSES):
        cls_dir = raw_dir / cls_name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {cls_dir}")
        files = sorted(
            p
            for p in cls_dir.iterdir()
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in IMAGE_EXTS
        )
        for p in files:
            paths.append(p.relative_to(REPO_ROOT).as_posix())
            labels.append(label_idx)
    return paths, labels


def save_split_csv(
    out_path: Path,
    rel_paths: List[str],
    labels: List[int],
) -> None:
    """Write a CSV manifest with columns: path, label_idx, class_name."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label_idx", "class_name"])
        for rel_path, idx in zip(rel_paths, labels):
            writer.writerow([rel_path, idx, CLASSES[idx]])


def main() -> None:
    parser = argparse.ArgumentParser(description="Create stratified 70/15/15 splits.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splits.")
    args = parser.parse_args()

    raw_dir = REPO_ROOT / "data" / "raw"
    splits_dir = REPO_ROOT / "data" / "splits"

    paths, labels = collect_samples(raw_dir)
    if not paths:
        raise RuntimeError(f"No images found under {raw_dir}. Run download_data.py first.")

    # Step 1: 70% train vs 30% temp (stratified).
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths,
        labels,
        test_size=0.30,
        random_state=args.seed,
        stratify=labels,
    )

    # Step 2: Split the 30% temp evenly into 15% val and 15% test (stratified).
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=0.50,
        random_state=args.seed,
        stratify=temp_labels,
    )

    # Verify zero overlap across splits.
    assert set(train_paths).isdisjoint(val_paths)
    assert set(train_paths).isdisjoint(test_paths)
    assert set(val_paths).isdisjoint(test_paths)

    save_split_csv(splits_dir / "train.csv", train_paths, train_labels)
    save_split_csv(splits_dir / "val.csv", val_paths, val_labels)
    save_split_csv(splits_dir / "test.csv", test_paths, test_labels)

    # Compute balanced class weights on the training split only to address imbalance
    # (especially the small 137-image 'trash' class).
    unique_classes = np.arange(len(CLASSES))
    weights_arr = compute_class_weight(
        class_weight="balanced",
        classes=unique_classes,
        y=np.asarray(train_labels),
    )
    class_weights: Dict[str, float] = {
        str(idx): round(float(w), 6) for idx, w in zip(unique_classes, weights_arr)
    }

    def count_by_class(lbls: List[int]) -> Dict[str, int]:
        return {CLASSES[i]: int(lbls.count(i)) for i in range(len(CLASSES))}

    summary = {
        "seed": args.seed,
        "total_images": len(paths),
        "splits": {
            "train": {"count": len(train_paths), "per_class": count_by_class(train_labels)},
            "val": {"count": len(val_paths), "per_class": count_by_class(val_labels)},
            "test": {"count": len(test_paths), "per_class": count_by_class(test_labels)},
        },
        "class_weights_by_idx": class_weights,
        "class_weights_by_name": {
            CLASSES[int(k)]: v for k, v in class_weights.items()
        },
    }

    with (splits_dir / "split_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved splits to {splits_dir} (seed={args.seed}):")
    print(f"  train: {len(train_paths)} | val: {len(val_paths)} | test: {len(test_paths)}")
    print("  Class weights (train):", summary["class_weights_by_name"])


if __name__ == "__main__":
    main()
