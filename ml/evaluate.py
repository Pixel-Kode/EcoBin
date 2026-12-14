"""
Evaluate all exported int8 TFLite models on:
  1. Validation set (to tune the confidence threshold for low contamination),
  2. Held-out TrashNet test set (accuracy, macro-F1, per-class P/R, bin accuracy,
     false-accept rate, confusion matrix, and threshold sweep figure), and
  3. data/own_photos/ ("real-world test"), if user photos are present.

Writes the single source of truth metrics to reports/results.json and updates
models/model_config.json and models/bins.json with the tuned default threshold.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.common.decision import (
    build_class_to_bin_map,
    load_bins_config,
    normalized_entropy,
)
from ml.common.preprocess import CLASSES, preprocess_path
from ml.common.tflite_runner import TFLiteClassifier

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
THRESHOLDS = [round(0.30 + 0.05 * i, 2) for i in range(13)]  # 0.30 .. 0.90


def load_csv_split(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load split images using the shared ml/common/preprocess.py module."""
    imgs: List[np.ndarray] = []
    labels: List[int] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            imgs.append(preprocess_path(REPO_ROOT / row["path"]))
            labels.append(int(row["label_idx"]))
    return np.stack(imgs, axis=0).astype(np.float32), np.asarray(labels, dtype=np.int32)


def load_own_photos(own_dir: Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict[str, int]]:
    """Load user-supplied photos from data/own_photos/<class>/ if any exist."""
    imgs: List[np.ndarray] = []
    labels: List[int] = []
    counts: Dict[str, int] = {cls_name: 0 for cls_name in CLASSES}

    for idx, cls_name in enumerate(CLASSES):
        cls_dir = own_dir / cls_name
        if not cls_dir.is_dir():
            continue
        files = sorted(
            p
            for p in cls_dir.iterdir()
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in IMAGE_EXTS
        )
        counts[cls_name] = len(files)
        for p in files:
            imgs.append(preprocess_path(p))
            labels.append(idx)

    if not imgs:
        return None, None, counts
    return np.stack(imgs, axis=0).astype(np.float32), np.asarray(labels, dtype=np.int32), counts


def compute_threshold_sweep(
    probs: np.ndarray,
    y_true: np.ndarray,
    bins_cfg: Dict[str, Any],
) -> List[Dict[str, float]]:
    """Compute coverage, bin-level accuracy, and false-accept rate across thresholds."""
    class_to_bin = build_class_to_bin_map(bins_cfg["bins"])
    max_entropy = float(bins_cfg.get("max_entropy_ratio", 0.85))
    true_bins = [class_to_bin[CLASSES[int(i)]] for i in y_true]

    top_idx = np.argmax(probs, axis=1)
    top_conf = np.max(probs, axis=1)
    entropies = np.asarray([normalized_entropy(row) for row in probs])

    rows: List[Dict[str, float]] = []
    n = len(y_true)
    for t in THRESHOLDS:
        decided_mask = (top_conf >= t) & (entropies <= max_entropy)
        decided_count = int(np.sum(decided_mask))
        coverage = decided_count / n if n > 0 else 0.0

        correct_bin_count = 0
        false_accept_count = 0
        for i in range(n):
            if not decided_mask[i]:
                continue
            pred_bin = class_to_bin[CLASSES[int(top_idx[i])]]
            if pred_bin == true_bins[i]:
                correct_bin_count += 1
            else:
                false_accept_count += 1

        bin_acc_decided = (
            correct_bin_count / decided_count if decided_count > 0 else 0.0
        )
        false_accept_rate_all = false_accept_count / n if n > 0 else 0.0
        false_accept_rate_decided = (
            false_accept_count / decided_count if decided_count > 0 else 0.0
        )

        rows.append(
            {
                "threshold": t,
                "coverage": round(float(coverage), 4),
                "decided_count": decided_count,
                "bin_accuracy_on_decided": round(float(bin_acc_decided), 4),
                "false_accept_rate": round(float(false_accept_rate_all), 4),
                "false_accept_rate_on_decided": round(float(false_accept_rate_decided), 4),
            }
        )
    return rows


def tune_threshold_on_val(val_sweep: List[Dict[str, float]]) -> float:
    """Pick threshold on validation set preferring low contamination (false accepts <= 5%)."""
    eligible = [
        r for r in val_sweep if r["false_accept_rate"] <= 0.05 and r["coverage"] >= 0.50
    ]
    if eligible:
        # Pick the lowest threshold (highest coverage) meeting <= 5% contamination.
        best = sorted(eligible, key=lambda r: (-r["coverage"], r["threshold"]))[0]
        return float(best["threshold"])

    # Fallback: maximize coverage * bin_accuracy - 2 * false_accept_rate (2x contamination penalty).
    best = max(
        val_sweep,
        key=lambda r: (
            r["coverage"] * r["bin_accuracy_on_decided"] - 2.0 * r["false_accept_rate"]
        ),
    )
    return float(best["threshold"])


def compute_classification_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    bins_cfg: Dict[str, Any],
    threshold: float,
) -> Dict[str, Any]:
    """Compute class-level, bin-level, and contamination metrics on a dataset."""
    class_to_bin = build_class_to_bin_map(bins_cfg["bins"])
    max_entropy = float(bins_cfg.get("max_entropy_ratio", 0.85))
    preds = np.argmax(probs, axis=1)

    acc = float(accuracy_score(y_true, preds))
    macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))

    rep = classification_report(
        y_true,
        preds,
        labels=list(range(len(CLASSES))),
        target_names=list(CLASSES),
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        cls_name: {
            "precision": round(float(rep[cls_name]["precision"]), 4),
            "recall": round(float(rep[cls_name]["recall"]), 4),
            "f1": round(float(rep[cls_name]["f1-score"]), 4),
            "support": int(rep[cls_name]["support"]),
        }
        for cls_name in CLASSES
    }

    true_bins = [class_to_bin[CLASSES[int(i)]] for i in y_true]
    pred_bins = [class_to_bin[CLASSES[int(i)]] for i in preds]
    raw_bin_acc = float(np.mean([tb == pb for tb, pb in zip(true_bins, pred_bins)]))
    raw_false_accept = float(np.mean([tb != pb for tb, pb in zip(true_bins, pred_bins)]))

    # Also compute metrics at the tuned confidence + entropy threshold.
    top_conf = np.max(probs, axis=1)
    entropies = np.asarray([normalized_entropy(row) for row in probs])
    decided = (top_conf >= threshold) & (entropies <= max_entropy)
    n_decided = int(np.sum(decided))
    n_total = len(y_true)
    correct_decided = sum(
        1 for i in range(n_total) if decided[i] and pred_bins[i] == true_bins[i]
    )
    wrong_decided = sum(
        1 for i in range(n_total) if decided[i] and pred_bins[i] != true_bins[i]
    )

    cm = confusion_matrix(y_true, preds, labels=list(range(len(CLASSES)))).tolist()

    return {
        "total_images": n_total,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "raw_bin_accuracy": round(raw_bin_acc, 4),
        "raw_false_accept_rate": round(raw_false_accept, 4),
        "threshold_used": threshold,
        "thresholded": {
            "coverage": round(n_decided / n_total if n_total else 0.0, 4),
            "bin_accuracy_on_decided": round(
                correct_decided / n_decided if n_decided else 0.0, 4
            ),
            "false_accept_rate": round(
                wrong_decided / n_total if n_total else 0.0, 4
            ),
            "false_accept_rate_on_decided": round(
                wrong_decided / n_decided if n_decided else 0.0, 4
            ),
            "uncertain_rate": round(
                (n_total - n_decided) / n_total if n_total else 0.0, 4
            ),
        },
        "confusion_matrix": cm,
    }


def save_confusion_matrix_plot(
    cm: List[List[int]],
    out_path: Path,
    title: str,
) -> None:
    """Save an annotated confusion matrix heatmap PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm, dtype=np.int32)
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    sns.heatmap(
        arr,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        ax=ax,
    )
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_threshold_sweep_plot(
    sweep: List[Dict[str, float]],
    selected_threshold: float,
    out_path: Path,
    title: str,
) -> None:
    """Plot coverage, bin accuracy on decided items, and false-accept rate vs threshold."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ts = [r["threshold"] for r in sweep]
    cov = [r["coverage"] * 100.0 for r in sweep]
    bin_acc = [r["bin_accuracy_on_decided"] * 100.0 for r in sweep]
    fa = [r["false_accept_rate"] * 100.0 for r in sweep]

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.plot(ts, cov, marker="o", linewidth=2, label="Coverage (% items decided)")
    ax.plot(ts, bin_acc, marker="s", linewidth=2, label="Bin accuracy on decided (%)")
    ax.plot(
        ts,
        fa,
        marker="^",
        linewidth=2,
        color="#d62728",
        label="False-accept contamination (%)",
    )
    ax.axvline(
        selected_threshold,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.6,
        label=f"Selected threshold ({selected_threshold:.2f})",
    )
    ax.set_title(title)
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(-2, 105)
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    splits_dir = REPO_ROOT / "data" / "splits"
    reports_dir = REPO_ROOT / "reports"
    figures_dir = reports_dir / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    bins_cfg = load_bins_config()
    export_summary_path = REPO_ROOT / "models" / "candidates" / "export_summary.json"
    with export_summary_path.open("r", encoding="utf-8") as f:
        export_summary = json.load(f)

    with (splits_dir / "split_summary.json").open("r", encoding="utf-8") as f:
        split_summary = json.load(f)

    x_val, y_val = load_csv_split(splits_dir / "val.csv")
    x_test, y_test = load_csv_split(splits_dir / "test.csv")
    x_own, y_own, own_counts = load_own_photos(REPO_ROOT / "data" / "own_photos")

    selected_model = export_summary["selected_model"]
    candidates_results: List[Dict[str, Any]] = []
    selected_val_sweep: List[Dict[str, float]] = []
    selected_test_sweep: List[Dict[str, float]] = []
    tuned_threshold = float(bins_cfg.get("default_threshold", 0.6))

    # First pass on the selected model to tune the threshold on validation set.
    for cand in export_summary["candidates"]:
        if cand["name"] == selected_model:
            runner = TFLiteClassifier(REPO_ROOT / cand["int8_tflite_path"])
            val_probs = runner.predict_batch(x_val)
            selected_val_sweep = compute_threshold_sweep(val_probs, y_val, bins_cfg)
            tuned_threshold = tune_threshold_on_val(selected_val_sweep)
            print(f"Tuned confidence threshold on validation set ({selected_model}): {tuned_threshold:.2f}")
            break

    # Persist tuned threshold into bins.json and model_config.json so app & tests stay in sync.
    bins_cfg["default_threshold"] = tuned_threshold
    with (REPO_ROOT / "models" / "bins.json").open("w", encoding="utf-8") as f:
        json.dump(bins_cfg, f, indent=2)

    model_cfg_path = REPO_ROOT / "models" / "model_config.json"
    if model_cfg_path.is_file():
        with model_cfg_path.open("r", encoding="utf-8") as f:
            model_cfg = json.load(f)
        model_cfg["default_threshold"] = tuned_threshold
        with model_cfg_path.open("w", encoding="utf-8") as f:
            json.dump(model_cfg, f, indent=2)

    # Evaluate every candidate int8 model on test set (and own_photos if available).
    for cand in export_summary["candidates"]:
        name = cand["name"]
        runner = TFLiteClassifier(REPO_ROOT / cand["int8_tflite_path"])
        test_probs = runner.predict_batch(x_test)
        test_metrics = compute_classification_metrics(
            test_probs, y_test, bins_cfg, threshold=tuned_threshold
        )
        test_sweep = compute_threshold_sweep(test_probs, y_test, bins_cfg)

        cm_path = figures_dir / f"confusion_matrix_{name}.png"
        save_confusion_matrix_plot(
            test_metrics["confusion_matrix"],
            cm_path,
            title=f"Confusion Matrix — {name} (int8, TrashNet Test)",
        )

        if name == selected_model:
            selected_test_sweep = test_sweep
            save_confusion_matrix_plot(
                test_metrics["confusion_matrix"],
                figures_dir / "confusion_matrix.png",
                title=f"Confusion Matrix — {name} (Final int8 Model)",
            )
            save_threshold_sweep_plot(
                test_sweep,
                tuned_threshold,
                figures_dir / "threshold_sweep.png",
                title=f"Threshold Trade-off — {name} (TrashNet Test)",
            )

        own_metrics: Optional[Dict[str, Any]] = None
        if x_own is not None and y_own is not None:
            own_probs = runner.predict_batch(x_own)
            own_metrics = compute_classification_metrics(
                own_probs, y_own, bins_cfg, threshold=tuned_threshold
            )

        merged = {
            **cand,
            "test_metrics": test_metrics,
            "test_threshold_sweep": test_sweep,
            "confusion_matrix_image": f"/reports/figures/confusion_matrix_{name}.png",
            "learning_curve_image": f"/reports/figures/learning_curve_{name}.png",
            "own_photos_metrics": own_metrics,
        }
        candidates_results.append(merged)
        print(
            f"[{name}] Test acc={test_metrics['accuracy']:.4f}, macro-F1={test_metrics['macro_f1']:.4f}, "
            f"raw_bin_acc={test_metrics['raw_bin_accuracy']:.4f}, "
            f"false_accept@{tuned_threshold:.2f}={test_metrics['thresholded']['false_accept_rate']:.4f}"
        )

    own_total = int(sum(own_counts.values()))
    own_photos_summary: Dict[str, Any] = {
        "status": "evaluated" if own_total > 0 else "empty",
        "total_images": own_total,
        "counts_per_class": own_counts,
        "note": (
            f"Evaluated on {own_total} real-world user photos in data/own_photos/."
            if own_total > 0
            else "No photos found in data/own_photos/<class>/ yet. Add 50-100 real photos and re-run python ml/evaluate.py."
        ),
    }
    if own_total > 0:
        sel = next(c for c in candidates_results if c["name"] == selected_model)
        own_photos_summary["selected_model_metrics"] = sel["own_photos_metrics"]

    results_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "TrashNet (garythung/trashnet)",
            "total_images": split_summary["total_images"],
            "splits": split_summary["splits"],
            "class_weights": split_summary["class_weights_by_name"],
        },
        "hardware_budget": export_summary["hardware_budget"],
        "selected_model": selected_model,
        "tuned_threshold": tuned_threshold,
        "bins": bins_cfg["bins"],
        "bin_labels": bins_cfg["bin_labels"],
        "candidates": candidates_results,
        "validation_threshold_sweep": selected_val_sweep,
        "test_threshold_sweep": selected_test_sweep,
        "own_photos": own_photos_summary,
        "figures": {
            "confusion_matrix": "/reports/figures/confusion_matrix.png",
            "threshold_sweep": "/reports/figures/threshold_sweep.png",
        },
    }

    results_path = reports_dir / "results.json"
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)
    print(f"\nSaved verified evaluation report to {results_path}")


if __name__ == "__main__":
    main()
