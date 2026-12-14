"""
Export trained Keras models to float32 and full-integer int8 TFLite, measure TinyML
resource metrics (size, params, MACs, first-order peak activation RAM, float vs int8
agreement, laptop CPU latency), select the best model within the hardware budget,
and generate the C header + model_config.json for deployment.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import tensorflow as tf
from tensorflow import keras

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.common.augment import randomize_white_background
from ml.common.decision import build_class_to_bin_map, load_bins_config
from ml.common.preprocess import (
    CLASSES,
    IMG_HEIGHT,
    IMG_WIDTH,
    preprocess_path,
)
import ml.common.qat  # noqa: F401 - registers FakeQuant8 for keras.models.load_model
from ml.common.tflite_runner import TFLiteClassifier

# Hardware budget aligned with M5Stack Fire V2.6 (ESP32, 8 MB PSRAM, 16 MB flash).
MAX_MODEL_SIZE_KB = 3072.0
MAX_PEAK_ACTIVATION_KB = 2048.0
DEFAULT_CANDIDATES = ["tiny_cnn", "mobilenetv1_025", "mobilenetv2_035"]


def load_csv_dataset(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load preprocessed [0, 255] float32 images and labels from a split CSV."""
    imgs: List[np.ndarray] = []
    labels: List[int] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            imgs.append(preprocess_path(REPO_ROOT / row["path"]))
            labels.append(int(row["label_idx"]))
    return np.stack(imgs, axis=0).astype(np.float32), np.asarray(labels, dtype=np.int32)


def build_representative_images(
    x_train: np.ndarray,
    y_train: np.ndarray,
    clean_count: int = 240,
    bg_aug_count: int = 120,
) -> np.ndarray:
    """Build a stratified calibration set mixing clean and background-varied training images."""
    rng = np.random.default_rng(42)
    clean_ids = make_stratified_rep_indices(y_train, target_count=clean_count)
    rep_list: List[np.ndarray] = [x_train[i] for i in clean_ids]

    aug_ids = make_stratified_rep_indices(y_train, target_count=bg_aug_count)
    for i in aug_ids:
        rep_list.append(randomize_white_background(x_train[i], rng=rng, prob=1.0))

    return np.stack(rep_list, axis=0).astype(np.float32)


def make_stratified_rep_indices(labels: np.ndarray, target_count: int = 240) -> np.ndarray:
    """Select stratified training indices so all 6 classes calibrate int8 ranges."""
    rng = np.random.default_rng(42)
    selected: List[int] = []
    per_class = max(1, target_count // len(CLASSES))
    for cls_idx in range(len(CLASSES)):
        cls_ids = np.where(labels == cls_idx)[0]
        take = min(len(cls_ids), per_class)
        chosen = rng.choice(cls_ids, size=take, replace=False)
        selected.extend(int(i) for i in chosen)
    return np.asarray(sorted(selected), dtype=np.int32)


def _layer_macs(layer: keras.layers.Layer) -> int:
    """Compute approximate multiply-accumulate (MAC) operations for a Keras layer."""
    macs = 0
    if isinstance(layer, keras.Model):
        for sub in layer.layers:
            macs += _layer_macs(sub)
        return macs

    # Safely extract output shape without relying on private attributes.
    try:
        out_shape = layer.output.shape
    except Exception:
        return 0

    if isinstance(layer, keras.layers.DepthwiseConv2D):
        _, oh, ow, oc = out_shape
        kh, kw = layer.kernel_size
        return int(oh * ow * kh * kw * oc)
    if isinstance(layer, keras.layers.SeparableConv2D):
        _, oh, ow, oc = out_shape
        in_c = int(layer.input.shape[-1])
        kh, kw = layer.kernel_size
        dm = int(layer.depth_multiplier)
        depth_macs = int(oh * ow * kh * kw * in_c * dm)
        point_macs = int(oh * ow * (in_c * dm) * oc)
        return depth_macs + point_macs
    if isinstance(layer, keras.layers.Conv2D):
        _, oh, ow, oc = out_shape
        in_c = int(layer.input.shape[-1])
        kh, kw = layer.kernel_size
        groups = int(getattr(layer, "groups", 1))
        return int(oh * ow * kh * kw * (in_c // groups) * oc)
    if isinstance(layer, keras.layers.Dense):
        in_f = int(layer.input.shape[-1])
        out_f = int(out_shape[-1])
        return int(in_f * out_f)
    return 0


def estimate_peak_activation_kb_tflite(tflite_path: Path) -> float:
    """First-order peak activation memory estimate (largest input+output of one op, int8).

    Inspects the quantized TFLite execution graph via TensorFlow's Interpreter,
    filtering to activation tensors (model inputs and operator outputs, excluding
    constant weight/bias buffers), and returns max_op(sum(input+output bytes)) / 1024.
    """
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    tensor_details = {int(t["index"]): t for t in interpreter.get_tensor_details()}
    input_indices = {int(t["index"]) for t in interpreter.get_input_details()}

    # _get_ops_details is available in TF 2.x; if absent, fall back to max tensor pair.
    ops = interpreter._get_ops_details() if hasattr(interpreter, "_get_ops_details") else []
    if not ops:
        sizes = sorted(
            [
                int(np.prod(t["shape"])) * np.dtype(t["dtype"]).itemsize
                for t in tensor_details.values()
                if len(t["shape"]) >= 2
            ],
            reverse=True,
        )
        return round(sum(sizes[:2]) / 1024.0, 2)

    activation_indices = set(input_indices)
    for op in ops:
        for out_idx in op.get("outputs", []):
            if int(out_idx) >= 0:
                activation_indices.add(int(out_idx))

    peak_bytes = 0
    for op in ops:
        op_tensors = {
            int(idx)
            for idx in list(op.get("inputs", [])) + list(op.get("outputs", []))
            if int(idx) in activation_indices and int(idx) in tensor_details
        }
        op_bytes = 0
        for idx in op_tensors:
            td = tensor_details[idx]
            elem_bytes = np.dtype(td["dtype"]).itemsize
            op_bytes += int(np.prod(td["shape"])) * elem_bytes
        if op_bytes > peak_bytes:
            peak_bytes = op_bytes

    return round(peak_bytes / 1024.0, 2)


def export_model_pair(
    keras_path: Path,
    out_dir: Path,
    rep_images: np.ndarray,
) -> Tuple[Path, Path, int, int]:
    """Export float32 and full-integer int8 TFLite models from a saved .keras file."""
    model = keras.models.load_model(keras_path, compile=False)
    params = int(model.count_params())
    macs = _layer_macs(model)

    stem = keras_path.stem
    f32_path = out_dir / f"{stem}_float32.tflite"
    int8_path = out_dir / f"{stem}_int8.tflite"

    # 1. Float32 export
    f32_converter = tf.lite.TFLiteConverter.from_keras_model(model)
    f32_bytes = f32_converter.convert()
    f32_path.write_bytes(f32_bytes)

    # 2. Full-integer int8 export (int8 input AND int8 output)
    def representative_dataset():
        for img in rep_images:
            yield [np.expand_dims(img, axis=0).astype(np.float32)]

    int8_converter = tf.lite.TFLiteConverter.from_keras_model(model)
    int8_converter.optimizations = [tf.lite.Optimize.DEFAULT]
    int8_converter.representative_dataset = representative_dataset
    int8_converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    int8_converter.inference_input_type = tf.int8
    int8_converter.inference_output_type = tf.int8
    int8_bytes = int8_converter.convert()
    int8_path.write_bytes(int8_bytes)

    return f32_path, int8_path, params, macs


def measure_inference_latency_ms(
    runner: TFLiteClassifier,
    images: np.ndarray,
    warmup: int = 10,
) -> Dict[str, float]:
    """Measure per-image laptop CPU latency (explicitly NOT microcontroller latency)."""
    for i in range(min(warmup, len(images))):
        runner.predict_one(images[i])

    times_ms: List[float] = []
    for img in images:
        t0 = time.perf_counter()
        runner.predict_one(img)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "note": "Measured on laptop CPU (not microcontroller hardware).",
    }


def write_c_header(tflite_path: Path, header_path: Path, array_name: str = "ecobin_model_tflite") -> None:
    """Write a C byte-array header file using Python (no external xxd tool required)."""
    raw = tflite_path.read_bytes()
    header_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "// Auto-generated by ml/export_tflite.py for future microcontroller deployment.",
        "#ifndef ECOBIN_MODEL_DATA_H",
        "#define ECOBIN_MODEL_DATA_H",
        "",
        f"const unsigned int {array_name}_len = {len(raw)};",
        f"alignas(8) const unsigned char {array_name}[] = {{",
    ]
    for i in range(0, len(raw), 12):
        chunk = ", ".join(f"0x{b:02x}" for b in raw[i : i + 12])
        comma = "," if i + 12 < len(raw) else ""
        lines.append(f"  {chunk}{comma}")
    lines.extend(["};", "", "#endif  // ECOBIN_MODEL_DATA_H", ""])
    header_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export TFLite models and check TinyML budget.")
    parser.add_argument(
        "--candidates",
        nargs="+",
        default=DEFAULT_CANDIDATES,
        help="Candidate stems inside models/candidates/ to export.",
    )
    args = parser.parse_args()

    candidates_dir = REPO_ROOT / "models" / "candidates"
    splits_dir = REPO_ROOT / "data" / "splits"
    bins_cfg = load_bins_config()
    class_to_bin = build_class_to_bin_map(bins_cfg["bins"])

    print("Loading train (for representative dataset) and test sets...")
    x_train, y_train = load_csv_dataset(splits_dir / "train.csv")
    x_test, y_test = load_csv_dataset(splits_dir / "test.csv")
    rep_images = build_representative_images(x_train, y_train, clean_count=240, bg_aug_count=120)
    print(f"Representative dataset size: {len(rep_images)} images across {len(CLASSES)} classes.")

    export_summaries: List[Dict[str, Any]] = []

    for name in args.candidates:
        keras_path = candidates_dir / f"{name}.keras"
        if not keras_path.is_file():
            print(f"Skipping '{name}': {keras_path} not found.")
            continue

        print(f"\n=== Exporting {name} ===")
        f32_path, int8_path, params, macs = export_model_pair(
            keras_path, candidates_dir, rep_images
        )

        f32_kb = round(f32_path.stat().st_size / 1024.0, 2)
        int8_kb = round(int8_path.stat().st_size / 1024.0, 2)
        peak_ram_kb = estimate_peak_activation_kb_tflite(int8_path)

        f32_runner = TFLiteClassifier(f32_path)
        int8_runner = TFLiteClassifier(int8_path)

        f32_probs = f32_runner.predict_batch(x_test)
        int8_probs = int8_runner.predict_batch(x_test)

        f32_preds = np.argmax(f32_probs, axis=1)
        int8_preds = np.argmax(int8_probs, axis=1)

        f32_acc = float(accuracy_score(y_test, f32_preds))
        int8_acc = float(accuracy_score(y_test, int8_preds))
        int8_macro_f1 = float(f1_score(y_test, int8_preds, average="macro"))
        agreement = float(np.mean(f32_preds == int8_preds))

        y_test_bins = [class_to_bin[CLASSES[i]] for i in y_test]
        int8_pred_bins = [class_to_bin[CLASSES[i]] for i in int8_preds]
        bin_acc = float(
            np.mean([yt == yp for yt, yp in zip(y_test_bins, int8_pred_bins)])
        )

        latency = measure_inference_latency_ms(int8_runner, x_test[:150])

        meets_size = int8_kb <= MAX_MODEL_SIZE_KB
        meets_ram = peak_ram_kb <= MAX_PEAK_ACTIVATION_KB
        meets_int8_io = (
            int8_runner.input_dtype == np.int8 and int8_runner.output_dtype == np.int8
        )
        meets_budget = bool(meets_size and meets_ram and meets_int8_io)

        summary = {
            "name": name,
            "parameters": params,
            "macs": macs,
            "float32_size_kb": f32_kb,
            "int8_size_kb": int8_kb,
            "estimated_peak_activation_kb": peak_ram_kb,
            "peak_activation_note": "First-order estimate: max single-op (input + output) activation bytes in int8.",
            "float32_test_accuracy": round(f32_acc, 4),
            "int8_test_accuracy": round(int8_acc, 4),
            "int8_test_macro_f1": round(int8_macro_f1, 4),
            "int8_test_bin_accuracy": round(bin_acc, 4),
            "float_vs_int8_agreement": round(agreement, 4),
            "laptop_latency": latency,
            "quantization": int8_runner.quantization_metadata(),
            "budget_check": {
                "size_ok": meets_size,
                "peak_ram_ok": meets_ram,
                "int8_io_ok": meets_int8_io,
                "meets_all": meets_budget,
            },
            "int8_tflite_path": int8_path.relative_to(REPO_ROOT).as_posix(),
            "float32_tflite_path": f32_path.relative_to(REPO_ROOT).as_posix(),
        }
        export_summaries.append(summary)
        print(
            f"  params={params:,} | MACs={macs:,} | f32={f32_kb} KB | int8={int8_kb} KB "
            f"| peak_RAM_est={peak_ram_kb} KB | f32_acc={f32_acc:.4f} | int8_acc={int8_acc:.4f} "
            f"| macro_F1={int8_macro_f1:.4f} | bin_acc={bin_acc:.4f} | agree={agreement:.4f} "
            f"| laptop={latency['mean_ms']} ms | budget_ok={meets_budget}"
        )

    if not export_summaries:
        raise RuntimeError("No candidate models were found to export.")

    compliant = [s for s in export_summaries if s["budget_check"]["meets_all"]]
    pool = compliant if compliant else export_summaries
    # Pick highest macro-F1 + bin-level accuracy, breaking ties by smallest int8 size.
    best = sorted(
        pool,
        key=lambda s: (
            -round(s["int8_test_macro_f1"], 4),
            -round(s["int8_test_bin_accuracy"], 4),
            s["int8_size_kb"],
        ),
    )[0]

    final_tflite = REPO_ROOT / "models" / "ecobin_model.tflite"
    shutil.copy2(REPO_ROOT / best["int8_tflite_path"], final_tflite)

    final_header = REPO_ROOT / "models" / "ecobin_model_data.h"
    write_c_header(final_tflite, final_header)

    final_runner = TFLiteClassifier(final_tflite)
    qmeta = final_runner.quantization_metadata()
    model_config = {
        "selected_model": best["name"],
        "classes": bins_cfg["classes"],
        "input_size": [IMG_HEIGHT, IMG_WIDTH, 3],
        "input_dtype": qmeta["input_dtype"],
        "input_scale": qmeta["input_scale"],
        "input_zero_point": qmeta["input_zero_point"],
        "output_dtype": qmeta["output_dtype"],
        "output_scale": qmeta["output_scale"],
        "output_zero_point": qmeta["output_zero_point"],
        "bins": bins_cfg["bins"],
        "bin_labels": bins_cfg["bin_labels"],
        "default_threshold": bins_cfg["default_threshold"],
        "max_entropy_ratio": bins_cfg["max_entropy_ratio"],
        "live_smoothing": bins_cfg["live_smoothing"],
    }
    config_path = REPO_ROOT / "models" / "model_config.json"
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(model_config, f, indent=2)

    export_report_path = candidates_dir / "export_summary.json"
    with export_report_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "hardware_budget": {
                    "max_model_size_kb": MAX_MODEL_SIZE_KB,
                    "max_peak_activation_kb": MAX_PEAK_ACTIVATION_KB,
                    "quantization": "int8",
                },
                "selected_model": best["name"],
                "candidates": export_summaries,
            },
            f,
            indent=2,
        )

    print(f"\nSelected final model: {best['name']} -> {final_tflite}")
    print(f"Wrote C header: {final_header}")
    print(f"Wrote model config: {config_path}")


if __name__ == "__main__":
    main()
