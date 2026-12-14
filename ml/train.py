"""
Train candidate waste-classification models on TrashNet (6 classes, 160x160 RGB).

Candidates:
  - tiny_cnn: Quantization-friendly 5-block CNN (ReLU6) trained from scratch + QAT.
  - mobilenetv1_025: ImageNet-pretrained MobileNetV1 (alpha=0.25), 3-phase (head,
    deep fine-tuning with BN adaptation, and QAT fine-tuning).
  - mobilenetv2_035: ImageNet-pretrained MobileNetV2 (alpha=0.35), 3-phase (head,
    deep fine-tuning with BN adaptation, and QAT fine-tuning to prevent int8 drop).
  - mobilenetv1_050 / mobilenetv2_100: Optional wider/teacher models.

All models accept raw [0, 255] float32 RGB images from ml/common/preprocess.py
and perform rescaling inside the Keras graph so training and serving stay aligned.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import keras
from keras import layers
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.common.augment import augment_image
from ml.common.preprocess import CLASSES, IMG_HEIGHT, IMG_WIDTH, preprocess_path
from ml.common.qat import wrap_functional_with_qat


def set_reproducibility(seed: int) -> None:
    """Fix Python, NumPy, and TensorFlow/Keras random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)


def load_split_arrays(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load all images in a split CSV via the shared ml/common/preprocess.py module."""
    images: List[np.ndarray] = []
    labels: List[int] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_path = REPO_ROOT / row["path"]
            images.append(preprocess_path(img_path))
            labels.append(int(row["label_idx"]))
    return np.stack(images, axis=0).astype(np.float32), np.asarray(labels, dtype=np.int32)


def compute_damped_class_weights(raw_weights: Dict[int, float]) -> Dict[int, float]:
    """Dampen extreme inverse-frequency weights (sqrt) and normalize mean to 1.0.

    Raw 3.07x weight on the small 'trash' class causes tiny models to over-predict
    trash at low precision. Square-root damping preserves minority recall without
    hurting overall accuracy.
    """
    damped = {k: float(np.sqrt(v)) for k, v in raw_weights.items()}
    mean_w = float(np.mean(list(damped.values())))
    return {k: v / mean_w for k, v in damped.items()}


class AugmentedBatchSequence(keras.utils.PyDataset):
    """Keras PyDataset yielding (images, one_hot_labels, sample_weights) per batch."""

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        class_weight: Dict[int, float],
        batch_size: int,
        seed: int,
        num_classes: int = len(CLASSES),
        use_bg_randomization: bool = True,
        bg_prob: float = 0.4,
        shuffle: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.x = x
        self.y = y
        self.class_weight = class_weight
        self.batch_size = batch_size
        self.num_classes = num_classes
        self.use_bg_randomization = use_bg_randomization
        self.bg_prob = bg_prob
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(x))
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __len__(self) -> int:
        return int(np.ceil(len(self.x) / self.batch_size))

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        batch_ids = self.indices[idx * self.batch_size : (idx + 1) * self.batch_size]
        bx = np.empty((len(batch_ids), IMG_HEIGHT, IMG_WIDTH, 3), dtype=np.float32)
        for i, sample_idx in enumerate(batch_ids):
            bx[i] = augment_image(
                self.x[sample_idx],
                rng=self.rng,
                use_bg_randomization=self.use_bg_randomization,
                bg_prob=self.bg_prob,
            )
        by_int = self.y[batch_ids]
        by_onehot = keras.utils.to_categorical(by_int, num_classes=self.num_classes).astype(
            np.float32
        )
        sw = np.asarray([self.class_weight[int(c)] for c in by_int], dtype=np.float32)
        return bx, by_onehot, sw

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self.rng.shuffle(self.indices)


def build_tiny_cnn(num_classes: int = len(CLASSES)) -> Tuple[keras.Model, None]:
    """Build a quantization-friendly 5-block ReLU6 CNN (~90K params, ~22M MACs)."""
    reg = keras.regularizers.l2(1e-4)
    inputs = keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3), name="rgb_0_255")
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="rescale_m1_1")(inputs)

    # Block 1: stride-2 stem + pool (160 -> 80 -> 40) keeps RAM and MACs low.
    x = layers.Conv2D(24, 3, strides=2, padding="same", use_bias=False, kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU(max_value=6.0)(x)
    x = layers.MaxPooling2D(2)(x)

    # Block 2: depthwise separable conv (40 -> 20).
    x = layers.SeparableConv2D(
        64,
        3,
        padding="same",
        use_bias=False,
        depthwise_regularizer=reg,
        pointwise_regularizer=reg,
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU(max_value=6.0)(x)
    x = layers.MaxPooling2D(2)(x)

    # Block 3: double depthwise separable block (20 -> 10).
    for _ in range(2):
        x = layers.SeparableConv2D(
            112,
            3,
            padding="same",
            use_bias=False,
            depthwise_regularizer=reg,
            pointwise_regularizer=reg,
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU(max_value=6.0)(x)
    x = layers.MaxPooling2D(2)(x)

    # Block 4: double depthwise separable block (10 -> 10).
    for _ in range(2):
        x = layers.SeparableConv2D(
            160,
            3,
            padding="same",
            use_bias=False,
            depthwise_regularizer=reg,
            pointwise_regularizer=reg,
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU(max_value=6.0)(x)

    # Block 5: high-level feature aggregation (10 -> 10).
    x = layers.SeparableConv2D(
        224,
        3,
        padding="same",
        use_bias=False,
        depthwise_regularizer=reg,
        pointwise_regularizer=reg,
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU(max_value=6.0)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Dense(128, use_bias=False, kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU(max_value=6.0)(x)
    x = layers.Dropout(0.20)(x)
    outputs = layers.Dense(num_classes, activation="softmax", kernel_regularizer=reg, name="probs")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="tiny_cnn")
    return model, None


def build_mobilenet_candidate(
    model_name: str,
    num_classes: int = len(CLASSES),
) -> Tuple[keras.Model, keras.Model]:
    """Build ImageNet-pretrained MobileNetV1 or MobileNetV2 transfer model."""
    reg = keras.regularizers.l2(1e-4)
    inputs = keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3), name="rgb_0_255")
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="rescale_m1_1")(inputs)

    if model_name == "mobilenetv1_025":
        base = keras.applications.MobileNet(
            input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
            alpha=0.25,
            include_top=False,
            weights="imagenet",
        )
    elif model_name == "mobilenetv1_050":
        base = keras.applications.MobileNet(
            input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
            alpha=0.50,
            include_top=False,
            weights="imagenet",
        )
    elif model_name == "mobilenetv2_035":
        base = keras.applications.MobileNetV2(
            input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
            alpha=0.35,
            include_top=False,
            weights="imagenet",
        )
    elif model_name == "mobilenetv2_100":
        base = keras.applications.MobileNetV2(
            input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
            alpha=1.0,
            include_top=False,
            weights="imagenet",
        )
    else:
        raise ValueError(f"Unsupported MobileNet model: {model_name}")

    base.trainable = False
    x = base(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Dense(128, use_bias=False, kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU(max_value=6.0)(x)
    x = layers.Dropout(0.20)(x)
    outputs = layers.Dense(num_classes, activation="softmax", kernel_regularizer=reg, name="probs")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name=model_name)
    return model, base


class DistillTrainer(keras.Model):
    """Lightweight knowledge-distillation wrapper used only during training."""

    def __init__(
        self,
        student: keras.Model,
        teacher: keras.Model,
        temperature: float = 3.0,
        alpha: float = 0.35,
        label_smoothing: float = 0.05,
    ) -> None:
        super().__init__()
        self.student = student
        self.teacher = teacher
        self.teacher.trainable = False
        self.temperature = float(temperature)
        self.alpha = float(alpha)
        self.ce_loss_fn = keras.losses.CategoricalCrossentropy(
            label_smoothing=label_smoothing
        )
        self.kl_loss_fn = keras.losses.KLDivergence()

    def call(self, inputs, training: bool = False):
        return self.student(inputs, training=training)

    def train_step(self, data):
        x, y, sample_weight = data
        teacher_probs = self.teacher(x, training=False)

        with tf.GradientTape() as tape:
            student_probs = self.student(x, training=True)
            hard_loss = self.ce_loss_fn(y, student_probs, sample_weight=sample_weight)

            # Temperature-scaled probability distillation from softmax outputs.
            t_soft = tf.pow(tf.clip_by_value(teacher_probs, 1e-7, 1.0), 1.0 / self.temperature)
            t_soft = t_soft / tf.reduce_sum(t_soft, axis=-1, keepdims=True)
            s_soft = tf.pow(tf.clip_by_value(student_probs, 1e-7, 1.0), 1.0 / self.temperature)
            s_soft = s_soft / tf.reduce_sum(s_soft, axis=-1, keepdims=True)
            distill_loss = (self.temperature ** 2) * self.kl_loss_fn(t_soft, s_soft)

            reg_loss = tf.add_n(self.student.losses) if self.student.losses else 0.0
            total_loss = (1.0 - self.alpha) * hard_loss + self.alpha * distill_loss + reg_loss

        grads = tape.gradient(total_loss, self.student.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.student.trainable_variables))
        for m in self.metrics:
            if m.name == "loss":
                m.update_state(total_loss)
            else:
                m.update_state(y, student_probs, sample_weight=sample_weight)
        results = {m.name: m.result() for m in self.metrics}
        results["loss"] = total_loss
        return results

    def test_step(self, data):
        x, y = data[0], data[1]
        student_probs = self.student(x, training=False)
        loss = self.ce_loss_fn(y, student_probs)
        for m in self.metrics:
            if m.name == "loss":
                m.update_state(loss)
            else:
                m.update_state(y, student_probs)
        results = {m.name: m.result() for m in self.metrics}
        results["loss"] = loss
        return results


def set_batchnorm_trainable(model: keras.Model, trainable: bool) -> None:
    """Recursively set trainability of all BatchNormalization layers."""
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            set_batchnorm_trainable(layer, trainable)
        elif isinstance(layer, layers.BatchNormalization):
            layer.trainable = trainable


def merge_histories(histories: List[Dict[str, List[float]]]) -> Dict[str, List[float]]:
    """Concatenate training histories across phases."""
    merged: Dict[str, List[float]] = {}
    keys = ["loss", "accuracy", "val_loss", "val_accuracy"]
    for k in keys:
        merged[k] = []
        for h in histories:
            if k in h:
                merged[k].extend(float(v) for v in h[k])
    return merged


def save_learning_curve(
    history: Dict[str, List[float]],
    phase_boundaries: List[int],
    out_path: Path,
    title: str,
) -> None:
    """Plot accuracy and loss learning curves and save to reports/figures/."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(history["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    axes[0].plot(epochs, history["accuracy"], label="Train acc", linewidth=2)
    axes[0].plot(epochs, history["val_accuracy"], label="Val acc", linewidth=2)
    axes[1].plot(epochs, history["loss"], label="Train loss", linewidth=2)
    axes[1].plot(epochs, history["val_loss"], label="Val loss", linewidth=2)

    colors = ["gray", "#d95f02"]
    labels = ["Phase 2 start", "QAT start"]
    for idx, b in enumerate(phase_boundaries):
        if 0 < b < len(epochs):
            lbl = labels[idx] if idx < len(labels) else f"Phase {idx+2}"
            col = colors[idx % len(colors)]
            for ax in axes:
                ax.axvline(b + 0.5, color=col, linestyle="--", linewidth=1.2, label=lbl)

    axes[0].set_title(f"{title} — Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0.0, 1.02)
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].set_title(f"{title} — Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def compile_categorical(
    model: keras.Model,
    learning_rate,
    label_smoothing: float = 0.05,
    weight_decay: float = 1e-4,
) -> None:
    """Compile model with AdamW + label-smoothed CategoricalCrossentropy."""
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=["accuracy"],
    )


def run_qat_phase(
    float_model: keras.Model,
    train_seq: AugmentedBatchSequence,
    x_val: np.ndarray,
    y_val_oh: np.ndarray,
    epochs_qat: int,
    initial_lr: float = 5e-5,
) -> Tuple[keras.Model, Dict[str, List[float]]]:
    """Wrap model with FakeQuant8 layers, freeze BN stats, and fine-tune for int8 resilience."""
    qat_model = wrap_functional_with_qat(float_model)
    qat_model.trainable = True
    set_batchnorm_trainable(qat_model, False)

    steps = max(1, len(train_seq) * epochs_qat)
    lr_sched = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=initial_lr,
        decay_steps=steps,
        alpha=0.05,
    )
    compile_categorical(qat_model, learning_rate=lr_sched, label_smoothing=0.03, weight_decay=5e-5)

    cb = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        )
    ]
    hist = qat_model.fit(
        train_seq,
        validation_data=(x_val, y_val_oh),
        epochs=epochs_qat,
        callbacks=cb,
        verbose=2,
    )
    return qat_model, hist.history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EcoBin candidate models.")
    parser.add_argument(
        "--model",
        required=True,
        choices=[
            "tiny_cnn",
            "mobilenetv1_025",
            "mobilenetv1_050",
            "mobilenetv2_035",
            "mobilenetv2_100",
        ],
        help="Model architecture to train.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs-p1", type=int, default=None)
    parser.add_argument("--epochs-p2", type=int, default=None)
    parser.add_argument("--epochs-qat", type=int, default=None)
    parser.add_argument("--no-qat", action="store_true", help="Disable Phase 3 QAT fine-tuning.")
    parser.add_argument(
        "--teacher",
        type=str,
        default=None,
        help="Optional path to a trained .keras teacher model for knowledge distillation.",
    )
    parser.add_argument("--no-bg-rand", action="store_true")
    parser.add_argument("--tag", type=str, default=None)
    args = parser.parse_args()

    set_reproducibility(args.seed)

    gpus = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow {tf.__version__} | Keras {keras.__version__} | GPUs: {len(gpus)} | Input: {IMG_HEIGHT}x{IMG_WIDTH}")

    splits_dir = REPO_ROOT / "data" / "splits"
    with (splits_dir / "split_summary.json").open("r", encoding="utf-8") as f:
        split_summary = json.load(f)
    raw_weights = {int(k): float(v) for k, v in split_summary["class_weights_by_idx"].items()}
    class_weight = compute_damped_class_weights(raw_weights)
    print(f"Damped class weights: { {k: round(v, 3) for k, v in class_weight.items()} }")

    print("Loading train and val splits via ml/common/preprocess.py...")
    x_train, y_train = load_split_arrays(splits_dir / "train.csv")
    x_val, y_val = load_split_arrays(splits_dir / "val.csv")
    y_val_oh = keras.utils.to_categorical(y_val, num_classes=len(CLASSES)).astype(np.float32)

    use_bg_rand = not args.no_bg_rand
    train_seq = AugmentedBatchSequence(
        x_train,
        y_train,
        class_weight=class_weight,
        batch_size=args.batch_size,
        seed=args.seed,
        use_bg_randomization=use_bg_rand,
        bg_prob=0.4,
    )

    teacher_model: Optional[keras.Model] = None
    if args.teacher:
        teacher_path = Path(args.teacher)
        if not teacher_path.is_file():
            raise FileNotFoundError(f"Teacher model not found: {teacher_path}")
        teacher_model = keras.models.load_model(teacher_path)
        print(f"Loaded distillation teacher from {teacher_path}")

    run_name = f"{args.model}_{args.tag}" if args.tag else args.model
    candidates_dir = REPO_ROOT / "models" / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    model_out_path = candidates_dir / f"{run_name}.keras"

    start_time = time.perf_counter()
    histories: List[Dict[str, List[float]]] = []
    phase_boundaries: List[int] = []

    if args.model == "tiny_cnn":
        model, _ = build_tiny_cnn()
        epochs_p1 = args.epochs_p1 or 45
        steps = max(1, len(train_seq) * epochs_p1)
        lr_sched = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=2.0e-3,
            decay_steps=steps,
            alpha=0.02,
        )

        cb1 = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=10, restore_best_weights=True, verbose=1
            )
        ]

        if teacher_model is not None:
            print(f"\n=== [{run_name}] Phase 1: Distilled training ({epochs_p1} epochs) ===")
            trainer = DistillTrainer(model, teacher_model, temperature=3.0, alpha=0.35)
            trainer.compile(
                optimizer=keras.optimizers.AdamW(learning_rate=lr_sched, weight_decay=1e-4),
                metrics=["accuracy"],
            )
            h1 = trainer.fit(
                train_seq,
                validation_data=(x_val, y_val_oh),
                epochs=epochs_p1,
                callbacks=cb1,
                verbose=2,
            )
        else:
            print(f"\n=== [{run_name}] Phase 1: Training from scratch ({epochs_p1} epochs) ===")
            compile_categorical(model, learning_rate=lr_sched, label_smoothing=0.05)
            h1 = model.fit(
                train_seq,
                validation_data=(x_val, y_val_oh),
                epochs=epochs_p1,
                callbacks=cb1,
                verbose=2,
            )
        histories.append(h1.history)
        phase_boundaries.append(len(h1.history["loss"]))

        if not args.no_qat:
            epochs_qat = args.epochs_qat or 10
            print(f"\n=== [{run_name}] Phase 2: QAT fine-tuning ({epochs_qat} epochs) ===")
            model, h_qat = run_qat_phase(
                model, train_seq, x_val, y_val_oh, epochs_qat=epochs_qat, initial_lr=8e-5
            )
            histories.append(h_qat)
    else:
        model, base = build_mobilenet_candidate(args.model)
        epochs_p1 = args.epochs_p1 or 10
        epochs_p2 = args.epochs_p2 or 22

        # Phase 1: train only the classification head (backbone & BNs frozen).
        print(f"\n=== [{run_name}] Phase 1: Head training ({epochs_p1} epochs) ===")
        compile_categorical(model, learning_rate=1.5e-3, label_smoothing=0.05)
        cb1 = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=4, restore_best_weights=True, verbose=1
            )
        ]
        h1 = model.fit(
            train_seq,
            validation_data=(x_val, y_val_oh),
            epochs=epochs_p1,
            callbacks=cb1,
            verbose=2,
        )
        histories.append(h1.history)
        phase_boundaries.append(len(h1.history["loss"]))

        # Phase 2: unfreeze top ~80% of backbone (including BNs) with CosineDecay.
        print(f"\n=== [{run_name}] Phase 2: Deep fine-tuning ({epochs_p2} epochs) ===")
        base.trainable = True
        freeze_until = int(len(base.layers) * 0.20)
        for layer in base.layers[:freeze_until]:
            layer.trainable = False

        steps2 = max(1, len(train_seq) * epochs_p2)
        lr_sched2 = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=2.0e-4,
            decay_steps=steps2,
            alpha=0.03,
        )
        cb2 = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=7, restore_best_weights=True, verbose=1
            )
        ]

        if teacher_model is not None:
            trainer2 = DistillTrainer(model, teacher_model, temperature=3.0, alpha=0.30)
            trainer2.compile(
                optimizer=keras.optimizers.AdamW(learning_rate=lr_sched2, weight_decay=1e-4),
                metrics=["accuracy"],
            )
            h2 = trainer2.fit(
                train_seq,
                validation_data=(x_val, y_val_oh),
                epochs=epochs_p2,
                callbacks=cb2,
                verbose=2,
            )
        else:
            compile_categorical(model, learning_rate=lr_sched2, label_smoothing=0.05)
            h2 = model.fit(
                train_seq,
                validation_data=(x_val, y_val_oh),
                epochs=epochs_p2,
                callbacks=cb2,
                verbose=2,
            )
        histories.append(h2.history)
        phase_boundaries.append(phase_boundaries[0] + len(h2.history["loss"]))

        # Phase 3: QAT fine-tuning to keep float32 -> int8 drop minimal.
        if not args.no_qat and args.model != "mobilenetv2_100":
            epochs_qat = args.epochs_qat or 10
            print(f"\n=== [{run_name}] Phase 3: QAT fine-tuning ({epochs_qat} epochs) ===")
            model, h_qat = run_qat_phase(
                model, train_seq, x_val, y_val_oh, epochs_qat=epochs_qat, initial_lr=5e-5
            )
            histories.append(h_qat)

    # Re-compile final model cleanly for evaluation if DistillTrainer was used.
    compile_categorical(model, learning_rate=1e-4, label_smoothing=0.05)
    elapsed_s = time.perf_counter() - start_time
    val_loss, val_acc = model.evaluate(x_val, y_val_oh, verbose=0)
    print(f"\n[{run_name}] Finished in {elapsed_s:.1f}s | Val loss={val_loss:.4f}, Val acc={val_acc:.4f}")

    model.save(model_out_path)
    print(f"Saved Keras model to {model_out_path}")

    merged_hist = merge_histories(histories)
    curve_path = REPO_ROOT / "reports" / "figures" / f"learning_curve_{run_name}.png"
    save_learning_curve(merged_hist, phase_boundaries, curve_path, title=run_name)
    print(f"Saved learning curve to {curve_path}")

    meta = {
        "run_name": run_name,
        "model_arch": args.model,
        "input_size": [IMG_HEIGHT, IMG_WIDTH, 3],
        "seed": args.seed,
        "use_bg_randomization": use_bg_rand,
        "qat_enabled": not args.no_qat and args.model != "mobilenetv2_100",
        "teacher": args.teacher,
        "train_seconds": round(elapsed_s, 2),
        "val_loss": round(float(val_loss), 4),
        "val_accuracy": round(float(val_acc), 4),
        "total_params": int(model.count_params()),
        "history": merged_hist,
    }
    with (candidates_dir / f"{run_name}_train_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
