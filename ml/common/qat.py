"""
Quantization-Aware Training (QAT) helpers for EcoBin (TensorFlow 2.21 / Keras 3).

Inserts straight-through 8-bit FakeQuantize layers at activation boundaries
(after ReLU/ReLU6, BatchNorm, Add, and GlobalAveragePooling2D) without breaking
TFLite Conv+BN+ReLU operator fusion, so int8 quantization error is learned away
during fine-tuning.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import keras
from keras import layers
import tensorflow as tf


@keras.saving.register_keras_serializable(package="EcoBin")
class FakeQuant8(keras.layers.Layer):
    """Straight-through 8-bit fake quantization layer with EMA min/max tracking."""

    def __init__(
        self,
        init_min: float = -6.0,
        init_max: float = 6.0,
        fixed_range: bool = False,
        momentum: float = 0.92,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.init_min = float(init_min)
        self.init_max = float(init_max)
        self.fixed_range = bool(fixed_range)
        self.momentum = float(momentum)

    def build(self, input_shape: Any) -> None:
        self.q_min = self.add_weight(
            name="q_min",
            shape=(),
            initializer=keras.initializers.Constant(self.init_min),
            trainable=False,
        )
        self.q_max = self.add_weight(
            name="q_max",
            shape=(),
            initializer=keras.initializers.Constant(self.init_max),
            trainable=False,
        )
        self.calibrated = self.add_weight(
            name="calibrated",
            shape=(),
            initializer=keras.initializers.Constant(1.0 if self.fixed_range else 0.0),
            trainable=False,
        )
        super().build(input_shape)

    def call(self, inputs: tf.Tensor, training: Optional[bool] = None) -> tf.Tensor:
        if training and not self.fixed_range:
            b_min = tf.reduce_min(inputs)
            b_max = tf.reduce_max(inputs)
            is_cal = self.calibrated > 0.5
            new_min = tf.where(
                is_cal,
                self.momentum * self.q_min + (1.0 - self.momentum) * b_min,
                b_min,
            )
            new_max = tf.where(
                is_cal,
                self.momentum * self.q_max + (1.0 - self.momentum) * b_max,
                b_max,
            )
            self.q_min.assign(new_min)
            self.q_max.assign(new_max)
            self.calibrated.assign(1.0)

        # Ensure range always includes 0 and has non-zero span for TFLite.
        lo = tf.minimum(self.q_min, 0.0)
        hi = tf.maximum(self.q_max, lo + 1e-3)
        return tf.quantization.fake_quant_with_min_max_vars(
            inputs, lo, hi, num_bits=8, narrow_range=False
        )

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "init_min": self.init_min,
                "init_max": self.init_max,
                "fixed_range": self.fixed_range,
                "momentum": self.momentum,
            }
        )
        return cfg


def _clone_layer_preserving_weights(layer: layers.Layer) -> layers.Layer:
    """Create a fresh config copy of a Keras layer (weights copied after build)."""
    cfg = layer.get_config()
    return layer.__class__.from_config(cfg)


def wrap_functional_with_qat(model: keras.Model) -> keras.Model:
    """Rebuild a functional Keras model with FakeQuant8 inserted at safe activation points.

    Safe points preserve Conv+BN+ReLU fusion:
      - After ReLU / ReLU6 (fixed [0, 6] when max_value==6.0)
      - After Add (residual merges)
      - After BatchNormalization ONLY if its output does not feed a ReLU/Activation
      - After GlobalAveragePooling2D
    """
    # Map layer name -> list of consumer layer classes to detect Conv->BN->ReLU fusion.
    consumers: Dict[str, List[layers.Layer]] = {l.name: [] for l in model.layers}
    for layer in model.layers:
        for node in layer._inbound_nodes:
            for parent_op in getattr(node, "parent_nodes", []):
                pass
        # Inspect inbound tensors via keras_history when available.
        for node in layer._inbound_nodes:
            for inp in node.input_tensors:
                hist = getattr(inp, "_keras_history", None)
                if hist is not None and hasattr(hist, "operation"):
                    src_name = hist.operation.name
                    if src_name in consumers:
                        consumers[src_name].append(layer)

    tensor_map: Dict[int, tf.Tensor] = {}
    new_inputs: List[keras.KerasTensor] = []
    for inp in model.inputs:
        new_inp = keras.Input(shape=inp.shape[1:], dtype=inp.dtype, name=inp.name.split(":")[0])
        tensor_map[id(inp)] = new_inp
        new_inputs.append(new_inp)

    cloned_pairs: List[tuple[layers.Layer, layers.Layer]] = []
    fq_idx = 0

    for layer in model.layers:
        if isinstance(layer, layers.InputLayer):
            # Map original InputLayer output tensor to our new_inputs.
            for node in layer._inbound_nodes:
                for orig_out, new_inp in zip(node.output_tensors, new_inputs):
                    tensor_map[id(orig_out)] = new_inp
            continue

        if isinstance(layer, keras.Model):
            # Recursively wrap nested functional backbone (e.g. MobileNet / MobileNetV2).
            wrapped_sub = wrap_functional_with_qat(layer)
            node = layer._inbound_nodes[0]
            in_tensors = [tensor_map[id(t)] for t in node.input_tensors]
            call_arg = in_tensors[0] if len(in_tensors) == 1 else in_tensors
            out_t = wrapped_sub(call_arg)
            for orig_out in node.output_tensors:
                tensor_map[id(orig_out)] = out_t
            continue

        new_layer = _clone_layer_preserving_weights(layer)
        cloned_pairs.append((layer, new_layer))

        for node in layer._inbound_nodes:
            in_tensors = [tensor_map[id(t)] for t in node.input_tensors]
            call_arg = in_tensors[0] if len(in_tensors) == 1 else in_tensors
            out_t = new_layer(call_arg)

            # Decide whether to append FakeQuant8 after this layer.
            add_fq = False
            fixed_range = False
            init_min, init_max = -6.0, 6.0

            if isinstance(layer, layers.ReLU):
                add_fq = True
                if getattr(layer, "max_value", None) == 6.0:
                    fixed_range = True
                    init_min, init_max = 0.0, 6.0
                else:
                    init_min, init_max = 0.0, 6.0
            elif isinstance(layer, layers.Add):
                add_fq = True
            elif isinstance(layer, layers.GlobalAveragePooling2D):
                add_fq = True
                init_min, init_max = 0.0, 6.0
            elif isinstance(layer, layers.BatchNormalization):
                next_layers = consumers.get(layer.name, [])
                feeds_relu = any(
                    isinstance(nl, (layers.ReLU, layers.Activation)) for nl in next_layers
                )
                if not feeds_relu:
                    add_fq = True

            if add_fq:
                fq_idx += 1
                out_t = FakeQuant8(
                    init_min=init_min,
                    init_max=init_max,
                    fixed_range=fixed_range,
                    name=f"fq8_{fq_idx}",
                )(out_t)

            for orig_out in node.output_tensors:
                tensor_map[id(orig_out)] = out_t

    new_outputs = [tensor_map[id(out)] for out in model.outputs]
    out_arg = new_outputs[0] if len(new_outputs) == 1 else new_outputs
    qat_model = keras.Model(inputs=new_inputs, outputs=out_arg, name=f"{model.name}_qat")

    # Copy trained weights from original layers into cloned layers.
    for orig_l, new_l in cloned_pairs:
        if orig_l.weights:
            new_l.set_weights(orig_l.get_weights())

    return qat_model
