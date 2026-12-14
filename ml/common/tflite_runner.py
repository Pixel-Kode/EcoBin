"""
Lightweight TFLite inference wrapper shared by evaluation and the FastAPI server.

Prefers `ai_edge_litert.interpreter.Interpreter` (lightweight runtime), falling
back to `tflite_runtime` or `tensorflow.lite.Interpreter` only if unavailable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from ml.common.preprocess import dequantize_tflite_output, quantize_for_tflite


def _create_interpreter(model_path: str) -> Tuple[Any, str]:
    """Instantiate a TFLite Interpreter using the lightest installed runtime."""
    try:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore

        return Interpreter(model_path=model_path), "ai-edge-litert"
    except ImportError:
        pass

    try:
        from tflite_runtime.interpreter import Interpreter  # type: ignore

        return Interpreter(model_path=model_path), "tflite-runtime"
    except ImportError:
        pass

    import tensorflow as tf

    return tf.lite.Interpreter(model_path=model_path), "tensorflow.lite"


class TFLiteClassifier:
    """Runs single-image or batch inference against a float32 or int8 .tflite file."""

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"TFLite model not found: {self.model_path}")

        self.interpreter, self.runtime_name = _create_interpreter(str(self.model_path))
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()[0]
        self.output_details = self.interpreter.get_output_details()[0]

        self.input_index: int = int(self.input_details["index"])
        self.output_index: int = int(self.output_details["index"])
        self.input_dtype: np.dtype = np.dtype(self.input_details["dtype"])
        self.output_dtype: np.dtype = np.dtype(self.output_details["dtype"])

        in_scale, in_zp = self.input_details.get("quantization", (0.0, 0))
        out_scale, out_zp = self.output_details.get("quantization", (0.0, 0))
        self.input_scale: float = float(in_scale)
        self.input_zero_point: int = int(in_zp)
        self.output_scale: float = float(out_scale)
        self.output_zero_point: int = int(out_zp)

    def quantization_metadata(self) -> Dict[str, Any]:
        """Return input/output dtype, scale, and zero-point for model_config.json."""
        return {
            "input_dtype": str(self.input_dtype),
            "input_scale": self.input_scale,
            "input_zero_point": self.input_zero_point,
            "output_dtype": str(self.output_dtype),
            "output_scale": self.output_scale,
            "output_zero_point": self.output_zero_point,
            "runtime": self.runtime_name,
        }

    def predict_one(self, image_float_0_255: np.ndarray) -> np.ndarray:
        """Predict 6-class probabilities for one (96, 96, 3) float32 [0, 255] image."""
        batch = np.expand_dims(image_float_0_255, axis=0)
        q_in = quantize_for_tflite(
            batch,
            input_scale=self.input_scale,
            input_zero_point=self.input_zero_point,
            input_dtype=self.input_dtype,
        )
        self.interpreter.set_tensor(self.input_index, q_in)
        self.interpreter.invoke()
        raw_out = self.interpreter.get_tensor(self.output_index)
        probs = dequantize_tflite_output(
            raw_out,
            output_scale=self.output_scale,
            output_zero_point=self.output_zero_point,
        )
        return probs[0]

    def predict_batch(self, images_float_0_255: np.ndarray) -> np.ndarray:
        """Run single-item loop inference (matching microcontroller 1-image execution)."""
        outputs = [self.predict_one(img) for img in images_float_0_255]
        return np.stack(outputs, axis=0)
