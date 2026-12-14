"""
Shared image preprocessing for EcoBin.

This single module is used by training, evaluation, TFLite export, and the
FastAPI web backend so there is zero train/serve mismatch. It intentionally
uses only Pillow and NumPy (never TensorFlow) so the web server stays lightweight.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Tuple, Union

import numpy as np
from PIL import Image, ImageOps

# Fixed model input dimensions (Height, Width) and canonical alphabetical class order.
# 160x160 is an official MobileNetV1/V2 pretrained input size and fits comfortably
# within M5Stack Fire V2.6's 8 MB PSRAM and 16 MB flash.
IMG_HEIGHT: int = 160
IMG_WIDTH: int = 160
IMG_SIZE: Tuple[int, int] = (IMG_WIDTH, IMG_HEIGHT)
CLASSES: Tuple[str, ...] = (
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
)


def load_image_rgb(source: Union[str, Path, bytes, BinaryIO]) -> Image.Image:
    """Load an image from a path, raw bytes, or file-like object as RGB.

    Applies EXIF orientation correction first so smartphone photos taken in
    portrait mode are not rotated sideways during inference or evaluation.
    """
    if isinstance(source, (str, Path)):
        img = Image.open(source)
    elif isinstance(source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(source))
    else:
        img = Image.open(source)

    # Fix rotation from camera EXIF metadata, then force 3-channel RGB.
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def preprocess_pil(
    image: Image.Image,
    target_size: Tuple[int, int] = IMG_SIZE,
) -> np.ndarray:
    """Resize an RGB PIL image to (160, 160, 3) float32 in the range [0, 255].

    Rescaling to [-1, 1] or [0, 1] is performed inside each Keras model graph,
    so both training inputs and int8 quantized inputs share this raw [0, 255] stage.
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    if image.size != target_size:
        image = image.resize(target_size, Image.Resampling.BILINEAR)
    arr = np.asarray(image, dtype=np.float32)
    return arr


def preprocess_path(path: Union[str, Path]) -> np.ndarray:
    """Load and preprocess an image file path into shape (160, 160, 3) float32 [0, 255]."""
    img = load_image_rgb(path)
    return preprocess_pil(img)


def preprocess_bytes(data: bytes) -> np.ndarray:
    """Decode and preprocess raw image bytes into shape (160, 160, 3) float32 [0, 255]."""
    img = load_image_rgb(data)
    return preprocess_pil(img)


def quantize_for_tflite(
    batch_float: np.ndarray,
    input_scale: float,
    input_zero_point: int,
    input_dtype: np.dtype = np.dtype(np.int8),
) -> np.ndarray:
    """Quantize float32 [0, 255] image batch to the TFLite tensor's integer dtype.

    For full-integer int8 TFLite models, TensorFlow maps raw [0, 255] inputs
    using: q = round(real_value / scale + zero_point), clipped to [-128, 127].
    """
    dtype = np.dtype(input_dtype)
    if dtype == np.float32:
        return batch_float.astype(np.float32)

    q = np.round(batch_float / float(input_scale) + int(input_zero_point))
    if dtype == np.int8:
        return np.clip(q, -128, 127).astype(np.int8)
    if dtype == np.uint8:
        return np.clip(q, 0, 255).astype(np.uint8)
    raise ValueError(f"Unsupported TFLite input dtype: {dtype}")


def dequantize_tflite_output(
    raw_output: np.ndarray,
    output_scale: float,
    output_zero_point: int,
) -> np.ndarray:
    """Dequantize int8/uint8 TFLite softmax outputs back to normalized probabilities.

    Integer quantization can introduce tiny rounding drift; clipping negative
    values and renormalizing guarantees probabilities sum cleanly to 1.0.
    """
    if np.issubdtype(raw_output.dtype, np.floating):
        probs = raw_output.astype(np.float32)
    else:
        probs = (raw_output.astype(np.float32) - float(output_zero_point)) * float(
            output_scale
        )

    probs = np.clip(probs, 0.0, None)
    row_sums = probs.sum(axis=-1, keepdims=True)
    safe_sums = np.where(row_sums > 0.0, row_sums, 1.0)
    probs = probs / safe_sums
    return probs
