"""
Training-only image augmentation for EcoBin, including white-background randomisation.

TrashNet was photographed on a clean white poster board, so models easily overfit
to white backgrounds. Border-connected white-background randomisation replaces
outer near-white pixels with varied colours, gradients, and coarse textures while
preserving white objects (like white paper) in the centre of the frame.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from scipy import ndimage


def randomize_white_background(
    arr: np.ndarray,
    rng: np.random.Generator,
    prob: float = 0.5,
) -> np.ndarray:
    """Replace border-connected near-white pixels with synthetic backgrounds.

    Args:
        arr: Float32 RGB image of shape (H, W, 3) in [0, 255].
        rng: NumPy random generator for reproducible augmentation.
        prob: Probability of applying background replacement.
    """
    if rng.random() >= prob:
        return arr

    h, w, _ = arr.shape
    min_ch = arr.min(axis=-1)
    max_ch = arr.max(axis=-1)
    # Near-white means bright across all channels with low colour saturation.
    near_white = (min_ch > 190.0) & ((max_ch - min_ch) < 42.0)

    # Keep only near-white regions connected to the image border so white paper
    # or bright reflections inside the object stay intact.
    labeled, _ = ndimage.label(near_white)
    border_ids = np.unique(
        np.concatenate(
            [
                labeled[0, :],
                labeled[-1, :],
                labeled[:, 0],
                labeled[:, -1],
            ]
        )
    )
    border_ids = border_ids[border_ids > 0]
    if len(border_ids) == 0:
        return arr

    bg_mask = np.isin(labeled, border_ids)
    coverage = float(bg_mask.mean())
    if coverage < 0.04 or coverage > 0.90:
        return arr

    mode = int(rng.integers(0, 3))
    if mode == 0:
        # Solid natural surface colour (table, floor, desk) + light camera grain.
        base_color = rng.uniform(25.0, 210.0, size=(1, 1, 3)).astype(np.float32)
        noise = rng.normal(0.0, 8.0, size=(h, w, 3)).astype(np.float32)
        bg = np.clip(base_color + noise, 0.0, 255.0)
    elif mode == 1:
        # Smooth lighting gradient across the background.
        c1 = rng.uniform(20.0, 200.0, size=(1, 1, 3)).astype(np.float32)
        c2 = rng.uniform(20.0, 200.0, size=(1, 1, 3)).astype(np.float32)
        alpha = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        if rng.random() < 0.5:
            alpha = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        bg = c1 * (1.0 - alpha) + c2 * alpha
        bg = np.clip(bg + rng.normal(0.0, 5.0, size=(h, w, 3)), 0.0, 255.0).astype(
            np.float32
        )
    else:
        # Coarse textured surface (upscaled 8x8 patch + fine sensor noise).
        coarse = rng.uniform(20.0, 220.0, size=(8, 8, 3)).astype(np.uint8)
        coarse_pil = Image.fromarray(coarse, mode="RGB").resize(
            (w, h), Image.Resampling.BILINEAR
        )
        bg = np.asarray(coarse_pil, dtype=np.float32)
        bg = np.clip(bg + rng.normal(0.0, 10.0, size=(h, w, 3)), 0.0, 255.0).astype(
            np.float32
        )

    return np.where(bg_mask[..., None], bg, arr).astype(np.float32)


def augment_image(
    arr: np.ndarray,
    rng: np.random.Generator,
    use_bg_randomization: bool = True,
    bg_prob: float = 0.4,
) -> np.ndarray:
    """Apply EcoBin training augmentations to a (H, W, 3) float32 [0, 255] image.

    Includes: white-background randomisation, horizontal flip, small rotation/zoom,
    brightness/contrast/colour jitter, mild blur, and gentle random erasing.
    """
    out = arr.copy()
    if use_bg_randomization:
        out = randomize_white_background(out, rng=rng, prob=bg_prob)

    pil = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
    w, h = pil.size

    # Horizontal flip (waste appearance is horizontally symmetric).
    if rng.random() < 0.5:
        pil = pil.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    # Rotation (-22 to +22 deg) and zoom (0.85x to 1.15x) using edge colour fill.
    if rng.random() < 0.65:
        angle = float(rng.uniform(-22.0, 22.0))
        border_px = np.asarray(pil)[0, 0].tolist()
        pil = pil.rotate(
            angle,
            resample=Image.Resampling.BILINEAR,
            fillcolor=tuple(int(v) for v in border_px),
        )
    if rng.random() < 0.55:
        scale = float(rng.uniform(0.85, 1.15))
        if scale > 1.0:
            # Zoom in by cropping centre and resizing back to (w, h).
            crop_w, crop_h = int(round(w / scale)), int(round(h / scale))
            x0 = int(rng.integers(0, max(1, w - crop_w + 1)))
            y0 = int(rng.integers(0, max(1, h - crop_h + 1)))
            pil = pil.crop((x0, y0, x0 + crop_w, y0 + crop_h)).resize(
                (w, h), Image.Resampling.BILINEAR
            )
        else:
            # Zoom out slightly by shrinking onto a muted border canvas.
            new_w, new_h = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
            small = pil.resize((new_w, new_h), Image.Resampling.BILINEAR)
            bg_val = tuple(int(v) for v in np.asarray(pil)[0, 0].tolist())
            canvas = Image.new("RGB", (w, h), bg_val)
            x0 = int(rng.integers(0, max(1, w - new_w + 1)))
            y0 = int(rng.integers(0, max(1, h - new_h + 1)))
            canvas.paste(small, (x0, y0))
            pil = canvas

    # Brightness, contrast, and colour saturation jitter (kept moderate to preserve material cues).
    if rng.random() < 0.75:
        pil = ImageEnhance.Brightness(pil).enhance(float(rng.uniform(0.80, 1.20)))
        pil = ImageEnhance.Contrast(pil).enhance(float(rng.uniform(0.80, 1.20)))
        pil = ImageEnhance.Color(pil).enhance(float(rng.uniform(0.80, 1.20)))

    # Mild Gaussian blur to mimic webcam softness / slight defocus.
    if rng.random() < 0.15:
        pil = pil.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 0.8))))

    out = np.asarray(pil, dtype=np.float32)

    # Gentle random erasing (cutout) so the model does not rely on one tiny patch.
    if rng.random() < 0.20:
        erase_h = int(rng.integers(max(8, h // 12), max(10, h // 6)))
        erase_w = int(rng.integers(max(8, w // 12), max(10, w // 6)))
        y0 = int(rng.integers(0, max(1, h - erase_h + 1)))
        x0 = int(rng.integers(0, max(1, w - erase_w + 1)))
        out[y0 : y0 + erase_h, x0 : x0 + erase_w, :] = rng.uniform(
            0.0, 255.0, size=(1, 1, 3)
        ).astype(np.float32)

    return out.astype(np.float32)
