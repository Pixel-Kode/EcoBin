"""
Config-driven bin routing, confidence/entropy gating, and live smoothing logic.

Reads bin mappings and thresholds from models/bins.json so waste routing rules
can be changed without touching Python or JavaScript code.
"""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence

import numpy as np


DEFAULT_BINS_PATH = Path(__file__).resolve().parents[2] / "models" / "bins.json"


def load_bins_config(path: Optional[UnionPath] = None) -> Dict[str, Any]:
    """Load bin mapping, threshold, and smoothing configuration from JSON."""
    target = Path(path) if path is not None else DEFAULT_BINS_PATH
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


# Simple type alias compatible across Python 3.12+.
UnionPath = str | Path


def build_class_to_bin_map(bins_map: Dict[str, List[str]]) -> Dict[str, str]:
    """Invert {bin_name: [classes]} into {class_name: bin_name}."""
    mapping: Dict[str, str] = {}
    for bin_name, class_list in bins_map.items():
        for cls_name in class_list:
            mapping[cls_name] = bin_name
    return mapping


def normalized_entropy(probs: Sequence[float] | np.ndarray) -> float:
    """Compute normalized Shannon entropy H(p) / ln(K) in [0.0, 1.0].

    Values close to 1.0 mean the model is nearly uniform across all classes
    (typical of an empty desk/wall or unrecognizable scene).
    """
    arr = np.asarray(probs, dtype=np.float64)
    k = len(arr)
    if k <= 1:
        return 0.0
    arr = np.clip(arr, 1e-12, 1.0)
    arr = arr / arr.sum()
    entropy = -float(np.sum(arr * np.log(arr)))
    return float(entropy / np.log(k))


def decide_item(
    probs: Sequence[float] | np.ndarray,
    config: Dict[str, Any],
    threshold: Optional[float] = None,
    selected_bin: Optional[str] = None,
    max_entropy_ratio: Optional[float] = None,
) -> Dict[str, Any]:
    """Turn a 6-class probability vector into a bin decision (ACCEPT/REFUSE/UNCERTAIN).

    Args:
        probs: 1D array of class probabilities matching config["classes"].
        config: Loaded bins.json dictionary.
        threshold: Minimum confidence required to commit to a bin.
        selected_bin: If None or "sort", operates in "Sort for me" mode and
            returns ACCEPT for whichever bin matches the predicted class. If set
            to a bin key (e.g. "paper_bin"), simulates that specific physical bin:
            ACCEPT if predicted bin == selected_bin, else REFUSE.
        max_entropy_ratio: Optional upper limit on normalized Shannon entropy to
            reject flat/empty-scene predictions as UNCERTAIN.
    """
    classes: List[str] = config["classes"]
    bins_map: Dict[str, List[str]] = config["bins"]
    bin_labels: Dict[str, str] = config.get("bin_labels", {})
    class_to_bin = build_class_to_bin_map(bins_map)

    eff_threshold = (
        float(threshold)
        if threshold is not None
        else float(config.get("default_threshold", 0.6))
    )
    eff_entropy_max = (
        float(max_entropy_ratio)
        if max_entropy_ratio is not None
        else float(config.get("max_entropy_ratio", 0.85))
    )

    arr = np.asarray(probs, dtype=np.float32).reshape(-1)
    if len(arr) != len(classes):
        raise ValueError(
            f"Expected {len(classes)} class probabilities, got {len(arr)}."
        )

    top_idx = int(np.argmax(arr))
    top_class = classes[top_idx]
    confidence = float(arr[top_idx])
    entropy_ratio = normalized_entropy(arr)

    mode = "sort" if not selected_bin or selected_bin == "sort" else selected_bin
    if mode != "sort" and mode not in bins_map:
        raise ValueError(f"Unknown bin '{mode}'. Valid bins: {list(bins_map.keys())}")

    # Confidence + entropy gate handles low-confidence items and empty scenes.
    if confidence < eff_threshold or entropy_ratio > eff_entropy_max:
        reason = (
            "Low confidence or unclear/empty scene — hold the item closer and try again."
            if entropy_ratio > eff_entropy_max
            else f"Confidence {confidence:.0%} is below threshold {eff_threshold:.0%} — hold the item closer / try again."
        )
        return {
            "top_class": top_class,
            "confidence": confidence,
            "entropy_ratio": entropy_ratio,
            "correct_bin": None,
            "correct_bin_label": "Uncertain",
            "selected_bin": mode,
            "decision": "UNCERTAIN",
            "lid_open": False,
            "message": reason,
            "probabilities": {cls: float(p) for cls, p in zip(classes, arr)},
        }

    correct_bin = class_to_bin[top_class]
    correct_label = bin_labels.get(correct_bin, correct_bin)

    if mode == "sort":
        decision = "ACCEPT"
        lid_open = True
        message = f"Sort into {correct_label} ({top_class}, {confidence:.0%})."
    elif correct_bin == mode:
        decision = "ACCEPT"
        lid_open = True
        message = f"Accepted: {top_class} belongs in {correct_label}."
    else:
        decision = "REFUSE"
        lid_open = False
        selected_label = bin_labels.get(mode, mode)
        message = (
            f"Refused by {selected_label}: {top_class} belongs in {correct_label}."
        )

    return {
        "top_class": top_class,
        "confidence": confidence,
        "entropy_ratio": entropy_ratio,
        "correct_bin": correct_bin,
        "correct_bin_label": correct_label,
        "selected_bin": mode,
        "decision": decision,
        "lid_open": lid_open,
        "message": message,
        "probabilities": {cls: float(p) for cls, p in zip(classes, arr)},
    }


class LiveDecisionSmoother:
    """Temporal smoother for webcam mode: averages N frames and requires M steady frames."""

    def __init__(
        self,
        config: Dict[str, Any],
        window_size_n: Optional[int] = None,
        stability_frames_m: Optional[int] = None,
    ) -> None:
        self.config = config
        smooth_cfg = config.get("live_smoothing", {})
        self.window_size_n = int(
            window_size_n
            if window_size_n is not None
            else smooth_cfg.get("window_size_n", 5)
        )
        self.stability_frames_m = int(
            stability_frames_m
            if stability_frames_m is not None
            else smooth_cfg.get("stability_frames_m", 3)
        )
        if self.window_size_n < 1 or self.stability_frames_m < 1:
            raise ValueError("window_size_n and stability_frames_m must be >= 1.")

        self._prob_buffer: Deque[np.ndarray] = deque(maxlen=self.window_size_n)
        self._recent_keys: Deque[tuple[str, Optional[str]]] = deque(
            maxlen=self.stability_frames_m
        )
        self._stable_result: Optional[Dict[str, Any]] = None

    def reset(self) -> None:
        """Clear frame history (e.g. when camera stops or bin mode changes)."""
        self._prob_buffer.clear()
        self._recent_keys.clear()
        self._stable_result = None

    def update(
        self,
        probs: Sequence[float] | np.ndarray,
        threshold: Optional[float] = None,
        selected_bin: Optional[str] = None,
        max_entropy_ratio: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Push one frame's probabilities and return the smoothed, stabilized decision."""
        arr = np.asarray(probs, dtype=np.float32).reshape(-1)
        self._prob_buffer.append(arr)

        # Average probabilities over the last N frames to damp single-frame noise.
        mean_probs = np.mean(np.stack(list(self._prob_buffer), axis=0), axis=0)
        raw_decision = decide_item(
            mean_probs,
            config=self.config,
            threshold=threshold,
            selected_bin=selected_bin,
            max_entropy_ratio=max_entropy_ratio,
        )

        # Track whether (decision, correct_bin) stayed identical for M frames.
        key = (raw_decision["decision"], raw_decision["correct_bin"])
        self._recent_keys.append(key)

        is_stable = (
            len(self._recent_keys) == self.stability_frames_m
            and len(set(self._recent_keys)) == 1
        )

        if is_stable:
            self._stable_result = raw_decision
            result = dict(raw_decision)
            result["stabilized"] = True
        elif self._stable_result is not None:
            # Hold previous stable announcement until M consecutive frames agree on a change.
            result = dict(self._stable_result)
            result["probabilities"] = raw_decision["probabilities"]
            result["top_class"] = raw_decision["top_class"]
            result["confidence"] = raw_decision["confidence"]
            result["stabilized"] = False
        else:
            # Not yet stabilized on startup: stay UNCERTAIN so the bin lid stays shut.
            result = dict(raw_decision)
            result["decision"] = "UNCERTAIN"
            result["lid_open"] = False
            result["correct_bin"] = None
            result["correct_bin_label"] = "Stabilizing..."
            result["message"] = (
                f"Stabilizing ({len(self._recent_keys)}/{self.stability_frames_m} frames)..."
            )
            result["stabilized"] = False

        result["frames_buffered"] = len(self._prob_buffer)
        return result
