"""
Automated test suite for EcoBin:
  1. Shared preprocessing shape, dtype, range, and int8 quant/dequant helpers.
  2. Decision logic (threshold, entropy gate, Bin mode ACCEPT/REFUSE, Sort mode,
     and LiveDecisionSmoother N-frame averaging + M-frame stability).
  3. Final int8 TFLite model loading & float32 vs int8 test-set agreement.
  4. FastAPI endpoints (/api/health, /api/config, /api/predict for 1 sample per class,
     /api/predict_batch, /api/results, invalid upload validation).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.main import app
from ml.common.decision import LiveDecisionSmoother, decide_item, load_bins_config
from ml.common.preprocess import (
    CLASSES,
    IMG_HEIGHT,
    IMG_WIDTH,
    dequantize_tflite_output,
    preprocess_path,
    quantize_for_tflite,
)
from ml.common.tflite_runner import TFLiteClassifier


def _sample_image_for_class(cls_name: str) -> Path:
    cls_dir = REPO_ROOT / "data" / "raw" / cls_name
    imgs = sorted(p for p in cls_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    assert imgs, f"No sample images found in {cls_dir}"
    return imgs[0]


def test_preprocess_shape_and_range() -> None:
    sample = _sample_image_for_class("cardboard")
    arr = preprocess_path(sample)
    assert arr.shape == (IMG_HEIGHT, IMG_WIDTH, 3)
    assert arr.dtype == np.float32
    assert float(arr.min()) >= 0.0
    assert float(arr.max()) <= 255.0

    q = quantize_for_tflite(
        np.expand_dims(arr, axis=0),
        input_scale=1.0,
        input_zero_point=-128,
        input_dtype=np.dtype(np.int8),
    )
    assert q.shape == (1, IMG_HEIGHT, IMG_WIDTH, 3)
    assert q.dtype == np.int8

    probs = dequantize_tflite_output(
        np.array([[100, -100, -120, -120, -120, -120]], dtype=np.int8),
        output_scale=1.0 / 255.0,
        output_zero_point=-128,
    )
    assert probs.shape == (1, 6)
    assert np.isclose(float(probs.sum()), 1.0, atol=1e-5)


def test_decision_logic_threshold_and_bin_mode() -> None:
    cfg = load_bins_config()

    # High-confidence paper -> ACCEPT at paper_bin, REFUSE at containers_bin.
    paper_probs = [0.02, 0.02, 0.02, 0.88, 0.04, 0.02]
    d_accept = decide_item(paper_probs, cfg, threshold=0.60, selected_bin="paper_bin")
    assert d_accept["top_class"] == "paper"
    assert d_accept["correct_bin"] == "paper_bin"
    assert d_accept["decision"] == "ACCEPT"
    assert d_accept["lid_open"] is True

    d_refuse = decide_item(paper_probs, cfg, threshold=0.60, selected_bin="containers_bin")
    assert d_refuse["decision"] == "REFUSE"
    assert d_refuse["lid_open"] is False
    assert d_refuse["correct_bin"] == "paper_bin"

    d_sort = decide_item(paper_probs, cfg, threshold=0.60, selected_bin="sort")
    assert d_sort["decision"] == "ACCEPT"
    assert d_sort["correct_bin"] == "paper_bin"

    # Low-confidence / nearly uniform (empty scene) -> UNCERTAIN.
    ambiguous = [0.22, 0.18, 0.16, 0.16, 0.15, 0.13]
    d_uncertain = decide_item(ambiguous, cfg, threshold=0.60, selected_bin="paper_bin")
    assert d_uncertain["decision"] == "UNCERTAIN"
    assert d_uncertain["lid_open"] is False


def test_live_smoother_n_avg_and_m_stability() -> None:
    cfg = load_bins_config()
    smoother = LiveDecisionSmoother(cfg, window_size_n=5, stability_frames_m=3)

    plastic_frame = [0.02, 0.03, 0.03, 0.02, 0.87, 0.03]
    paper_frame = [0.02, 0.02, 0.02, 0.88, 0.04, 0.02]

    # First 2 frames are not yet stable across M=3 frames -> UNCERTAIN.
    r1 = smoother.update(plastic_frame, threshold=0.60, selected_bin="containers_bin")
    r2 = smoother.update(plastic_frame, threshold=0.60, selected_bin="containers_bin")
    assert r1["stabilized"] is False and r1["decision"] == "UNCERTAIN"
    assert r2["stabilized"] is False and r2["decision"] == "UNCERTAIN"

    # Frame 3 keeps containers_bin steady for M=3 frames -> stabilized ACCEPT.
    r3 = smoother.update(plastic_frame, threshold=0.60, selected_bin="containers_bin")
    assert r3["stabilized"] is True
    assert r3["decision"] == "ACCEPT"
    assert r3["correct_bin"] == "containers_bin"

    # A single stray paper frame should NOT immediately flip the stable decision.
    r4 = smoother.update(paper_frame, threshold=0.60, selected_bin="containers_bin")
    assert r4["decision"] == "ACCEPT"


def test_int8_model_loads_and_matches_budget() -> None:
    from ml.export_tflite import MAX_MODEL_SIZE_KB

    model_path = REPO_ROOT / "models" / "ecobin_model.tflite"
    assert model_path.is_file(), "Final models/ecobin_model.tflite missing."
    assert model_path.stat().st_size <= int(MAX_MODEL_SIZE_KB * 1024)

    runner = TFLiteClassifier(model_path)
    assert runner.input_dtype == np.int8
    assert runner.output_dtype == np.int8

    sample = preprocess_path(_sample_image_for_class("glass"))
    probs = runner.predict_one(sample)
    assert probs.shape == (len(CLASSES),)
    assert np.isclose(float(probs.sum()), 1.0, atol=1e-3)


def test_float_vs_int8_agreement_in_results() -> None:
    results_path = REPO_ROOT / "reports" / "results.json"
    assert results_path.is_file(), "reports/results.json missing."
    data = json.loads(results_path.read_text(encoding="utf-8"))
    selected = next(c for c in data["candidates"] if c["name"] == data["selected_model"])
    assert selected["budget_check"]["meets_all"] is True
    assert selected["float_vs_int8_agreement"] >= 0.85


def test_api_predict_all_classes_and_validation() -> None:
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True

        cfg_resp = client.get("/api/config")
        assert cfg_resp.status_code == 200
        assert cfg_resp.json()["classes"] == list(CLASSES)

        for cls_name in CLASSES:
            sample = _sample_image_for_class(cls_name)
            with sample.open("rb") as f:
                resp = client.post(
                    "/api/predict",
                    files={"file": (sample.name, f, "image/jpeg")},
                    data={"selected_bin": "sort", "threshold": "0.50"},
                )
            assert resp.status_code == 200
            payload = resp.json()
            assert payload["top_class"] in CLASSES
            assert 0.0 <= payload["confidence"] <= 1.0
            assert payload["decision"] in {"ACCEPT", "REFUSE", "UNCERTAIN"}
            assert set(payload["probabilities"].keys()) == set(CLASSES)
            assert payload["inference_ms"] >= 0.0

        # Invalid file extension should be rejected with 400.
        bad = client.post(
            "/api/predict",
            files={"file": ("bad.txt", b"not an image", "text/plain")},
        )
        assert bad.status_code == 400

        res_resp = client.get("/api/results")
        assert res_resp.status_code == 200
        assert "selected_model" in res_resp.json()

        # Verify static frontend, figures, and /api/predict_batch in Bin mode.
        assert client.get("/").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/reports/figures/confusion_matrix.png").status_code == 200
        assert client.get("/reports/figures/threshold_sweep.png").status_code == 200

        opened = []
        try:
            files_payload = []
            for cls_name in CLASSES:
                sample = _sample_image_for_class(cls_name)
                f = sample.open("rb")
                opened.append(f)
                files_payload.append(("files", (sample.name, f, "image/jpeg")))

            batch_resp = client.post(
                "/api/predict_batch",
                files=files_payload,
                data={"selected_bin": "paper_bin", "threshold": "0.50"},
            )
            assert batch_resp.status_code == 200
            batch_data = batch_resp.json()
            assert batch_data["summary"]["total"] == len(CLASSES)
            assert len(batch_data["items"]) == len(CLASSES)
        finally:
            for f in opened:
                f.close()


def test_serial_bridge_formatting_and_endpoints() -> None:
    from app.serial_bridge import format_esp32_message

    msg = format_esp32_message("accept", "plastic", 0.924, "Containers Bin")
    assert msg == "ACCEPT|plastic|92|Containers Bin\n"

    with TestClient(app) as client:
        st = client.get("/api/hardware/status")
        assert st.status_code == 200
        payload = st.json()
        assert "connected" in payload
        assert "available_ports" in payload

        notify = client.post(
            "/api/hardware/notify",
            data={
                "decision": "ACCEPT",
                "top_class": "plastic",
                "confidence": "0.92",
                "correct_bin_label": "Containers Bin",
            },
        )
        assert notify.status_code == 200
        assert "sent" in notify.json()
