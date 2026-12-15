"""
EcoBin FastAPI backend serving both the REST API and static frontend.

Runs inference strictly through the quantized int8 TFLite model
(models/ecobin_model.tflite) via ai-edge-litert (lightweight runtime) and
uses the shared ml/common/preprocess.py and ml/common/decision.py modules.
All processing stays strictly local in RAM: no images are saved or uploaded.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.serial_bridge import SerialBridge
from ml.common.decision import decide_item, load_bins_config
from ml.common.preprocess import preprocess_bytes
from ml.common.tflite_runner import TFLiteClassifier

MODEL_PATH = REPO_ROOT / "models" / "ecobin_model.tflite"
MODEL_CONFIG_PATH = REPO_ROOT / "models" / "model_config.json"
RESULTS_PATH = REPO_ROOT / "reports" / "results.json"
FIGURES_DIR = REPO_ROOT / "reports" / "figures"
STATIC_DIR = Path(__file__).resolve().parent / "static"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_MIME_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "application/octet-stream",
}
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB per image
MAX_BATCH_FILES = 50


class AppState:
    """Holds the lazily loaded int8 TFLite classifier, config, and optional ESP32 serial bridge."""

    def __init__(self) -> None:
        self.classifier: Optional[TFLiteClassifier] = None
        self.load_error: Optional[str] = None
        self.config: Dict[str, Any] = load_bins_config()
        self.serial_bridge = SerialBridge(baudrate=115200)
        self.reload_model()

    def reload_model(self) -> None:
        if MODEL_CONFIG_PATH.is_file():
            with MODEL_CONFIG_PATH.open("r", encoding="utf-8") as f:
                self.config = json.load(f)
        else:
            self.config = load_bins_config()

        if MODEL_PATH.is_file():
            try:
                self.classifier = TFLiteClassifier(MODEL_PATH)
                self.load_error = None
            except Exception as exc:  # pragma: no cover - defensive runtime guard
                self.classifier = None
                self.load_error = str(exc)
        else:
            self.classifier = None
            self.load_error = (
                "Quantized model models/ecobin_model.tflite not found. "
                "Run ml/train.py and ml/export_tflite.py first."
            )


state = AppState()

app = FastAPI(
    title="EcoBin TinyML Waste Classifier",
    description="Local int8 TFLite waste sorting & bin-refusal simulator (SDG 12).",
    version="1.0.0",
)

if FIGURES_DIR.is_dir():
    app.mount("/reports/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _validate_upload(upload: UploadFile, raw_bytes: bytes) -> None:
    """Ensure uploaded payload is a valid, reasonably sized image."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image '{upload.filename}' exceeds 10 MB limit.",
        )

    suffix = Path(upload.filename or "").suffix.lower()
    content_type = (upload.content_type or "").lower()
    if suffix and suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{suffix}'. Allowed: JPEG, PNG, WEBP.",
        )
    if content_type and content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported content type '{content_type}'. Allowed: JPEG, PNG, WEBP.",
        )


def _predict_bytes(
    raw_bytes: bytes,
    threshold: Optional[float],
    selected_bin: Optional[str],
    max_entropy_ratio: Optional[float],
) -> Dict[str, Any]:
    """Preprocess image bytes in memory and run int8 TFLite inference."""
    if state.classifier is None:
        raise HTTPException(
            status_code=503,
            detail=state.load_error or "Model is not loaded.",
        )

    try:
        img_arr = preprocess_bytes(raw_bytes)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not decode image: {exc}",
        ) from exc

    t0 = time.perf_counter()
    probs = state.classifier.predict_one(img_arr)
    inference_ms = (time.perf_counter() - t0) * 1000.0

    try:
        decision = decide_item(
            probs,
            config=state.config,
            threshold=threshold,
            selected_bin=selected_bin,
            max_entropy_ratio=max_entropy_ratio,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    decision["inference_ms"] = round(float(inference_ms), 3)
    decision["runtime"] = state.classifier.runtime_name
    return decision


@app.get("/")
def serve_index() -> FileResponse:
    """Serve the plain HTML/CSS/JS frontend."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    """Report backend readiness, runtime library, and loaded int8 model info."""
    if state.classifier is None and MODEL_PATH.is_file():
        state.reload_model()
    loaded = state.classifier is not None
    return {
        "status": "ok" if loaded else "model_missing",
        "model_loaded": loaded,
        "selected_model": state.config.get("selected_model"),
        "runtime": state.classifier.runtime_name if loaded else None,
        "input_dtype": str(state.classifier.input_dtype) if loaded else None,
        "output_dtype": str(state.classifier.output_dtype) if loaded else None,
        "error": state.load_error,
    }


@app.get("/api/config")
def api_config() -> Dict[str, Any]:
    """Return active classes, bin mapping, threshold, and live smoothing defaults."""
    if MODEL_CONFIG_PATH.is_file():
        with MODEL_CONFIG_PATH.open("r", encoding="utf-8") as f:
            state.config = json.load(f)
    return state.config


@app.post("/api/predict")
async def api_predict(
    file: UploadFile = File(...),
    threshold: Optional[float] = Form(None),
    selected_bin: Optional[str] = Form(None),
    max_entropy_ratio: Optional[float] = Form(None),
) -> Dict[str, Any]:
    """Classify one uploaded or webcam-captured image using the int8 TFLite model."""
    raw_bytes = await file.read()
    _validate_upload(file, raw_bytes)
    result = _predict_bytes(raw_bytes, threshold, selected_bin, max_entropy_ratio)
    result["filename"] = file.filename
    return result


@app.post("/api/predict_batch")
async def api_predict_batch(
    files: List[UploadFile] = File(...),
    threshold: Optional[float] = Form(None),
    selected_bin: Optional[str] = Form(None),
    max_entropy_ratio: Optional[float] = Form(None),
) -> Dict[str, Any]:
    """Classify multiple uploaded images and return per-item + session summary counts."""
    if not files:
        raise HTTPException(status_code=400, detail="No image files provided.")
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Batch exceeds maximum of {MAX_BATCH_FILES} images.",
        )

    items: List[Dict[str, Any]] = []
    counts = {"ACCEPT": 0, "REFUSE": 0, "UNCERTAIN": 0}
    total_ms = 0.0

    for upload in files:
        raw_bytes = await upload.read()
        _validate_upload(upload, raw_bytes)
        res = _predict_bytes(raw_bytes, threshold, selected_bin, max_entropy_ratio)
        res["filename"] = upload.filename
        counts[res["decision"]] = counts.get(res["decision"], 0) + 1
        total_ms += float(res["inference_ms"])
        items.append(res)

    return {
        "items": items,
        "summary": {
            "total": len(items),
            "accepted": counts["ACCEPT"],
            "refused": counts["REFUSE"],
            "uncertain": counts["UNCERTAIN"],
        },
        "total_inference_ms": round(total_ms, 3),
    }


@app.get("/api/results")
def api_results() -> JSONResponse:
    """Serve verified evaluation numbers from reports/results.json."""
    if not RESULTS_PATH.is_file():
        raise HTTPException(
            status_code=404,
            detail="reports/results.json not found. Run ml/evaluate.py first.",
        )
    with RESULTS_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return JSONResponse(content=data)


@app.get("/api/hardware/status")
def api_hardware_status() -> Dict[str, Any]:
    """Return ESP32 USB-C serial connection state and available COM ports."""
    return state.serial_bridge.status()


@app.post("/api/hardware/connect")
def api_hardware_connect(port: Optional[str] = Form(None)) -> Dict[str, Any]:
    """Connect to the M5Stack Fire V2.6 over USB-C Serial (auto-detects CH9102)."""
    ok = state.serial_bridge.connect(port=port or None)
    status = state.serial_bridge.status()
    status["ok"] = ok
    if ok:
        state.serial_bridge.send_decision(
            "WAIT", "-", 0.0, "Waiting for webcam...", force=True
        )
    return status


@app.post("/api/hardware/disconnect")
def api_hardware_disconnect() -> Dict[str, Any]:
    """Disconnect the M5Stack Fire serial bridge (frees the COM port for Arduino IDE)."""
    state.serial_bridge.disconnect()
    return state.serial_bridge.status()


@app.post("/api/hardware/notify")
def api_hardware_notify(
    decision: str = Form(...),
    top_class: str = Form("-"),
    confidence: float = Form(0.0),
    correct_bin_label: str = Form("Hold item closer"),
    force: bool = Form(False),
) -> Dict[str, Any]:
    """Forward a stabilized decision to the M5Stack Fire screen and RGB LEDs."""
    sent = state.serial_bridge.send_decision(
        decision=decision,
        top_class=top_class,
        confidence=confidence,
        correct_bin_label=correct_bin_label,
        force=force,
    )
    status = state.serial_bridge.status()
    status["sent"] = sent
    return status
