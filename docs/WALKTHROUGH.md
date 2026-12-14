# EcoBin Implementation Walkthrough

This walkthrough records every phase executed, the exact commands run, and verified outputs/metrics from actual script executions.

---

## Phase 1 — Environment, Config & Data Pipeline

### Environment Check
- Default system `python` is Python `3.14.6` (no `tensorflow` wheels available on PyPI).
- Python `3.12.10` (`py -3.12`) is installed and supports both `tensorflow==2.21.0` and `ai-edge-litert==2.4.1` on Windows CPU.
- Created `.venv` on Python `3.12.10` and pinned dependencies into `requirements.txt`.

### Commands Run
```powershell
py -3.12 -m venv .venv
uv pip install --python .\.venv\Scripts\python.exe tensorflow ai-edge-litert fastapi uvicorn python-multipart scikit-learn pillow numpy matplotlib seaborn pytest httpx requests tqdm
uv pip freeze --python .\.venv\Scripts\python.exe | Out-File -Encoding ascii requirements.txt
.\.venv\Scripts\python.exe ml\download_data.py
.\.venv\Scripts\python.exe ml\prepare_split.py
```

### Verified Output (TrashNet Download & Stratified Splits)
- Source: Hugging Face `garythung/trashnet` (`dataset-resized.zip`, 42.8 MB).
- Verified class counts: `cardboard: 403`, `glass: 501`, `metal: 410`, `paper: 594`, `plastic: 482`, `trash: 137` (**Total: 2,527**).
- Stratified 70/15/15 split (`seed=42`): `train: 1768`, `val: 379`, `test: 380`.
- Inverse-frequency training class weights: `cardboard: 1.044917`, `glass: 0.841905`, `metal: 1.026713`, `paper: 0.708333`, `plastic: 0.874382`, `trash: 3.069444`.
- Created empty `data/own_photos/<class>/` directories + `data/own_photos/README.md`.

---

## Phase 2 — Candidate Model Training

### Commands Run
```powershell
.\.venv\Scripts\python.exe ml\train.py --model tiny_cnn
.\.venv\Scripts\python.exe ml\train.py --model mobilenetv1_025
.\.venv\Scripts\python.exe ml\train.py --model mobilenetv2_035
```

### Verified Output (CPU Training, seed=42, white-bg randomisation enabled)
| Candidate | Params | Train Time (s) | Best Val Loss | Best Val Acc | Learning Curve |
|---|---:|---:|---:|---:|---|
| `tiny_cnn` | 4,542 | 459.47 | 1.0713 | 0.5805 | `reports/figures/learning_curve_tiny_cnn.png` |
| `mobilenetv1_025` | 220,086 | 299.42 | 0.9056 | 0.6913 | `reports/figures/learning_curve_mobilenetv1_025.png` |
| `mobilenetv2_035` | 417,894 | 374.66 | 0.6534 | 0.7704 | `reports/figures/learning_curve_mobilenetv2_035.png` |

---

## Phase 3 — TinyML Export, Budget Check & Evaluation

### Commands Run
```powershell
.\.venv\Scripts\python.exe ml\export_tflite.py
.\.venv\Scripts\python.exe ml\evaluate.py
```

### Verified Output (`reports/results.json`)
- Hardware budget: int8 only, model file `<= 1024 KB`, first-order peak activation RAM `<= 256 KB`.
- Validation-tuned confidence threshold: `0.60`.

| Candidate | Int8 Size (KB) | Peak RAM Est. (KB) | Float32 Test Acc | Int8 Test Acc | Macro-F1 | Raw Bin Acc | False-Accept @ 0.60 | Float/Int8 Agree | Laptop Latency (ms) | Budget |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `tiny_cnn` | 16.94 | 90.0 | 0.5500 | 0.5526 | 0.5303 | 0.6737 | 0.0158 | 0.9737 | 1.825 | PASS |
| `mobilenetv1_025` | 312.96 | 54.0 | 0.6842 | 0.7053 | 0.6939 | 0.8632 | 0.0447 | 0.8632 | 1.657 | PASS |
| `mobilenetv2_035` | 636.41 | 135.0 | 0.7868 | 0.6026 | 0.5753 | 0.8447 | 0.0816 | 0.6711 | 1.698 | PASS |

- **Selected final model**: `mobilenetv1_025` (`models/ecobin_model.tflite`, `models/ecobin_model_data.h`, `models/model_config.json`) — smallest model meeting the budget with the highest int8 macro-F1 (`0.6939`) and bin-level accuracy (`0.8632`).
- **`data/own_photos/`**: currently empty (`0` images), awaiting user photos for real-world domain-shift evaluation.

---

## Phase 4 & Phase 5 — Backend, Frontend & Verification

### Artifacts Built
- FastAPI backend: `app/main.py` (`GET /api/health`, `GET /api/config`, `POST /api/predict`, `POST /api/predict_batch`, `GET /api/results`, plus `/`, `/static`, and `/reports/figures`). Inference runs strictly via `ai-edge-litert==2.4.1` on `models/ecobin_model.tflite` (`int8`).
- Plain HTML/CSS/JS frontend: `app/static/index.html`, `app/static/styles.css`, `app/static/app.js` (Live Webcam + 3-Bin Simulator, Upload + CSV Export, Model & Results + Limitations).
- One-command launchers: `run.bat` and `run.sh`.

---

## Phase 6 — Accuracy Upgrade, QAT & M5Stack Fire V2.6 Budget Alignment

### Upgrades Applied
- Upgraded shared input size from `96×96` to `160×160` (`ml/common/preprocess.py`, `app/static/index.html`, `app/static/app.js`).
- Updated hardware budget for M5Stack Fire V2.6 (`8 MB PSRAM`, `16 MB flash`): `<= 3072 KB` int8 size and `<= 2048 KB` first-order peak activation RAM (`ml/export_tflite.py`, `tests/test_ecobin.py`), with 360-image mixed `representative_dataset` calibration.
- Added `FakeQuant8` Quantization-Aware Training (`ml/common/qat.py`), scaled up `tiny_cnn` (`140,353` params, `ReLU6`), added `AdamW` + `CosineDecay` + label smoothing (`0.05`) + sqrt-damped class weights + knowledge distillation from `mobilenetv2_035` (`ml/train.py`).

### Commands Run
```powershell
.\.venv\Scripts\python.exe ml\train.py --model mobilenetv2_035
.\.venv\Scripts\python.exe ml\train.py --model mobilenetv1_025 --teacher models\candidates\mobilenetv2_035.keras
.\.venv\Scripts\python.exe ml\train.py --model tiny_cnn --epochs-p1 32 --epochs-qat 8 --teacher models\candidates\mobilenetv2_035.keras
.\.venv\Scripts\python.exe ml\export_tflite.py
.\.venv\Scripts\python.exe ml\evaluate.py
.\.venv\Scripts\python.exe -m pytest -v
```

### Verified Final Output (`reports/results.json`)
- Validation-tuned confidence threshold: `0.50`
- Selected final model: `mobilenetv2_035` (`models/ecobin_model.tflite`, `798.60 KB`, `375.0 KB` peak RAM est.)

| Candidate | Int8 Size (KB) | Peak RAM Est. (KB) | Float32 Test Acc | Int8 Test Acc | Macro-F1 | Raw Bin Acc | False-Accept @ 0.50 | Float/Int8 Agree | Laptop Latency (ms) | Budget |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `tiny_cnn` | 188.98 | 225.0 | 0.7763 | 0.7737 | 0.7624 | 0.8789 | 0.0605 | 0.9816 | 5.144 | PASS |
| `mobilenetv1_025` | 350.98 | 150.0 | 0.8105 | 0.7658 | 0.7458 | 0.9132 | 0.0447 | 0.8974 | 7.150 | PASS |
| **`mobilenetv2_035`** | **798.60** | **375.0** | **0.8658** | **0.8605** | **0.8474** | **0.9368** | **0.0237** | **0.9316** | **13.753** | **PASS** |

### Automated Tests (`pytest -v`)
Result: **6 passed, 1 warning in 34.94s**.

### Remaining Items Outside Automated Verification
1. **Live Webcam & Physical M5Stack Fire V2.6 Integration**: Webcam (`getUserMedia`) runs in browser and embedded M5Stack Fire V2.6 serial/TFLite Micro integration is deferred to the next hardware phase.
2. **Real-world `data/own_photos/` test**: `data/own_photos/<class>/` currently has `0` photos; add 50–100 real photos and re-run `.\.venv\Scripts\python.exe ml\evaluate.py` to populate real-world domain-shift metrics.


