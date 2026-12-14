# EcoBin System Architecture

EcoBin is an end-to-end TinyML waste-sorting and bin-refusal simulator built for **SDG 12 (Responsible Consumption and Production)**. Everything runs locally on a laptop with zero external network calls at inference time, while keeping the trained model within M5Stack Fire V2.6 embedded constraints (`<= 3072 KB` flash budget, `<= 2048 KB` PSRAM activation budget, full-integer `int8`).

## End-to-End Pipeline (Mermaid)

```mermaid
flowchart TD
    A["TrashNet Dataset (2,527 images, 6 classes)"] --> B["ml/prepare_split.py (Stratified 70/15/15, seed=42)"]
    B --> C["ml/common/preprocess.py (160x160 RGB, EXIF-corrected, 0..255)"]
    C --> D["ml/common/augment.py (White-bg randomisation p=0.4, flip, jitter, blur, cutout)"]
    D --> E["ml/train.py + ml/common/qat.py (3-phase + FakeQuant8 QAT + distillation)"]
    E --> F["ml/export_tflite.py (float32 + full int8 TFLite w/ 360 calibrated images)"]
    F --> G["Selected Model: mobilenetv2_035 (798.60 KB, 375.0 KB peak RAM est.)"]
    G --> H["models/ecobin_model.tflite + ecobin_model_data.h + model_config.json"]
    F --> I["ml/evaluate.py (Test + own_photos + Val threshold sweep -> reports/results.json)"]

    J["Webcam (~3 FPS) or Uploaded Photo"] --> K["FastAPI Backend (app/main.py)"]
    H --> K
    C --> K
    K --> L["ai-edge-litert int8 Interpreter"]
    L --> M["ml/common/decision.py (Threshold 0.50 + Entropy Gate <= 0.85 + Bin Mapping)"]
    M --> N["Browser UI (app/static): LIVE + 3-Bin Simulator / UPLOAD / MODEL & RESULTS"]
```

## Module Breakdown

1. **Shared Preprocessing (`ml/common/preprocess.py`)**
   - Single source of truth used by training, evaluation, TFLite export, and the FastAPI backend.
   - Applies EXIF orientation correction, converts to `RGB`, resizes with bilinear resampling to `160×160×3` `float32` in `[0, 255]`, and provides `quantize_for_tflite` / `dequantize_tflite_output` using the exact int8 scale and zero-point from the TFLite model.
   - Contains **no** TensorFlow import so the web backend stays lightweight.

2. **Quantization-Aware Training (`ml/common/qat.py` & `ml/train.py`)**
   - Inserts straight-through 8-bit `FakeQuant8` layers at safe activation boundaries (`ReLU`/`ReLU6`, `Add`, `GlobalAveragePooling2D`, standalone `BatchNormalization`) so TFLite `Conv+BN+ReLU` fusion remains intact while weights and residual ranges adapt to `int8` rounding.
   - Uses 3-phase transfer learning for MobileNets (head warm-up, deep fine-tuning with BN adaptation + `AdamW` + `CosineDecay`, and QAT fine-tuning) plus knowledge distillation from `mobilenetv2_035` into `mobilenetv1_025` and `tiny_cnn`.

3. **Decision & Temporal Smoothing (`ml/common/decision.py` & `models/bins.json`)**
   - Maps the 6 TrashNet classes to 3 editable physical bins:
     - `paper_bin`: `paper`, `cardboard`
     - `containers_bin`: `plastic`, `metal`, `glass`
     - `general_waste`: `trash`
   - Applies a **confidence + Shannon entropy gate**: if `max(p) < threshold` (default `0.50`, tuned on validation) or normalized entropy `H(p)/ln(6) > 0.85`, returns `UNCERTAIN` so empty scenes or ambiguous objects never cause contamination.
   - Supports **Sort for me** mode and **Bin mode** (`ACCEPT` opens the matching bin lid; `REFUSE` keeps the bin closed and tells the user which bin to use).
   - Live mode averages the last `N` frames (default `5`) and requires `M` steady frames (default `3`) before changing the announced decision.

4. **Backend (`app/main.py`) & Runtime (`ml/common/tflite_runner.py`)**
   - Uses `ai-edge-litert` (`2.4.1`) to execute **only** `models/ecobin_model.tflite` (int8 input/output).
   - Validates image type (JPEG/PNG/WEBP) and size (`<= 10 MB`), runs inference strictly in RAM without writing user images to disk, and serves the static frontend.

5. **Microcontroller Port Artifacts (M5Stack Fire V2.6)**
   - `models/ecobin_model_data.h`: C byte-array header generated via Python (`ecobin_model_tflite[]`).
   - `models/model_config.json`: Canonical classes, `160×160×3` input size, input/output quantization scale & zero-point, bin mapping, and tuned threshold.
