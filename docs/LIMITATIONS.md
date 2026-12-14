# EcoBin Limitations & Honest Caveats

EcoBin is a TinyML prototype evaluated on TrashNet and laptop hardware prior to embedded M5Stack Fire V2.6 integration. Before relying on it in any physical smart-bin deployment, note the following real constraints:

## 1. Dataset & Domain-Shift Limits
- **White poster-board bias**: All 2,527 TrashNet images were photographed one item at a time centred on a clean white poster board (`512×384`). Real bins see cluttered desks, hands holding items, varying room lighting, shadows, and multiple items in view.
  - *Mitigation*: Training uses border-connected white-background randomisation (`p = 0.40`) alongside horizontal flip, rotation, zoom, colour jitter, mild blur, and gentle cutout.
  - *Real-world check*: `data/own_photos/` is currently empty (`0` user photos). Add 50–100 real photos there and re-run `python ml/evaluate.py` to measure the real-world domain-shift gap.
- **Only 6 material classes**: Organic/food waste, e-waste, batteries, textiles, multi-material packaging (e.g., coffee cups with plastic lining), and liquids are outside the label space and will be forced into one of the 6 classes unless caught by the confidence + entropy gate.
- **Class imbalance (`trash = 137` images)**: `trash` has only 137 images (20 in the test split) compared to 594 for `paper`. Using square-root damped class weights + label smoothing (`0.05`) + `160×160` QAT training, `mobilenetv2_035` (`int8`) reaches `80.0%` recall (`69.57%` precision, `0.7442` F1) on `trash` vs `85.39%` recall (`0.8588` F1) on `paper`.
- **Near-duplicate angles in TrashNet**: Because TrashNet contains multiple photos of the same physical object rotated slightly, a standard stratified split across images can overestimate accuracy compared to splitting by distinct physical object IDs (which TrashNet filenames do not uniquely group).

## 2. Empty-Scene Handling
- TrashNet has **no `"empty scene"` / `"background"` class**.
- Live webcam mode handles empty backgrounds via a **confidence + normalized Shannon entropy gate** (`confidence >= 0.50` and `H(p)/ln(6) <= 0.85`). While effective against flat uniform predictions, a textured wall or desk that happens to trigger `>= 50%` confidence in one class can still produce a false positive.

## 3. Quantization & Hardware Caveats
- **Quantization retention after QAT**: Earlier `96×96` post-training quantization dropped `mobilenetv2_035` from `78.68%` (float32) to `60.26%` (int8). After upgrading to `160×160` input, BatchNorm adaptation during fine-tuning, Phase-3 `FakeQuant8` Quantization-Aware Training, and 360-image mixed calibration, `mobilenetv2_035` achieves **`86.58%` float32 → `86.05%` int8** (`0.53%` drop, `93.16%` float-vs-int8 agreement) at `798.60 KB` flash and `375.0 KB` peak activation RAM estimate (well inside M5Stack Fire V2.6's 16 MB flash and 8 MB PSRAM).
- **First-order peak RAM estimate**: The reported `375.0 KB` peak activation memory is a first-order estimate (`max` of `input + output` activation tensor bytes across single TFLite ops in int8). Actual TFLite Micro arena usage depends on tensor lifetimes, scratch buffers, and interpreter metadata (and should be placed in PSRAM on ESP32).
- **Laptop CPU latency is NOT microcontroller latency**: The measured `13.753 ms` mean inference time runs on an x86-64 laptop CPU (`ai-edge-litert` + XNNPACK). On a classic ESP32 (M5Stack Fire V2.6) executing `29.76M` MACs, latency will be significantly higher (typically hundreds of milliseconds to ~1+ second depending on PSRAM access and ESP-NN / TFLite Micro optimization).
