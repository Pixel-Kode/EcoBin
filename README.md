# EcoBin — "A Bin That Refuses the Wrong Waste" (SDG 12 • TinyML)

EcoBin is a local TinyML waste-sorting web application and smart-bin simulator designed for **UN SDG 12 (Responsible Consumption and Production)**. A user either holds waste items in front of a laptop webcam (**Live** mode) or uploads photos (**Upload** mode). An **int8-quantized TensorFlow Lite** model classifies the item into one of 6 materials (`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`) and routes it to:

- **Paper & Cardboard Bin** (`paper`, `cardboard`)
- **Containers Bin** (`plastic`, `metal`, `glass`)
- **General Waste Bin** (`trash`)

In **Bin mode**, EcoBin simulates standing at one specific physical bin: it **OPENS (`ACCEPT`)** only for items belonging to that bin, **REFUSES (`REFUSE`)** wrong items while telling the user the correct bin, and returns **`UNCERTAIN`** when confidence is below threshold (`0.50`) or normalized Shannon entropy is high (`> 0.85`, e.g., empty webcam background).

---

## TinyML Hardware Budget & Final Model Justification

EcoBin is sized and validated for **M5Stack Fire V2.6** (classic ESP32 dual-core, **8 MB PSRAM**, **16 MB flash**, PSRAM enabled) while keeping the model lightweight:
- **Model file size**: `<= 3072 KB` (`3 MB` budget inside 16 MB flash; selected model is `< 1 MB` at `798.60 KB`)
- **Peak activation memory**: `<= 2048 KB` (`2 MB` budget inside 8 MB PSRAM; first-order op-level `input + output` estimate in `int8`)
- **Quantization**: Full-integer **int8 input and int8 output** (no float32 or Keras inference in the app)

### Verified Model Comparison (TrashNet Held-Out Test Set, 380 images, `160×160` RGB)

All numbers below come directly from [reports/results.json](reports/results.json):

| Candidate | Params | MACs | Int8 Size (KB) | Peak RAM Est. (KB) | Float32 Test Acc | Int8 Test Acc | Macro-F1 (Int8) | Raw Bin Acc | False-Accept @ 0.50 | Float/Int8 Agree | Laptop Latency* | Budget |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `tiny_cnn` | 140,353 | 23,823,040 | 188.98 | 225.0 | 77.63% | 77.37% | 0.7624 | 87.89% | 6.05% | 98.16% | 5.144 ms | PASS |
| `mobilenetv1_025` | 252,685 | 20,836,736 | 350.98 | 150.0 | 81.05% | 76.58% | 0.7458 | 91.32% | 4.47% | 89.74% | 7.150 ms | PASS |
| **`mobilenetv2_035` (Selected)** | **575,526** | **29,759,408** | **798.60** | **375.0** | **86.58%** | **86.05%** | **0.8474** | **93.68%** | **2.37%** | **93.16%** | **13.753 ms** | **PASS** |

*\*Laptop CPU latency (`ai-edge-litert` + XNNPACK), **not** microcontroller latency.*

**Why `mobilenetv2_035` was selected:**
1. **Highest int8 accuracy & lowest contamination**: Achieves **`86.05%`** int8 test accuracy, **`0.8474`** macro-F1, **`93.68%`** raw bin-level accuracy (**`97.42%`** on decided items at threshold `0.50` with `91.84%` coverage), and only **`2.37%`** false-accept contamination.
2. **Protected against quantization drop via QAT**: Upgrading resolution to `160×160`, adapting BatchNorm in Phase 2, and applying Phase 3 **Quantization-Aware Training (`FakeQuant8`)** reduced the float32→int8 drop to just **0.53 percentage points** (`86.58% → 86.05%`, `93.16%` agreement).
3. **Fits comfortably within hardware limits**: At `798.60 KB` int8 size and `375.0 KB` first-order peak activation RAM estimate, it fits well inside M5Stack Fire V2.6's 16 MB flash and 8 MB PSRAM (and even under 1 MB).

---

## Setup & Commands (In Order)

> **Python version note**: `tensorflow==2.21.0` does not yet publish wheels for Python 3.14 on Windows. Use **Python 3.12** inside `.venv` (pinned in `requirements.txt`).

### 1. Install dependencies
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Download TrashNet & prepare stratified 70/15/15 splits
```powershell
.\.venv\Scripts\python.exe ml\download_data.py
.\.venv\Scripts\python.exe ml\prepare_split.py
```

### 3. Train the three candidate models (with QAT & knowledge distillation)
```powershell
.\.venv\Scripts\python.exe ml\train.py --model mobilenetv2_035
.\.venv\Scripts\python.exe ml\train.py --model mobilenetv1_025 --teacher models\candidates\mobilenetv2_035.keras
.\.venv\Scripts\python.exe ml\train.py --model tiny_cnn --epochs-p1 32 --epochs-qat 8 --teacher models\candidates\mobilenetv2_035.keras
```
*(Optional white-background ablation: add `--no-bg-rand --tag nobg` to compare without white-background randomisation.)*

### 4. Export float32 & int8 TFLite models + C header + config
```powershell
.\.venv\Scripts\python.exe ml\export_tflite.py
```
Generates `models/ecobin_model.tflite`, `models/ecobin_model_data.h`, and `models/model_config.json`.

### 5. Evaluate & generate `reports/results.json` + plots
```powershell
.\.venv\Scripts\python.exe ml\evaluate.py
```
If you add 50–100 real-world photos to `data/own_photos/<class>/`, re-run `ml/evaluate.py` to populate the **Real-World Test** section automatically.

### 6. Run the web application (one command)
- **Windows**: `.\run.bat` (or `run.bat` in CMD)
- **Linux/macOS**: `./run.sh`

Then open `http://127.0.0.1:8000` in your browser.

### 7. Run automated tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Known Limitations (Summary)
- **White-background bias & domain shift**: TrashNet images were photographed on a white poster board (`512×384`). Even with white-background randomisation during training, cluttered desks, hands, and dim room lighting degrade real-world accuracy.
- **Real-world gap (`data/own_photos/`)**: Currently `0` user photos are in `data/own_photos/<class>/`, so real-world domain-shift metrics have not yet been measured on your camera/environment.
- **Small `trash` class (137 images)** & **6-class closed set**: Food waste, liquids, and e-waste are outside the 6 classes.
- **No empty-scene class**: Live mode uses a confidence (`0.50`) + normalized entropy (`0.85`) gate to stay `UNCERTAIN` on blank backgrounds.
- **Laptop vs MCU metrics**: Peak RAM is a first-order estimate (`375.0 KB`), and latency (`13.753 ms`) is measured on a laptop CPU, not an ESP32 microcontroller.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/LIMITATIONS.md](docs/LIMITATIONS.md), and [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md) for full details.

---

## Dataset Citation

EcoBin uses the **TrashNet** dataset (MIT License):

> Gary Thung and Mindy Yang, *Classification of Trash for Recyclability Status* (CS 229, Stanford University, 2016).  
> Dataset repositories: `garythung/trashnet` on [Hugging Face](https://huggingface.co/datasets/garythung/trashnet) and [GitHub](https://github.com/garythung/trashnet).
