---
title: ANANSE
emoji: 🌿
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.32.0
python_version: "3.11"
app_file: app.py
pinned: false
short_description: Cassava & maize leaf disease checker for Ghanaian farmers
---

# ANANSE 🕷️🌿

ANANSE helps Ghanaian smallholder farmers identify **cassava and maize leaf diseases** from a photo.
The farmer picks a crop and takes a photo. The agent then does **exactly one** of three things:

| Action | When | What the farmer sees |
|---|---|---|
| **DIAGNOSE** | Photo is good and the model is confident | Disease name, High/Medium confidence, a short guidance card, "confirm with an extension officer" |
| **RETAKE** | Photo is blurry, too dark or too bright | Why, and how to take a better photo |
| **REFER** | The model is not confident enough | Advice to see an extension officer |

There is **no LLM**. The "intelligence" is a MobileNetV2 CNN plus explicit decision rules.
Every case is logged (numbers only, no personal data) for evaluation.

> DCIT313 (Introduction to AI) semester project, University of Ghana.

## Research question
Can a MobileNetV2 fine-tuned on Ghanaian field images reach **≥ 0.85 macro-F1** on 12 classes,
and does a confidence threshold raise the **precision of issued diagnoses to ≥ 0.90**?
Inference must take **< 2 s per image on CPU**.

## How the agent decides
```
photo + crop
   │
   ▼
quality.py ── blur (variance of Laplacian) < blur_min?  ─┐
              brightness outside [min, max]?            ─┴─► RETAKE
   │ ok
   ▼
model.py  ── TFLite MobileNetV2 → logits / T → softmax → keep only this crop's classes
   │
   ▼
agent.py  ── top probability ≥ threshold? ── yes ─► DIAGNOSE (+ guidance.json card)
                                          └─ no ──► REFER
   │
   ▼
logger.py ── one row in logs/cases.csv
```

## Repository layout
```
config.json              every number: cut-offs, threshold defaults, class names, seed 42
guidance.json            12 guidance cards, each citing its published source
app.py                   Gradio web app
ananse/
  quality.py             blur + brightness checks
  model.py               TFLite model, temperature scaling, crop masking, FakeModel
  agent.py               decide(image, crop) -> DIAGNOSE / RETAKE / REFER
  logger.py              one CSV row per case -> logs/cases.csv
  cards.py               Action -> Markdown card in simple words
  calibration.py         temperature fitting + threshold sweep (pure NumPy, tested)
  train_utils.py         TensorFlow helpers for the notebooks only
notebooks/               run on Kaggle, in order 01 -> 05
data/splits.csv          which image is in train / val / test
data/LICENCE.txt         dataset attribution (CC BY 4.0)
models/                  ananse_v1.tflite + threshold.json
tests/                   pytest tests with fakes (no real model needed)
results/                 final evaluation tables and plots
DEPLOY.md                step-by-step Hugging Face deployment
```

---

## Part A · Run it on your laptop (5 minutes)
Any Python 3.10+ works for the app and tests.

```powershell
cd path\to\Ananse
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest                              # expect: 26 passed
python app.py                       # open http://127.0.0.1:7860
```
If PowerShell blocks `Activate.ps1`, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Until the real model exists, `config.json` has `"fake_model": true`: the app works and shows a
**DEMO MODE** banner, and its answers are random.

## Part B · Train the model on Kaggle
1. **Upload the code as a Kaggle dataset.** Zip this repo folder (without `.venv`), then go to
   kaggle.com → *Datasets* → *New Dataset*, upload the zip, and name it **`ananse-code`** (private).
   Each time you change the repo, use *New Version* on that dataset.
2. For each notebook: *File → Import Notebook* → pick the `.ipynb` from `notebooks/`, then
   *Add Input* → your CCMT dataset **and** `ananse-code`.

| Notebook | Session | Produces | You then… |
|---|---|---|---|
| `01_data_prep` | CPU, Internet ON | `splits.csv`, class table | copy `splits.csv` → `data/`, new `ananse-code` version |
| `02_baseline` | **GPU**, Internet ON | `ananse_baseline.keras`, val metrics | *Save Version* (keeps the output) |
| `03_finetune` | **GPU** (+ add 02's output) | `ananse_best.keras` | *Save Version* |
| `04_calibrate_threshold` | GPU/CPU (+ add 03's output) | `ananse_v1.tflite`, `threshold.json`, plots | copy both → `models/`, set `"fake_model": false` |
| `05_evaluate` | CPU, **run once** | `results.zip` | unzip into `results/` |

Notebook 01 prints the folder → label mapping. If a folder is reported as **not mapped**, add its
name to `data.folder_aliases` in `config.json`.

## Part C · Deploy
See **[DEPLOY.md](DEPLOY.md)**.

---

## Project rules (enforced in code)
- **No LLM** anywhere.
- **No invented advice:** every guidance card summarises the published source it cites. There are no
  pesticide names or doses, and every diagnosis says to confirm with an extension officer.
- **No personal data:** logs contain only timestamp, crop, blur, brightness, label, confidence and
  action. Photos are never saved. Gradio's temporary upload cache is auto-deleted
  (`app.delete_cache_seconds`), and analytics are off.
- **All numbers live in `config.json`.**
- **Seed 42** everywhere.
- **Test set locked:** `train_utils.load_split(..., "test")` raises an error unless
  `allow_test=True`, which only `05_evaluate.ipynb` passes.

## Data
CCMT dataset: Mensah et al. (2023), *Data in Brief*, DOI 10.17632/bwh3zbpkpv.1, licensed CC BY 4.0.
See [data/LICENCE.txt](data/LICENCE.txt).

## Disclaimer
ANANSE is a student research prototype. It does not replace an agricultural extension officer.
