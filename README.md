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

### Answer (held-out test set, 1,807 images, evaluated once)
| Question | Target | Result | Met? |
|---|---|---|---|
| Macro-F1, 12 classes | ≥ 0.85 | **0.889** | ✅ |
| Threshold raises precision | higher | 0.887 → **0.898** | ✅ |
| Precision of issued diagnoses | ≥ 0.90 | **0.898** | ❌ missed by 0.002 (95 % CI ≈ 0.883–0.911) |
| CPU time per image | < 2 s | **18 ms** | ✅ |

The threshold (0.50) was fixed on the validation set before testing and was not changed afterwards.
Details and discussion: [results/PROGRESS_NOTES.md](results/PROGRESS_NOTES.md).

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
results/                 final evaluation outputs (notebooks 05-06) and results/tables/
evaluation/              frozen test-case IDs + make_tables.py (rebuilds every report table)
docs/                    report, datasheet, system card, milestones, figures, viva guide
ai_use_log.md            AI-use disclosure (details in docs/07_...)
DEPLOY.md                step-by-step deployment to Render (free web host)
render.yaml              Render settings (build and start commands, Python version)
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

**Running the real model needs a TFLite runtime.** On Linux and macOS, `ai-edge-litert` installs
automatically. On Windows it has no build, so the app falls back to TensorFlow, which needs
Python 3.10–3.12. On Windows, make a second environment for running the app:

```powershell
uv venv --python 3.11 .venv311     # or: py -3.11 -m venv .venv311
uv pip install --python .venv311\Scripts\python.exe -r requirements.txt tensorflow-cpu
.venv311\Scripts\python.exe app.py
```
Without a runtime, set `"fake_model": true` in `config.json`: the app then shows a
**DEMO MODE** banner and gives random answers. Set it back to `false` before you deploy.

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
| `06_baseline_and_traces` | CPU (+ add 02's output) | `results06.zip` | unzip into `results/`, then `python evaluation/make_tables.py` |

Notebook 01 prints the folder → label mapping. If a folder is reported as **not mapped**, add its
name to `data.folder_aliases` in `config.json`.

## Part C · Deploy
See **[DEPLOY.md](DEPLOY.md)**.

## Part D · Rebuild the results tables and submission documents (no GPU)
```powershell
python evaluation/make_tables.py     # every table -> results/tables/
python docs/make_figures.py          # architecture figures -> docs/figures/
python docs/build_submission.py      # Word/PDF/ZIP files -> submission/ (needs pypandoc_binary)
```
The handbook checklist is in [docs/HANDBOOK_CHECKLIST.md](docs/HANDBOOK_CHECKLIST.md).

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
CCMT dataset: Mensah et al. (2023), "CCMT: Dataset for crop pest and disease detection", *Data in Brief* 49, 109306 (doi:10.1016/j.dib.2023.109306); data DOI 10.17632/bwh3zbpkpv.1, licensed CC BY 4.0.
See [data/LICENCE.txt](data/LICENCE.txt).

## Disclaimer
ANANSE is a student research prototype. It does not replace an agricultural extension officer.
