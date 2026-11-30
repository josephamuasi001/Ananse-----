---
title: "ANANSE – System / Model Card"
subtitle: "DCIT 313 Semester Project · following Mitchell et al. (2019), Model Cards for Model Reporting"
author: "Team [G##] (lead: Joseph Amuasi) · contact: [team email or Sakai group]"
date: "Version 1.0 · January 2027"
---

# System

| Item | Value |
|---|---|
| Name / version | ANANSE v1.0 (model file `models/ananse_v1.tflite`, threshold file `models/threshold.json`) |
| Type | Predictive decision-support agent (handbook route B): CNN + explicit rules. **No LLM** |
| Model | MobileNetV2 (ImageNet pre-trained), fine-tuned on 12 classes; float32 TFLite, 8.9 MB |
| Inputs | Crop choice (cassava or maize) + one colour photo |
| Outputs / actions | **DIAGNOSE** (likely problem, High/Medium confidence, sourced guidance, "confirm with an extension officer") · **RETAKE** (blurry / too dark / too bright, with tips) · **REFER** (not confident: see an extension officer) |
| Decision rules | Quality gate (blur ≥ 5.0; brightness 40–220) → temperature-scaled (T = 1.1859), crop-masked probabilities → DIAGNOSE if top probability ≥ 0.50, else REFER |
| Live demo | https://ananse.onrender.com/ |
| Code | https://github.com/josephamuasi001/Ananse----- |

# Intended use

- **Intended users:** smallholder cassava and maize farmers in Ghana, and extension officers using it
  as a triage aid during farm visits or training.
- **Included uses:** a first indication of which of 12 known leaf problems (or a healthy leaf) a photo
  most likely shows, with advice to confirm with an officer; deciding when a photo should be retaken;
  demonstrations of an abstaining AI agent for teaching.
- **Excluded / prohibited uses:**
  - final diagnosis, or a basis for spraying, uprooting, selling or insurance decisions without an
    extension officer;
  - other crops, other diseases or human/animal health;
  - automated actions without a human;
  - identifying people, farms or locations;
  - claims of field accuracy beyond the evaluation below.

# Baseline and performance (frozen test set, 1,807 images, evaluated once)

| Variant | Macro-F1 | Coverage | Precision of diagnoses given |
|---|---|---|---|
| Trivial: most common class of chosen crop | 0.072 | 1.000 | 0.295 |
| Frozen MobileNetV2 baseline (notebook 06) | see report Table 4 | 1.000 | see report Table 4 |
| Fine-tuned model, no abstention | 0.891 | 1.000 | 0.887 |
| **ANANSE agent (v1.0)** | – | **0.961** | **0.898** (95% CI 0.882–0.912) |

- **Actions on test:** DIAGNOSE 96.1%, REFER 2.4%, RETAKE 1.5%.
- **Latency:** quality check + model, mean 17.9 ms per photo (p95 19.4 ms) on a Kaggle CPU.
- **Calibration** (validation): ECE 0.030 → 0.009 after temperature scaling.
- **Weakest classes:**
  - maize_healthy: precision 0.674 when diagnosed;
  - maize_leaf_spot: 0.799;
  - cassava_bacterial_blight: 0.857.
- **Target status:** macro-F1 target (≥ 0.85) met; precision target (≥ 0.90) narrowly **not met**.

# Known failure modes

1. **Similar lesions:** cassava brown spot ↔ bacterial blight (67 wrong diagnoses on test); maize leaf
   blight / leaf spot / streak virus (47). Partly label noise in the source data.
2. **Disease called healthy:** maize leaf spot is sometimes diagnosed as healthy, with high confidence.
3. **Confident errors:** some errors have confidence > 0.98, which no reasonable threshold catches.
4. **Out-of-distribution inputs:** a photo that is not a cassava/maize leaf (e.g. random noise, other
   plants) can still get a confident DIAGNOSE. ANANSE has **no "not a leaf" detector** yet.
5. **Unnecessary RETAKE:** close-ups of insects with a soft background can be flagged as blurry
   (25 of 28 test RETAKEs).

# Bias, language and access limitations

- Trained only on photos from one Ghanaian collection campaign. Other regions, seasons, varieties and
  phone cameras may perform worse.
- Rare classes (maize healthy, fall armyworm) have few test images, so their scores are uncertain.
- The interface is English-only and needs internet for the hosted demo. Low-literacy users may need help.
- Guidance cards summarise published sources, some of which are not Ghana-specific.

# Risk mitigations and human oversight

- Every DIAGNOSE card says it is a computer's guess and must be confirmed by an extension officer.
- REFER when the confidence is below the threshold; RETAKE for bad photos (the model is not run on them).
- Guidance only from `guidance.json`, each entry citing a published source. No pesticide names or doses.
- No personal data: photos are not stored; the log keeps only a random case ID, crop, blur,
  brightness, label, confidence, action and reason. Gradio's upload cache is deleted after 600 s and
  analytics are off.
- The "How ANANSE decided" trace shows the numbers behind each decision, for checking.
- The test set is locked in code. The threshold and quality cut-offs were fixed before testing.

# Deployment requirements

- Python 3.11. Packages: `requirements.txt` (NumPy, OpenCV-headless, Pillow, Gradio 6.32.0,
  ai-edge-litert). Runs within the 512 MB RAM of Render's free plan; no GPU.
- Hosted on Render's free plan (sleeps after 15 min idle; the log resets on restart). On Windows
  laptops, use TensorFlow-CPU with Python 3.10–3.12 (README Part A).

# Date and update history

| Date | Version | Change |
|---|---|---|
| 2026-11-29 | 1.0 | Model trained (notebooks 02–03), calibrated (04), evaluated once on test (05); deployed on Render |
| 2026-11-29 | 1.0.1 | Log adds case ID + reason; app shows the agent trace; decision rules unchanged |
| [date] | – | Notebook 06 baseline-on-test results added to the report |
