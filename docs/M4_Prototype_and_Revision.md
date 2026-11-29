---
title: "G##_M4 – ANANSE: Agent Prototype, Improvement and Feedback Log"
subtitle: "DCIT 313 · Milestone 4"
author: "Team [G##]"
date: "8 January 2027"
---

# 1. Working agent

- **Live run:** https://ananse.onrender.com/ (wait up to one minute for the free server to wake).
- **Local run:** `python app.py` (README Part A).
- **Recording:** 3–5 minute screen recording following `docs/06_Demo_Script.md`, shortened to the
  normal, safety and failure cases.
- **End-to-end task:** a farmer chooses a crop and uploads one photo. The agent checks quality, runs
  the calibrated model, applies the threshold rule, shows one card and logs the case. The
  **"How ANANSE decided"** panel shows every intermediate number.

# 2. Automated tests (32, all passing)

`pytest` runs fake-model tests in about 7 s. Unit and edge cases include:

- **Rules and boundaries:**
  - sharp + confident → DIAGNOSE; sharp + unsure → REFER;
  - blurry / too dark / too bright → RETAKE, and the model is never called;
  - confidence exactly at the threshold → DIAGNOSE.
- **Crop mask:** a maize photo can never get a cassava label.
- **Bad inputs:** unknown crop → error; missing image → safe message; greyscale/RGBA → converted.
- **Logging:** exactly one row per decision, with only the allowed columns (no personal data), a
  reason and a unique case ID.
- **Trace and cards:**
  - the agent trace lists all five loop steps;
  - DIAGNOSE always contains the officer warning;
  - REFER shows no guess;
  - placeholder guidance is never shown as advice.
- **Calibration and setup:** NLL, temperature fit, ECE and threshold sweep; config sanity; the test-set lock.

# 3. Improved-versus-baseline comparison (same 1,807 frozen test cases)

| Variant | Macro-F1 | Coverage | Precision of diagnoses given |
|---|---|---|---|
| Trivial: majority class of chosen crop | 0.072 | 1.000 | 0.295 |
| Frozen MobileNetV2 baseline | [notebook 06] | 1.000 | [notebook 06] |
| Fine-tuned (no abstention) | 0.891 | 1.000 | 0.887 |
| **Agent: + quality gate + calibrated threshold 0.50** | – | 0.961 | **0.898** |

On validation, fine-tuning improved macro-F1 from 0.866 to 0.882. Temperature scaling reduced
calibration error (ECE) from 0.030 to 0.009.

# 4. Safety and abstention demonstration

| Situation | Agent behaviour | Shown in |
|---|---|---|
| Blurry, dark or over-bright photo | RETAKE with the reason and tips; the model is not run | demo; test case T1144 |
| Uncertain prediction (< 0.50) | REFER to an extension officer, no guess shown | test case T0165 (guess 0.496, which was wrong) |
| Any diagnosis | "This is a computer's guess … confirm with an extension officer" | every DIAGNOSE card |
| No photo / no crop | asks for the missing input | demo |
| Not a leaf (out of distribution) | **known failure:** can still DIAGNOSE confidently | demo, honest failure |

# 5. Feedback / review log (approved procedures only)

No farmers or other human participants were recruited, because ethics approval was not in place
(handbook §5.1). The table below is for a **lecturer-approved classroom review** only. Record only
de-identified observations. Do **not** report any feedback that was not actually collected.

| Date | Reviewer type (e.g. classmate, TA) | Approval status | Task given | Observation (de-identified) | Change made / not made |
|---|---|---|---|---|---|
| [ ] | [ ] | [approved by lecturer on ...] | Check 3 photos, read the cards | [ ] | [ ] |
| [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |

# 6. Unresolved problems

1. **Out-of-distribution inputs** (non-leaf images) can get a confident DIAGNOSE. There is no
   "not a leaf" detector.
2. **Precision target narrowly missed** (0.898 vs 0.90). The threshold was chosen from a point
   estimate without a safety margin.
3. **Similar diseases confused:** cassava brown spot ↔ bacterial blight; maize leaf blight / leaf spot
   / streak virus (partly label noise).
4. **maize_healthy over-predicted** (precision 0.674 when diagnosed): a large class weight and few images.
5. **Unnecessary RETAKE** of insect close-ups (whole-image blur score).
6. **Hosting:** the free server sleeps and resets the log on restart; the interface is English-only.
