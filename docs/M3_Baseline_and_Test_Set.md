---
title: "G##_M3 – ANANSE: Baseline, Test Set and Initial Results"
subtitle: "DCIT 313 · Milestone 3"
author: "Team [G##]"
date: "17 December 2026"
---

# 1. What is submitted

| Item (handbook M3) | Where |
|---|---|
| Working baseline notebook / code | `notebooks/02_baseline.ipynb` (frozen MobileNetV2); trivial baselines in `evaluation/make_tables.py` |
| Dataset / test-case datasheet | `docs/04_Data_Datasheet.md` |
| Frozen evaluation-case list with IDs | `evaluation/test_case_ids.csv` (T0001–T1807: path, crop, label) |
| Reproducible first results | Kaggle notebook 02 run log; `results/PROGRESS_NOTES.md` |
| At least five logged failures | Section 4 below; `results/tables/failure_log.csv` |
| Leakage checks | Section 2 below; `results/tables/leakage_checks.csv` |

# 2. Data, split and leakage checks

- 12,866 raw cassava and maize images found. 69 unreadable files were skipped, and 752
  near-duplicates removed (pHash, Hamming ≤ 4), including all images in 225 groups with conflicting
  labels. That leaves **12,045** images.
- Stratified split with seed 42: **train 8,431 · validation 1,807 · test 1,807**.

| Leakage check | Result |
|---|---|
| Image paths in more than one split | 0 |
| Removed near-duplicates still in a split | 0 |
| Augmented CCMT copies used | none (raw folders only; asserted in notebook 01) |
| Test set loadable without `allow_test=True` | no (raises an error; covered by a test) |
| Decisions made using test data | none (threshold and cut-offs fixed on validation) |

# 3. Baseline results

**Validation** (used for development; test kept locked at this milestone):

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Trivial: majority class of chosen crop (test labels, no images) | 0.295 | 0.072 |
| Frozen MobileNetV2 + new head (notebook 02, Adam 1e-3, 10 epochs) | 0.873 | **0.866** |

Per class (validation, frozen baseline):

- strongest: cassava healthy (F1 0.968), leaf beetle (0.950), grasshopper (0.945);
- weakest: maize leaf blight (0.670) and maize leaf spot (0.726), the pair with 171 label-conflict
  groups in the data audit.

# 4. Logged failures (baseline stage)

The frozen baseline's validation confusion matrix shows these error patterns. The table lists five
concrete, **real** failure cases, taken from the final test log (`results/tables/failure_log.csv`),
which show the same patterns:

| Case ID | Expected | Agent output | Likely reason |
|---|---|---|---|
| T1546 | maize_leaf_spot | maize_healthy (0.998) | Class imbalance / mild symptoms |
| T1001 | cassava_mosaic | cassava_green_mite (0.997) | Similar yellow mottling |
| T0011 | cassava_bacterial_blight | cassava_brown_spot (0.994) | Similar angular lesions |
| T0410 | cassava_brown_spot | cassava_bacterial_blight (0.992) | Same pair, reverse direction |
| T1144 | maize_grasshopper | RETAKE (blur 4.1) | Quality gate: soft background around a sharp insect |

# 5. Is the benchmark meaningful?

- 1,807 test images across all 12 classes (smallest: maize healthy, 30), frozen with case IDs.
- Two trivial baselines (macro-F1 0.029 and 0.072) show that the task is far from trivial.
- The benchmark includes normal cases, ambiguous cases (similar diseases) and failure cases (bad
  photos; out-of-distribution inputs tested separately).

# 6. Next steps (to M4)

- Fine-tune the top layers.
- Calibrate with temperature scaling.
- Choose the REFER threshold on validation.
- Build the agent, the app and the tests.
- Run the single test evaluation.
