# Results log (validation set only — the test set is used once, in notebook 05)

## Notebook 02 · Baseline (frozen MobileNetV2 + new head, Adam 1e-3, 10 epochs) — 2026-11-29
**Val accuracy 0.873 · Val macro-F1 0.866** (1,807 val images)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| cassava_bacterial_blight | 0.890 | 0.892 | 0.891 | 381 |
| cassava_brown_spot | 0.857 | 0.826 | 0.841 | 218 |
| cassava_green_mite | 0.904 | 0.886 | 0.895 | 149 |
| cassava_healthy | 0.966 | 0.971 | 0.968 | 174 |
| cassava_mosaic | 0.902 | 0.951 | 0.926 | 164 |
| maize_fall_armyworm | 0.944 | 0.810 | 0.872 | 42 |
| maize_grasshopper | 0.950 | 0.941 | 0.945 | 101 |
| maize_healthy | 0.763 | 0.935 | 0.841 | 31 |
| maize_leaf_beetle | 0.950 | 0.950 | 0.950 | 139 |
| maize_leaf_blight | 0.723 | 0.624 | 0.670 | 117 |
| maize_leaf_spot | 0.706 | 0.747 | 0.726 | 154 |
| maize_streak_virus | 0.847 | 0.891 | 0.868 | 137 |

Observations:
- The baseline already exceeds the 0.85 macro-F1 target on validation.
- The weakest pair is maize leaf blight / leaf spot. This matches the label overlap found in
  data prep (171 photos filed under both; see data/DATA_NOTES.md).
- maize_healthy has only 31 val images, so its precision (0.763) is unstable.

## Notebook 03 · Fine-tuning — 2026-11-29
Settings: top 30 MobileNetV2 layers unfrozen, BatchNorm kept frozen (→ 19 trainable layers);
train-only augmentation; balanced class weights (maize_healthy 4.95 … cassava_bacterial_blight 0.40);
Adam 1e-5; EarlyStopping (patience 4) stopped at epoch 12 and restored the best epoch, 8
(val_loss 0.300).

**Val accuracy 0.890 · Val macro-F1 0.882** (baseline: 0.873 / 0.866)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| cassava_bacterial_blight | 0.907 | 0.921 | 0.914 | 381 |
| cassava_brown_spot | 0.903 | 0.853 | 0.877 | 218 |
| cassava_green_mite | 0.898 | 0.946 | 0.922 | 149 |
| cassava_healthy | 0.944 | 0.966 | 0.955 | 174 |
| cassava_mosaic | 0.974 | 0.921 | 0.947 | 164 |
| maize_fall_armyworm | 0.930 | 0.952 | 0.941 | 42 |
| maize_grasshopper | 0.951 | 0.960 | 0.956 | 101 |
| maize_healthy | 0.667 | 0.968 | 0.789 | 31 |
| maize_leaf_beetle | 0.950 | 0.950 | 0.950 | 139 |
| maize_leaf_blight | 0.771 | 0.692 | 0.730 | 117 |
| maize_leaf_spot | 0.713 | 0.727 | 0.720 | 154 |
| maize_streak_virus | 0.895 | 0.869 | 0.881 | 137 |

Main confusions (row-normalised val confusion matrix):
- maize_leaf_blight → leaf_spot 0.24; leaf_spot → leaf_blight 0.12 (label overlap in the data).
- maize_leaf_spot → maize_healthy 0.09. This lowers maize_healthy precision to 0.667; the high
  class weight on the rare healthy class pushes predictions towards it.
- cassava_brown_spot → cassava_bacterial_blight 0.12.
- After epoch 8, train loss kept falling while val loss levelled off (mild overfitting), and
  early stopping handled it.

Fine-tuning improved macro-F1 by 0.016, with the largest gains on fall armyworm (+0.07),
leaf blight (+0.06) and brown spot (+0.04). The confidence threshold (notebook 04) should turn
many of the remaining uncertain maize leaf-disease cases into REFER.

## Notebook 04 · Calibration, threshold & export — 2026-11-29
**Temperature scaling** (fit on val logits, minimising NLL): **T = 1.1859**. The model was slightly
over-confident.

| | NLL | ECE (15 bins) |
|---|---|---|
| before (T = 1) | 0.3001 | 0.0297 |
| after (T = 1.186) | 0.2945 | **0.0085** |

**Threshold sweep** (val, calibrated, crop-masked probabilities):

| Threshold | Coverage | Precision | Accepted | 95 % Wilson lower bound |
|---|---|---|---|---|
| 0.50 | 0.971 | 0.905 | 1755 | 0.890 |
| 0.55 | 0.944 | 0.914 | 1705 | 0.900 |
| 0.60 | 0.921 | 0.923 | 1665 | 0.909 |
| 0.65 | 0.902 | 0.929 | 1630 | 0.915 |
| 0.70 | 0.871 | 0.939 | 1574 | 0.926 |
| 0.75 | 0.838 | 0.946 | 1514 | |
| 0.80 | 0.797 | 0.957 | 1440 | |
| 0.85 | 0.746 | 0.971 | 1348 | |
| 0.90 | 0.687 | 0.981 | 1241 | |
| 0.95 | 0.588 | 0.988 | 1062 | |

**Chosen threshold: 0.50**, following the pre-registered rule (lowest threshold with val precision
≥ 0.90): val precision 0.905, coverage 0.971.
Decision note: this rule leaves little margin (95 % lower bound 0.890), so test precision may land
just below 0.90. A stricter rule (Wilson lower bound ≥ 0.90 → threshold 0.60) was considered and
not adopted, to keep the original protocol. Report this in the discussion.

**Export:** TFLite (float32) agrees with Keras on 100 % of 100 val images (max probability
difference 0.000007). The app's own preprocessing (PIL resize) agrees with the training pipeline
on 99.0 %.

**CPU latency** (100 full-size photos, Kaggle CPU): quality check 2.5 ms + model 10.8 ms =
**13.3 ms mean**, p95 13.7 ms, max 75 ms. Target < 2 s ✅.

## Notebook 05 · FINAL TEST (run once, Kaggle CPU) — 2026-11-29
1,807 test images, never seen before. Model T = 1.1859, threshold 0.50 (both fixed on val beforehand).

**Model alone (every image gets a prediction):** macro-F1 **0.889** (12-class) · accuracy 0.885 ·
crop-masked macro-F1 0.891 / accuracy 0.887.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| cassava_bacterial_blight | 0.844 | 0.895 | 0.868 | 380 |
| cassava_brown_spot | 0.870 | 0.774 | 0.820 | 217 |
| cassava_green_mite | 0.882 | 0.900 | 0.891 | 150 |
| cassava_healthy | 0.939 | 0.971 | 0.955 | 175 |
| cassava_mosaic | 0.967 | 0.897 | 0.931 | 165 |
| maize_fall_armyworm | 1.000 | 0.976 | 0.988 | 42 |
| maize_grasshopper | 0.933 | 0.970 | 0.951 | 100 |
| maize_healthy | 0.644 | 0.967 | 0.773 | 30 |
| maize_leaf_beetle | 0.978 | 0.950 | 0.964 | 139 |
| maize_leaf_blight | 0.858 | 0.822 | 0.840 | 118 |
| maize_leaf_spot | 0.781 | 0.817 | 0.799 | 153 |
| maize_streak_virus | 0.937 | 0.855 | 0.894 | 138 |

**With the confidence threshold (0.50):** precision of accepted predictions 0.887 → **0.898**;
coverage 0.976 (referral rate 0.024).

**Full agent (quality check + threshold):** DIAGNOSE 96.1 % · REFER 2.4 % · RETAKE 1.5 % ·
**precision of issued diagnoses 0.898** (≈1,736 diagnoses; 95 % Wilson interval ≈ 0.883–0.911).

**Test sweep** (for discussion only; the threshold was NOT changed after seeing it):

| Threshold | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 | 0.80 | 0.90 | 0.95 |
|---|---|---|---|---|---|---|---|---|
| Coverage | 0.976 | 0.943 | 0.923 | 0.893 | 0.864 | 0.792 | 0.678 | 0.578 |
| Precision | 0.898 | 0.909 | 0.917 | 0.928 | 0.936 | 0.951 | 0.979 | 0.988 |

**Latency (CPU, quality check + model):** mean 17.9 ms · p95 19.4 ms · max 72 ms.

### Research question: answers
| Question | Target | Test result | Met? |
|---|---|---|---|
| Fine-tuned MobileNetV2 macro-F1 (12 classes) | ≥ 0.85 | 0.889 | ✅ yes |
| Threshold raises precision of diagnoses | higher than without | 0.887 → 0.898 | ✅ yes |
| Precision of issued diagnoses | ≥ 0.90 | 0.898 | ❌ just missed (by 0.002) |
| Inference time per image (CPU) | < 2 s | 0.018 s | ✅ yes |

Interpretation for the report:
- The precision miss was predicted in advance (notebook 04: val precision 0.905, 95 % lower bound
  0.890). 0.90 lies inside the test confidence interval, so the miss is not statistically
  meaningful, but by the pre-registered rule the target is reported as **not met**.
- The test sweep shows that 0.55 would have given 0.909 at 94 % coverage, which is what the stricter
  "Wilson lower bound ≥ 0.90" rule (threshold 0.60) would have chosen. We did **not** change the
  threshold after seeing test data: doing so would leak the test set. Recommendation for a v2:
  choose the threshold with a lower confidence bound, not the point estimate.
- The main remaining errors are maize leaf blight vs leaf spot (label overlap in the source data)
  and maize_healthy precision 0.644 (30 test images; diseased leaves predicted as healthy, pushed by
  the large class weight). Both match the validation findings.
- Test macro-F1 (0.889) is slightly above val (0.882): no sign of overfitting to the val set.
- Known limitation: images that are not leaves can still receive confident predictions
  (out-of-distribution); the quality check catches only blur/brightness.
- Exact count: 1,559 of 1,736 issued diagnoses correct (0.898; Wilson 95 % CI 0.883–0.911).
- **REFER worked as intended:** of the 43 referred photos, the model's guess would have been right
  for only 19 (44 %), against 90 % for diagnosed photos.
- **RETAKE side effect:** all 28 RETAKEs were maize_leaf_beetle (22) or maize_grasshopper (6) photos,
  and 25 of them would have been diagnosed correctly. All 28 were flagged as blurry (blur score < 5): insect close-ups
  with a soft, out-of-focus background. Unnecessary retakes on insect photos are a
  limitation to mention; a v2 could measure blur on the sharpest region instead of the whole image.
- Raw files from notebook 05: `summary.json`, `test_predictions.csv`, `classification_report.csv`,
  `agent_action_counts.csv`, `precision_coverage_test.csv/.png`, `confusion_matrix_*.png`.
