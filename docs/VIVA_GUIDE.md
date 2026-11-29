# Viva preparation guide (individual oral defence: 3 marks)

The examiner checks three things (handbook §10.1), each worth 1 mark:

1. you can explain the problem and **your** contribution;
2. you can walk through one algorithm, design decision or piece of code **without help**;
3. you can interpret one real result, limitation or failure.

They may also ask you to change a test input or reproduce a result. Practise every answer below **out
loud, in your own words**, with the code open.

---

## Part 1 · The problem in 30 seconds
"Cassava and maize farmers in Ghana often can't get an extension officer quickly when leaves look
sick. ANANSE takes one photo and the crop name, and does exactly one of three things:

- **DIAGNOSE:** says what it probably is, gives sourced advice and says to confirm with an officer;
- **RETAKE:** the photo is too blurry, dark or bright;
- **REFER:** it isn't sure, so it sends the farmer to an officer.

It's an agent, not a chatbot. There's no LLM. It's a trained image model plus explicit rules, and
every case is logged with no personal data."

## Part 2 · Walk through the code (pick one and master it)

### Option A: the decision rules, `ananse/agent.py → choose_action()`
```python
if not quality_result["passed"]:          # rule 1: bad photo
    return Action(RETAKE, ...)
top = argmax(masked_probs)                # best class for THIS crop only
if confidence >= threshold (or isclose):  # rule 2: confident enough
    return Action(DIAGNOSE, ...)
return Action(REFER, ...)                 # rule 3: otherwise refer
```
Points to make:

- The function has **no side effects** (it doesn't log or load anything), so notebook 05 used
  **exactly** the same rules on the test set.
- `math.isclose` makes a confidence of exactly 0.50 count as a pass, even if floating-point
  arithmetic gives 0.4999999.
- The model is **not run** on a bad photo, to save time and avoid answering garbage.

### Option B: the quality gate, `ananse/quality.py`
- **Blur** = variance of the Laplacian. The Laplacian highlights edges, and a sharp photo has strong
  edges, so the variance is high; a blurry one gives a low variance. It is measured after shrinking
  the photo to a 512 px long side, so phone resolution doesn't change the score.
- **Brightness** = mean grey level (0–255). Below 40 is too dark; above 220 is too bright.
- **Why blur_min = 5:** on 600 good training photos the 1st percentile was 3.8 and the median 237.
  The first guess, 100, would have rejected 25.7% of *good* photos.

### Option C: calibration and threshold, `ananse/calibration.py`, `models/threshold.json`
- The network's raw outputs (logits) are divided by a **temperature T = 1.1859**, then softmax is
  applied. T > 1 softens over-confident probabilities. T was chosen on **validation** data by trying
  1,000 values and keeping the one with the lowest negative log-likelihood. Calibration error (ECE)
  fell from 0.030 to 0.009.
- **Crop mask:** if the farmer says "maize", the cassava probabilities are set to 0 and the rest are
  rescaled to sum to 1 (`mask_to_crop`).
- **Threshold rule (fixed before testing):** the lowest of 0.50, 0.55, …, 0.95 whose validation
  precision is ≥ 0.90. That gave **0.50** (validation precision 0.905).

### Option D: the data pipeline, notebook 01
- **pHash** turns each image into a 64-bit fingerprint. Images whose fingerprints differ in ≤ 4 bits
  are near-duplicates. They were grouped with **union-find** and one per group was kept, **before**
  splitting, so a copy can't be in both train and test (that would be cheating).
- 225 groups had the same photo under different labels. We dropped them all because the true label
  is unknown.
- Stratified 70/15/15 split with seed 42.

### Option E: training, notebooks 02–03
- **Transfer learning:** MobileNetV2 already learned general image features on ImageNet.
  - Baseline: freeze it and train only a new 12-class head.
  - Fine-tuning: unfreeze the top 30 layers with a tiny learning rate (1e-5), keeping BatchNorm
    frozen so its statistics aren't disturbed.
- **Class weights** make rare classes (maize healthy: 4.95) count more than common ones (bacterial
  blight: 0.40).
- **Early stopping** stopped at epoch 12 and restored the best epoch (8).

## Part 3 · Interpret a real result (have two ready)

1. **"Precision 0.898 vs target 0.90: did you fail?"**
   - "Narrowly, by our own rule. The 95% interval is 0.882–0.912, so the difference from 0.90 isn't
     statistically meaningful.
   - We saw the risk before testing (the validation lower bound was 0.890) and kept the
     pre-registered rule.
   - We did **not** change the threshold after seeing the test data. The test table shows 0.55 would
     have given 0.909, but picking it now would leak the test set.
   - Next time we'd choose the threshold with a confidence bound."
2. **Failure T1144 (grasshopper → RETAKE).** "The insect was sharp but the background was soft, so
   the whole-image blur score was 4.1, below 5. The model would have been right with 0.937. All 28
   test RETAKEs were insect close-ups. A fix is to measure blur on the sharpest region."
3. **Failure T0410 (brown spot → bacterial blight, 0.992).** "This is the most common confusion (44
   cases). Both diseases make angular brown lesions. The data audit also found label conflicts
   between similar classes."
4. **The out-of-distribution failure.** "A random-noise image gets 'maize leaf beetle, 0.95'. The
   model only knows 12 classes and softmax always sums to 1, so it has no way to say 'this isn't a
   leaf'. That's why every diagnosis says to confirm with an officer, and an OOD detector is our
   first future-work item."
5. **REFER was worth it.** "On referred photos the model's guess was right only 44% of the time,
   against 90% on diagnosed ones, so it refused mostly when it would have been wrong."

## Likely questions, short answers
| Question | Answer |
|---|---|
| Why is this an *agent*? | It perceives (photo, crop), decides with a policy (rules over calibrated probabilities), acts (one of three actions) and logs the outcome. That's the handbook's loop. |
| What is your baseline? | Two trivial baselines (most common class: macro-F1 0.029 / 0.072) and a frozen MobileNetV2 (validation macro-F1 0.866). |
| What is the improvement? | Fine-tuning (validation 0.866 → 0.882) plus calibrated abstention (precision 0.887 → 0.898). |
| What is an ablation? | Removing one part to see what it does. Without the threshold, precision is 0.887; without the quality gate, still 0.898. So the threshold gives the gain, and the gate handles bad photos. |
| Why macro-F1, not accuracy? | Classes are imbalanced; macro-F1 weighs every class equally, so rare classes count. |
| How do you know there's no leakage? | Duplicates removed before splitting; 0 overlapping paths; test set locked in code; thresholds set on validation. |
| How is privacy protected? | No photo stored; no names, phones or locations; the log has only numbers, a label, the action and a random case ID; Gradio's cache is auto-deleted. |
| Why no pesticide advice? | We must not invent advice. Every guidance card summarises a cited source, and dosing must come from an officer. |
| Change an input live? | Set `"blur_min": 50` in `config.json` → more photos get RETAKE. Or set the threshold in `models/threshold.json` to 0.9 → more REFERs. Run `pytest` to show the rules still hold. |
| Reproduce a result? | `python evaluation/make_tables.py` rebuilds every table from `results/test_predictions.csv`. |

## Be honest about AI help
If asked, say plainly that an AI coding assistant (Claude Code) drafted much of the code and documents,
and that the team ran the experiments, made the key decisions (threshold rule, hosting), checked the
outputs and references, and can explain the work. That is what the AI-use log (07) says. Never claim
to have written something you can't explain.
