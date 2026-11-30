---
title: "ANANSE: A Calibrated, Abstaining Agent for Cassava and Maize Leaf-Problem Triage from Smartphone Photos in Ghana"
subtitle: "DCIT 313 – Introduction to Artificial Intelligence · Semester Project Report · 2026/2027"
author: "Team [G##]: Joseph Amuasi [ID], Roland Yeboah Tenkorang [ID], Antwi Gladys Anobea [ID], Wendy Afi Adeti [ID], Sadiq Moro Ayariga [ID]"
date: "January 2027"
---

**Route:** B – Predictive decision-support agent  
**Live demonstration:** <https://ananse.onrender.com/>  
**Code and data splits:** <https://github.com/josephamuasi001/Ananse-----> (commit recorded in Appendix A)

# Abstract

Smallholder farmers in Ghana often cannot reach an extension officer quickly when cassava or maize
leaves show damage, and image classifiers built to fill this gap usually answer every photo, including
blurred, dark or ambiguous ones. We built **ANANSE**, a rule-governed agent that observes a crop choice
and one leaf photo and takes exactly one action: **DIAGNOSE** (name the likely problem and show a
sourced guidance card that tells the farmer to confirm with an officer), **RETAKE** (photo too blurry,
dark or bright) or **REFER** (the model is not confident). Every case is logged without personal data.
The decision core is a MobileNetV2 network fine-tuned on 12 cassava and maize classes from the Ghanaian
CCMT dataset, with temperature calibration, crop masking and a confidence threshold fixed on validation
data. Our research question was whether this model reaches a macro-F1 of at least 0.85 and whether
the threshold raises the precision of issued diagnoses to at least 0.90, with under 2 s of CPU time per
photo. On a frozen, de-duplicated test set of 1,807 images evaluated once, macro-F1 was **0.889**
(95% CI 0.875–0.906), against 0.072 for the best trivial baseline. The threshold raised precision from
0.887 to **0.898** (CI 0.882–0.912) while still diagnosing 96.1% of photos, so the 0.90 target was
narrowly **not met**. Mean CPU time was 18 ms per photo. The main failures are visually similar lesions
(cassava brown spot vs bacterial blight; maize leaf blight vs leaf spot), unnecessary retakes of insect
close-ups, and confident answers on non-leaf images.

**Keywords:** agricultural decision support; selective classification; confidence calibration;
MobileNetV2; cassava; maize; Ghana; abstention

# 1. Introduction

## 1.1 Problem and beneficiary

Cassava and maize are staple food crops for smallholder farmers in Ghana. Leaf diseases and pests
(cassava mosaic, bacterial blight, green mite, fall armyworm, maize streak virus and others) reduce
yields, and the right response depends on what the problem is. Farmers' usual source of a diagnosis is
an agricultural extension officer, but officers serve many farms and a visit can take time. A phone
photo checked by software could give a first indication within seconds.

Most published plant-disease classifiers, however, are evaluated as **classifiers**: they output a
label for every image and report accuracy (Mohanty et al., 2016; Ramcharan et al., 2017). A field tool
also meets blurred, dark and ambiguous photos, and a confident wrong answer can lead a farmer to the
wrong action. Ramcharan et al. (2019) found that F1 fell by 32% when their cassava model moved from
curated images to real field use.

**Intended beneficiaries.** Smallholder cassava and maize farmers (primary users), and extension
officers, who receive referrals and confirm diagnoses. ANANSE is a triage aid, **not** a replacement
for an officer.

## 1.2 Research question and hypothesis

> **RQ.** Can a MobileNetV2 fine-tuned on Ghanaian field images reach a macro-F1 of at least 0.85 on
> 12 cassava and maize classes, and does a confidence threshold, chosen on validation data, raise the
> precision of the diagnoses the agent actually issues to at least 0.90, with under 2 s per image on a CPU?

**Hypothesis H1.** Adding a calibrated abstention threshold (with REFER) to the fine-tuned model
increases the precision of issued diagnoses, at the cost of lower coverage (fewer photos diagnosed).
The **controlled design factor** is the abstention policy. Model, data split, test cases and hardware
are held fixed.

## 1.3 Objectives and contribution

1. Build an end-to-end agent with a visible loop: observe → check quality → infer → decide → act → log.
2. Compare it, on the same frozen test cases, with two trivial baselines and a reasonable baseline
   (frozen MobileNetV2), and run ablations of the quality gate and the threshold.
3. Report precision of issued diagnoses, coverage, calibration, latency and a failure analysis.

Our contribution is a **carefully evaluated agent design**, not a new network. It combines (i) a
leakage-controlled, de-duplicated split of the raw CCMT cassava and maize images, (ii) a photo-quality
gate with cut-offs set from data, (iii) temperature calibration and a threshold chosen on validation
data by a rule fixed in advance, and (iv) a single, honest test-set evaluation that reports
precision–coverage trade-offs and real failures.

# 2. Related work

**Image-based plant disease recognition.** Mohanty, Hughes and Salathé (2016) trained CNNs on 54,306
PlantVillage leaf images (38 classes) and reached about 99% accuracy. The images, however, were taken
on uniform backgrounds, and accuracy fell sharply on images from other sources. Barbedo (2018) analysed
the factors that limit deep learning for plant pathology: small and unrepresentative datasets, busy
backgrounds, symptom variability, and several disorders on one leaf. These are the same issues our
failure analysis meets.

**Cassava-specific systems.** Ramcharan et al. (2017) applied transfer learning to field images from
Tanzania (2,756 images, six classes) and reported 93% overall accuracy on held-out data. Ramcharan et
al. (2019) deployed an object-detection model in a mobile app and tested it on 720 field leaflets. F1
dropped by 32% compared with curated test images, mostly through lower recall, and the authors
stressed tuning for real-world conditions. Mwebaze et al. (2019) released the iCassava challenge
dataset of labelled and unlabelled field images from Uganda to encourage better fine-grained cassava
classification. None of these works reports **abstention**: every image receives a label.

**The CCMT dataset.** Mensah et al. (2023) published raw and augmented images of cashew, cassava,
maize and tomato collected on farms in Ghana and validated by plant virologists. They provide data,
not a decision-support evaluation. Because the dataset contains near-identical photos (Section 3.3),
a naive random split can put copies of one photo in both training and test sets and inflate scores.

**Efficient models, calibration and abstention.** MobileNetV2 (Sandler et al., 2018) uses inverted
residual blocks to run on mobile CPUs. Guo et al. (2017) showed that modern networks are over-confident
and that one-parameter **temperature scaling** largely fixes calibration. Geifman and El-Yaniv (2017)
formalised **selective classification** for deep networks: thresholding the softmax response trades
coverage for lower error. Hendrycks and Gimpel (2017) showed that maximum softmax probability is a
useful but imperfect signal for detecting misclassified and out-of-distribution inputs. For photo
quality, the variance of the Laplacian is a standard, fast focus measure (Pertuz et al., 2013).

**Table 1. Literature and novelty comparison matrix**

| Prior study | Method / data | Evaluation & limitation | Our defensible difference |
|---|---|---|---|
| Mohanty et al. (2016) | CNNs (AlexNet, GoogLeNet); PlantVillage, lab-style backgrounds | Accuracy/F1 only; poor transfer to field images; always answers | Field images from Ghana; agent can refuse (RETAKE/REFER); reports precision of issued diagnoses |
| Ramcharan et al. (2017) | Transfer learning (Inception v3); 2,756 Tanzanian cassava field images | Per-class accuracy; no calibration or abstention; no de-duplication reported | Cassava **and** maize (12 classes); phash de-duplication before splitting; calibrated threshold |
| Ramcharan et al. (2019) | Mobile object detector; app tested on 720 field leaflets | Shows a 32% F1 drop in real use, but the app still answers every image | Explicit low-confidence REFER and photo-quality RETAKE; precision–coverage reported |
| Mensah et al. (2023) | CCMT dataset, Ghana; raw + augmented images | Dataset paper; no agent or abstention evaluation | Uses the CCMT raw images in an abstaining agent, with a de-duplicated split and a frozen test |
| Geifman & El-Yaniv (2017); Guo et al. (2017) | Softmax-response selective classification; temperature scaling (ImageNet, CIFAR) | Generic benchmarks; no crop-disease or low-resource deployment | Applies both to a deployed, CPU-only crop agent with a pre-registered threshold rule |

**Gap.** Crop-disease work mostly reports accuracy of always-answering classifiers, and calibration
and abstention work mostly uses generic benchmarks. We test how much a calibrated abstention policy
plus a quality gate changes the **trustworthiness of the answers actually given** on Ghanaian
cassava and maize photos, using a leakage-controlled split.

# 3. Methodology and agent design

## 3.1 Agent specification (PEAS)

**Table 2. Agent specification**

| Component | ANANSE |
|---|---|
| Goal | Give a farmer a trustworthy first indication of a cassava/maize leaf problem, or safely decline |
| Environment | Farmer's phone camera and a web page; photos vary in focus, light, background and subject |
| Observations | Crop choice (cassava or maize) and one RGB photo; nothing else (no name, phone, location) |
| State / memory | Stateless per photo; fixed knowledge: model weights, temperature, threshold, quality cut-offs, guidance.json |
| Decision policy | (1) quality gate → RETAKE if blurry/dark/bright; (2) calibrated, crop-masked probabilities; (3) top probability ≥ 0.50 → DIAGNOSE, else REFER |
| Actions / outputs | DIAGNOSE card (problem name, High/Medium confidence, sourced guidance, "confirm with an extension officer"); RETAKE card (reason + tips); REFER card |
| Success measure | Precision of issued diagnoses (≥ 0.90), macro-F1 of the model (≥ 0.85), coverage, CPU latency (< 2 s) |
| Failure / safeguard | Wrong confident diagnosis → threshold + mandatory officer confirmation; bad photo → RETAKE; unsupported advice → guidance only from cited sources, no pesticide names or doses; privacy → no photo stored |

## 3.2 Architecture and agent loop

![Figure 1. ANANSE system architecture. Top: offline pipeline on Kaggle. Bottom: online agent. Humans in the loop (farmer, extension officer), data boundaries and the log are marked.](docs/figures/architecture.png)

![Figure 2. The agent loop executed for every photo.](docs/figures/agent_loop.png)

The online loop (Figure 2) is implemented in `ananse/agent.py`. `choose_action()` contains the three
rules and has no side effects, so the evaluation notebooks run **exactly** the deployed rules. Every
decision returns an `evidence` record (quality scores and cut-offs, top-3 probabilities, threshold).
The app shows it as an "agent trace", and the log stores a case ID and the rule that fired.

## 3.3 Dataset, cleaning and split

We used the **raw** (non-augmented) cassava and maize folders of CCMT (Mensah et al., 2023; CC BY 4.0)
from a Kaggle mirror. Augmented copies were excluded because they are transformations of the raw
photos and would leak between splits. Notebook 01 performed these steps:

- **12,866** images found in 12 classes; **69** unreadable files skipped.
- **Near-duplicate removal:** perceptual hash (pHash), Hamming distance ≤ 4, grouped with union-find.
  **752** images were removed. In **225** groups the copies carried *different* labels (171 of them
  maize leaf blight + maize leaf spot), so every image in those groups was dropped.
- **12,045** images kept. Stratified 70/15/15 split with seed 42: **8,431 train / 1,807 validation /
  1,807 test**.
- The split is stored in `data/splits.csv`. The frozen test list with case IDs T0001–T1807 is
  `evaluation/test_case_ids.csv`.

Classes are imbalanced: from 2,536 images (cassava bacterial blight) down to 203 (maize healthy, 30
in test). Leakage checks (Table 6) found no path in two splits and no removed duplicate left in any split.

## 3.4 Baselines and proposed design

- **Trivial baseline 1:** always predict the most common training class.
- **Trivial baseline 2:** predict the most common training class *of the chosen crop*.
- **Reasonable baseline:** ImageNet MobileNetV2 with a frozen backbone and a new softmax head
  (dropout 0.3; Adam 1e-3; 10 epochs), notebook 02.
- **Model improvement:** fine-tune the top 30 layers with BatchNorm layers kept frozen (19 trainable
  layers), Adam 1e-5, train-only augmentation (rotation ±20°, zoom 0.1, brightness and contrast 0.2),
  balanced class weights (0.40 to 4.95), early stopping (patience 4), notebook 03.
- **Proposed agent (the controlled factor):** the fine-tuned model plus (a) the quality gate,
  (b) crop masking (probabilities renormalised over the chosen crop's classes), (c) temperature
  scaling and (d) a REFER threshold.

## 3.5 Calibration and threshold rule (fixed before testing)

Temperature *T* was fitted on validation logits by minimising negative log-likelihood over a grid of
1,000 values (0.05–10). The threshold rule was written down before any test data were used: **choose
the lowest threshold in {0.50, 0.55, …, 0.95} whose validation precision of accepted, crop-masked
predictions is ≥ 0.90.** The quality cut-offs came from 600 good training photos. The blur scores
had a 1st percentile of 3.8 and a median of 237, so `blur_min = 5.0` (rejecting about 1–2% of good
photos). The starting value of 100 would have rejected 25.7%. Brightness must be within 40–220 on a
0–255 scale. All numbers live in `config.json`.

## 3.6 Evaluation protocol

Metrics were chosen before the test run: macro-F1 and accuracy (always-answering variants); precision
of issued diagnoses and coverage (abstaining variants); share of DIAGNOSE/REFER/RETAKE; CPU latency
(quality check + model, image decoding excluded); 95% confidence intervals from 1,000 bootstrap
resamples (seed 42). The test set was opened **once**, in notebook 05, through the deployed `.tflite`
model and the app's own functions. Notebook 06 scores the frozen baseline on the same cases and
changes nothing. `evaluation/make_tables.py` regenerates every table from the saved predictions.

## 3.7 Data permissions and ethics pathway

CCMT is public under CC BY 4.0. The authors state that the images were de-identified and validated by
experts. We cite the source, link the licence and document our changes (`data/LICENCE.txt`). **No
human participants were involved:** no interviews, user tests or personal data. University ethics
approval was therefore not required for the work reported here. Any future farmer testing must first
go through the lecturer and the University of Ghana ethics process (handbook §5.1).

# 4. Implementation

**Table 3. Software and key parameters**

| Item | Value |
|---|---|
| Training | Kaggle notebooks 01–06 (Kaggle GPU for 02–04, CPU for 05–06), TensorFlow/Keras, seed 42 |
| Model | MobileNetV2 (ImageNet weights), 224×224 input, 12-logit head; float32 TFLite, 8.9 MB |
| Agent / app | Python 3.11; NumPy; OpenCV (headless); Pillow; Gradio 6.32.0; ai-edge-litert (TFLite runtime) |
| Hosting | Render free web service (512 MB RAM, CPU); also runs on a laptop |
| Quality gate | Variance of Laplacian at 512 px long side ≥ 5.0; mean brightness 40–220 |
| Calibration | T = 1.1859 (validation NLL 0.3001 → 0.2945; ECE 0.0297 → 0.0085, 15 bins) |
| Threshold | 0.50 (validation precision 0.905, coverage 0.971) |
| Confidence words | "High confidence" if ≥ 0.90, else "Medium confidence" (only for DIAGNOSE) |
| Tests | 32 automated pytest checks with fake models: normal, boundary and failure cases |

**Workflow.** `app.py` receives the crop and photo and calls `Agent.decide()`. `quality.py` computes
blur and brightness. `model.py` resizes to 224×224, scales to [−1, 1], runs the TFLite interpreter,
divides the logits by *T*, applies softmax and masks to the chosen crop. `agent.py` applies the rules.
`cards.py` formats the answer in plain English, using guidance text only from `guidance.json` (each
entry cites a published source: FAO, CABI, icipe, university extension services and others).
`logger.py` appends one CSV row per case.

**Export check.** The TFLite model agreed with the Keras model on 100% of 100 validation images
(maximum probability difference 0.000007). The app's PIL resizing agreed with the training pipeline
on 99.0% of top-1 labels.

**Safety and error handling.** An unknown crop raises an error and the app asks the user to choose
one. A missing photo returns "Please add a photo". A missing model file or runtime gives a clear
message, and there is a demo mode with a visible banner. Greyscale or RGBA images are converted to
RGB. Photos are not saved, and Gradio's temporary upload cache is deleted after 600 s. Analytics are
switched off.

**Constraints.** No LLM and no paid API. CPU only. No personal data. All tunable numbers live in one
file. The test set can be loaded only with an explicit `allow_test=True` flag, used only in notebooks 05–06.

# 5. Results and discussion

## 5.1 Validation (development) results

On validation, the frozen baseline reached accuracy 0.873 / macro-F1 0.866. Fine-tuning raised this
to 0.890 / **0.882**. The largest gains were on fall armyworm (+0.07 F1), maize leaf blight (+0.06)
and cassava brown spot (+0.04). Temperature scaling (T = 1.19) cut calibration error (ECE) from 0.030
to 0.009. On validation, threshold 0.50 gave precision 0.905 at coverage 0.971. Its 95% Wilson lower
bound was 0.890, which already warned that the test result could fall just below 0.90. A stricter
rule (lower bound ≥ 0.90, giving threshold 0.60) was considered and rejected **before testing**, to
keep the pre-registered protocol.

## 5.2 Main comparison on the frozen test set

**Table 4. Baselines, proposed agent and ablations on the same 1,807 test cases**

| Variant | Accuracy | Macro-F1 | Coverage | Precision of diagnoses given | CPU ms / photo |
|---|---|---|---|---|---|
| Trivial: most common training class | 0.210 | 0.029 | 1.000 | 0.210 | ~0 |
| Trivial: most common class of chosen crop | 0.295 | 0.072 | 1.000 | 0.295 | ~0 |
| Reasonable baseline: frozen MobileNetV2 (notebook 02) | [nb 06] | [nb 06] | 1.000 | [nb 06] | [nb 06] |
| Fine-tuned, no crop mask, no abstention | 0.885 | 0.889 | 1.000 | 0.885 | 17.9 |
| Fine-tuned + crop mask, no abstention | 0.887 | **0.891** | 1.000 | 0.887 | 17.9 |
| Ablation: threshold 0.50, **no** quality gate | – | – | 0.976 | 0.898 | 17.9 |
| Ablation: quality gate, **no** threshold | – | – | 0.985 | 0.887 | 17.9 |
| **Proposed agent** (gate + mask + T + threshold 0.50) | – | – | **0.961** | **0.898** | **17.9** |

*Cells marked [nb 06] are filled from `results/baseline_test_summary.json` after notebook 06 runs.
Accuracy and macro-F1 apply only to variants that label every image.*

**Table 5. Research-question answers (test set, 95% bootstrap CIs)**

| Question | Target | Result | 95% CI | Met? |
|---|---|---|---|---|
| Macro-F1, 12 classes (crop-masked) | ≥ 0.85 | 0.891 (12-class argmax: 0.889) | 0.875–0.906 | **Yes** |
| Threshold raises precision of diagnoses | higher | 0.887 → 0.898 | – | **Yes** (+1.1 points) |
| Precision of issued diagnoses | ≥ 0.90 | 0.898 (1,559 / 1,736) | 0.882–0.912 | **No** (by 0.002) |
| CPU time per photo | < 2 s | 17.9 ms mean (p95 19.4, max 72) | – | **Yes** |

The fine-tuned model is far above both trivial baselines (macro-F1 0.891 vs 0.072) and above the
0.85 target, with the whole confidence interval above it. Test macro-F1 is slightly *higher* than
validation (0.889 vs 0.882), so there is no sign that development choices over-fitted the validation
set. Crop masking adds a small, consistent gain (accuracy +0.002) because it rules out answers from
the wrong crop.

H1 is **supported in direction but not in size**. The threshold increased precision (0.887 → 0.898),
and so did the full agent, but the gain was smaller than needed. The target 0.90 lies inside the
confidence interval, so the shortfall is not statistically meaningful. By our pre-registered rule,
however, it is reported as **not met**. We did **not** re-choose the threshold after seeing the test
data. Table 7 shows that 0.55 would have given 0.909, but choosing it now would leak the test set.

The **ablations** separate the parts. The quality gate on its own does not raise precision (0.887),
because the 28 rejected photos were mostly ones the model would have got right (Section 5.4). The
threshold provides almost all of the precision gain. The gate's value is in rejecting genuinely bad
photos, which are rare in this curated dataset but common in the field.

![Figure 3. Test precision of diagnoses and coverage against the confidence threshold. The dotted line marks the threshold fixed on validation (0.50); the dashed line marks the 0.90 precision target.](results/precision_coverage_test.png){width=80%}

## 5.3 What abstention buys and costs

**Table 6. Split integrity and leakage checks**

| Check | Result |
|---|---|
| Images in train / validation / test | 8,431 / 1,807 / 1,807 |
| Image paths in more than one split | 0 |
| Removed near-duplicates still in a split | 0 |
| Test images scored by notebook 05 (each once) | 1,807 |
| Threshold fixed on validation before the test run | 0.50 |

**Table 7. Threshold trade-off on test (descriptive only, not used for selection)**

| Threshold | Diagnoses | Wrong | Referred | Referred but model was right | Precision | Coverage of good photos |
|---|---|---|---|---|---|---|
| none | 1,779 | 201 | 0 | 0 | 0.887 | 1.000 |
| **0.50** | **1,736** | **177** | **43** | **19** | **0.898** | **0.976** |
| 0.60 | 1,640 | 137 | 139 | 75 | 0.916 | 0.922 |
| 0.70 | 1,534 | 98 | 245 | 142 | 0.936 | 0.862 |
| 0.80 | 1,405 | 69 | 374 | 242 | 0.951 | 0.790 |
| 0.90 | 1,203 | 26 | 576 | 401 | 0.978 | 0.676 |

**Table 8. Outcome of each agent action on test**

| Action | Cases | Share | Model's guess right | Guess wrong | Guess accuracy |
|---|---|---|---|---|---|
| DIAGNOSE | 1,736 | 96.1% | 1,559 | 177 | 0.898 |
| REFER | 43 | 2.4% | 19 | 24 | 0.442 |
| RETAKE | 28 | 1.5% | 25 | 3 | 0.893 |

REFER worked as designed. The model's guess was right only 44% of the time on referred photos,
against 90% on diagnosed ones. At 0.50 the threshold removed 24 wrong diagnoses at the cost of 19
correct ones. Stricter thresholds remove more errors but refer many more correct answers (Table 7).
Under a simple cost model (+1 per correct diagnosis, −c per wrong one, 0 for REFER/RETAKE), the agent
is marginally worse than "diagnose everything" when errors cost the same as correct answers help
(c = 1: 0.765 vs 0.774). It is better once a wrong diagnosis costs twice as much (0.667 vs 0.661) or
five times as much (0.373 vs 0.323). For a farmer, a wrong treatment or a missed disease is plausibly
costlier than a referral, so abstention is valuable. These costs are illustrative, not measured farm losses.

## 5.4 Per-class results and error analysis

**Table 9. Per-class test results (crop-masked model, and diagnoses issued by the agent)**

| Class | Test images | Recall | F1 | Agent diagnoses | Precision of those diagnoses |
|---|---|---|---|---|---|
| cassava_bacterial_blight | 380 | 0.903 | 0.873 | 399 | 0.857 |
| cassava_brown_spot | 217 | 0.774 | 0.818 | 190 | 0.868 |
| cassava_green_mite | 150 | 0.900 | 0.891 | 148 | 0.892 |
| cassava_healthy | 175 | 0.971 | 0.955 | 177 | 0.944 |
| cassava_mosaic | 165 | 0.897 | 0.931 | 150 | 0.973 |
| maize_fall_armyworm | 42 | 0.976 | 0.988 | 41 | 1.000 |
| maize_grasshopper | 100 | 0.970 | 0.965 | 93 | 0.989 |
| maize_healthy | 30 | 0.967 | 0.773 | 43 | 0.674 |
| maize_leaf_beetle | 139 | 0.950 | 0.964 | 112 | 0.991 |
| maize_leaf_blight | 118 | 0.822 | 0.843 | 107 | 0.888 |
| maize_leaf_spot | 153 | 0.817 | 0.799 | 154 | 0.799 |
| maize_streak_virus | 138 | 0.855 | 0.894 | 122 | 0.951 |

![Figure 4. Row-normalised test confusion matrix (12-class model output).](results/confusion_matrix_normalised.png){width=78%}

**Table 10. Five of the logged failures (real test cases; full log in `results/tables/failure_log.csv`)**

| Case | Expected | Agent output | Confidence | Likely reason (category) |
|---|---|---|---|---|
| T1546 | maize_leaf_spot | DIAGNOSE maize_healthy | 0.998 | Few, small spots read as healthy; rare class has a high class weight (*class imbalance*) |
| T1001 | cassava_mosaic | DIAGNOSE cassava_green_mite | 0.997 | Both cause yellow mottling and leaf distortion (*similar symptoms*) |
| T0011 | cassava_bacterial_blight | DIAGNOSE cassava_brown_spot | 0.994 | Angular brown lesions in both diseases (*similar lesions*) |
| T0410 | cassava_brown_spot | DIAGNOSE cassava_bacterial_blight | 0.992 | Same pair in reverse, the most frequent confusion (44 cases) |
| T1144 | maize_grasshopper | RETAKE (blur 4.1 < 5) | – (would be 0.937, correct) | Sharp insect, soft background lowers whole-image blur score (*quality-gate false alarm*) |

Further logged failures: T1528 and T0297 (disease read as healthy), T0258 (bacterial blight read as
green mite), T0554 (brown spot read as bacterial blight), T1191 (unnecessary RETAKE). By type, the 177
wrong diagnoses were: brown spot ↔ bacterial blight 67; maize blight/spot/streak overlap 47; other
visual confusions 35; disease read as healthy 24; healthy read as diseased 4. A further 25 photos got
an unnecessary RETAKE.

**Interpretation.**

1. **Label overlap.** The largest error groups match the data audit. 171 duplicate groups had been
   filed under both maize leaf blight and leaf spot, which suggests label noise between these classes.
2. **Class imbalance.** maize_healthy has high recall (0.967) but low precision (0.674). The large
   class weight (4.95) pushes uncertain maize leaves towards "healthy", and the 30 test images make
   the estimate unstable.
3. **Confident errors.** The most damaging errors are confident (≥ 0.98), so no threshold below 0.99
   would catch them. This is a known limit of softmax confidence (Hendrycks & Gimpel, 2017).
4. **Quality gate.** All 28 RETAKEs were close-ups of maize leaf beetles (22) or grasshoppers (6),
   flagged as blurry because the whole-image blur score is lowered by a soft background.

## 5.5 Traced cases (normal, ambiguous, failure)

**Table 11. Cases traced end-to-end through the deployed pipeline**

| Case | Input | Intermediate evidence | Action | Judgement |
|---|---|---|---|---|
| T0001 (normal) | cassava, bacterial blight photo | blur 536 ≥ 5, brightness 136; top guess bacterial blight 0.973 ≥ 0.50 | DIAGNOSE bacterial blight, "High confidence" + guidance | Correct |
| T0165 (ambiguous) | cassava, bacterial blight photo | quality passed; top guess brown spot **0.496** < 0.50 | REFER | Correct, safe abstention (the guess was wrong) |
| T1144 (failure) | maize, grasshopper photo | blur **4.1** < 5 → model not run | RETAKE ("blurry") | Unnecessary; model would have been right |
| OOD (failure) | maize, random-noise image (not a leaf) | quality passed (blur 9,705; brightness 127); top guess maize leaf beetle **0.95** | DIAGNOSE leaf beetle | **Wrong**: confident answer outside the training distribution |
| Incomplete | crop chosen, no photo | input handler: image missing | message "Please add a photo" | Correct, safe handling |

Notebook 06 saves the top-3 probabilities and thumbnails for each traced case
(`results/traced_cases.json`). The live app shows the same trace under "How ANANSE decided".

## 5.6 Field check on the team's own photos

[PENDING: the team photographs 30–50 cassava and maize leaves (leaves only, no people, phone
location switched off) and runs `python evaluation/field_check.py`. The results table
`results/tables/field_check.md` is pasted here, with team labels marked as not expert-confirmed.]

## 5.7 Threats to validity

- **Distribution shift:** CCMT photos are curated field photos. Real farmer photos (other phones,
  light, backgrounds, several problems per leaf) may perform worse, as Ramcharan et al. (2019) saw.
- **Single split and single seed:** one training run (seed 42). Variation across seeds was not
  measured within the GPU budget. Bootstrap intervals cover sampling of test cases only.
- **Label noise:** the label conflicts found by de-duplication suggest some mislabelled images remain,
  which lowers measured scores and may teach the model wrong boundaries.
- **Small classes:** maize healthy (30 test images) and fall armyworm (42) have wide uncertainty.
- **Same source for train and test:** both come from CCMT, so the test is not an external validation.
- **No user evaluation:** usability, comprehension of cards and trust were not measured with farmers.

# 6. Ethics, limitations and conclusion

**Privacy and consent.** ANANSE collects no names, phone numbers, locations or photos. The log holds
only a random case ID, crop, two quality scores, the label, confidence, action and reason. No human
participants were recruited, and no feedback is reported as coming from farmers.

**Safety and deployment boundaries.** Agriculture affects livelihoods, so ANANSE (i) never diagnoses
without telling the farmer to confirm with an extension officer, (ii) refers when uncertain, (iii)
never names pesticides or doses, and (iv) shows guidance only from cited published sources. It is a
student research prototype: **not** for decisions on spraying, uprooting or selling crops without an
officer, **not** for crops other than cassava and maize, and **not** for diagnosis of human or animal
health. The out-of-distribution failure (a confident answer on a non-leaf image) is the most important
unresolved risk.

**Limitations.** English-only interface. Internet needed for the hosted demo. The free host sleeps
after 15 minutes of inactivity and resets its log on restart. Guidance entries summarise sources that
are partly non-Ghanaian.

**Lessons.** Data cleaning mattered as much as modelling: de-duplication exposed label conflicts
that explain the main errors. A threshold chosen by a rule with no safety margin can miss its target
on new data, so a confidence bound should be used instead of a point estimate. A quality gate tuned
on whole-image statistics penalises close-up insect photos.

**Future work.**

1. Choose the threshold with a lower confidence bound and test it on a **new** test set.
2. Add an out-of-distribution check (e.g. a "not a leaf" class or a feature-distance test).
3. Measure blur on the sharpest region instead of the whole image.
4. Collect a small, ethically approved set of real farmer photos for external validation.
5. Add Twi and other local-language cards.
6. Run several seeds and report variance.

**Conclusion.** A fine-tuned MobileNetV2 inside a simple, transparent agent reached a test macro-F1
of 0.889, far above trivial baselines, and ran in about 18 ms per photo on a CPU. The calibrated
abstention policy raised the precision of the diagnoses actually given from 0.887 to 0.898 while
answering 96% of photos, just short of the 0.90 target. REFER and RETAKE make the agent's
uncertainty visible, but they do not yet protect against confident errors on unfamiliar images.

# References

Barbedo, J. G. A. (2018). Factors influencing the use of deep learning for plant disease recognition. *Biosystems Engineering, 172*, 84–91. https://doi.org/10.1016/j.biosystemseng.2018.05.013

Gebru, T., Morgenstern, J., Vecchione, B., Vaughan, J. W., Wallach, H., Daumé III, H., & Crawford, K. (2021). Datasheets for datasets. *Communications of the ACM, 64*(12), 86–92.

Geifman, Y., & El-Yaniv, R. (2017). Selective classification for deep neural networks. In *Advances in Neural Information Processing Systems 30* (NIPS 2017). arXiv:1705.08500.

Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. In *Proceedings of the 34th International Conference on Machine Learning* (PMLR 70, pp. 1321–1330).

Hendrycks, D., & Gimpel, K. (2017). A baseline for detecting misclassified and out-of-distribution examples in neural networks. In *International Conference on Learning Representations (ICLR)*.

Mensah, P. K., Akoto-Adjepong, V., Adu, K., Ayidzoe, M. A., Bediako, E. A., Nyarko-Boateng, O., Boateng, S., Donkor, E. F., Bawah, F. U., Awarayi, N. S., Nimbe, P., Nti, I. K., Abdulai, M., Adjei, R. R., Opoku, M., Abdulai, S., & Amu-Mensah, F. (2023). CCMT: Dataset for crop pest and disease detection. *Data in Brief, 49*, 109306. https://doi.org/10.1016/j.dib.2023.109306 (data: https://doi.org/10.17632/bwh3zbpkpv.1)

Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D., & Gebru, T. (2019). Model cards for model reporting. In *Proceedings of the Conference on Fairness, Accountability, and Transparency (FAT\*)* (pp. 220–229).

Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science, 7*, 1419. https://doi.org/10.3389/fpls.2016.01419

Mwebaze, E., Gebru, T., Frome, A., Nsumba, S., & Tusubira, J. (2019). iCassava 2019 fine-grained visual categorization challenge. arXiv:1908.02900.

Pertuz, S., Puig, D., & Garcia, M. A. (2013). Analysis of focus measure operators for shape-from-focus. *Pattern Recognition, 46*(5), 1415–1432. https://doi.org/10.1016/j.patcog.2012.11.011

Ramcharan, A., Baranowski, K., McCloskey, P., Ahmed, B., Legg, J., & Hughes, D. P. (2017). Deep learning for image-based cassava disease detection. *Frontiers in Plant Science, 8*, 1852. https://doi.org/10.3389/fpls.2017.01852

Ramcharan, A., McCloskey, P., Baranowski, K., Mbilinyi, N., Mrisho, L., Ndalahwa, M., Legg, J., & Hughes, D. P. (2019). A mobile-based deep learning model for cassava disease diagnosis. *Frontiers in Plant Science, 10*, 272. https://doi.org/10.3389/fpls.2019.00272

Russell, S., & Norvig, P. (2021). *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson.

Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 4510–4520).

Guidance-card sources (FAO, CABI PlantwisePlus, icipe, Pacific Pests, Pathogens & Weeds, university extension services and others) are listed per class in `guidance.json`.

# Appendix A. Code location and reproduction

- Repository: <https://github.com/josephamuasi001/Ananse-----> (README Parts A–C). Live app: <https://ananse.onrender.com/>.
- Reproduce training: Kaggle notebooks `01_data_prep` → `02_baseline` → `03_finetune` →
  `04_calibrate_threshold` → `05_evaluate` (run once) → `06_baseline_and_traces`.
- Reproduce every results table without a GPU: `python evaluation/make_tables.py`. Figures 1–2:
  `python docs/make_figures.py`.
- Run the tests: `pytest` (32 checks). Run the app: `python app.py`.

# Appendix B. Automated tests (summary)

The tests cover the following, using fake models (no network or GPU needed):

- the three action rules, including the exact-threshold boundary;
- blurry, dark and bright photos;
- the crop mask;
- unknown crop and missing image;
- exactly one log row per decision, with only the allowed columns, a reason and a unique case ID;
- the evidence trace;
- the guidance cards (officer warning, no guess in REFER, placeholder detection, demo banner);
- calibration maths (NLL, temperature fit, ECE, threshold sweep and selection);
- configuration sanity and the test-set lock.

# Appendix C. Team members and roles

| Member | Role (team roadmap) |
|---|---|
| Joseph Amuasi [ID] | Team lead: integration, decision logic and logger, deployment, report |
| Roland Yeboah Tenkorang [ID] | ML & backend: training, calibration, threshold, export |
| Antwi Gladys Anobea [ID] | Data & research: dataset, splits, guidance content, literature |
| Wendy Afi Adeti [ID] | UI/UX & frontend: app, result cards, slides, demo video |
| Sadiq Moro Ayariga [ID] | Testing: quality check, unit tests, evaluation, field check |

Individual contributions, dated evidence and the AI-use disclosure: document 07.

# Appendix D. Related documents

Data datasheet (04), system card (05), demonstration script (06), team contribution and AI-use log
(07) and research summary (08) are in `docs/`. Raw test predictions are in
`results/test_predictions.csv`, and the frozen case list is in `evaluation/test_case_ids.csv`.
