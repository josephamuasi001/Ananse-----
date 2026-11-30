---
title: "G##_M2 – ANANSE: Proposal and Agent Design"
subtitle: "DCIT 313 · Milestone 2 (Proposal, agent design, baseline plan and data/ethics pathway)"
author: "Team [G##]: Joseph Amuasi [ID], Roland Yeboah Tenkorang [ID], Antwi Gladys Anobea [ID], Wendy Afi Adeti [ID], Sadiq Moro Ayariga [ID]"
date: "26 November 2026"
---

# 1. Problem statement

When cassava or maize leaves show spots, mottling or insect damage, a Ghanaian smallholder farmer
usually needs an agricultural extension officer to say what the problem is, and an officer may not
be available quickly. Phone photos are easy to take, but published leaf-disease classifiers label
every image, even blurred, dark or ambiguous ones (Mohanty et al., 2016; Ramcharan et al., 2017), and
lose accuracy in real fields (Ramcharan et al., 2019).

**Beneficiaries:** smallholder cassava and maize farmers (users) and extension officers (receive
referrals). **Limitation addressed:** classifiers that never say "I don't know".

# 2. Related work and novelty matrix

| Prior study | Method / data | Evaluation & limitation | What our study tests |
|---|---|---|---|
| Mohanty et al. (2016), *Front. Plant Sci.* 7:1419 | CNNs on PlantVillage (54,306 lab-style images, 38 classes) | ~99% accuracy; weak on field images; no abstention | Field images from Ghana; precision of issued diagnoses with abstention |
| Ramcharan et al. (2017), *Front. Plant Sci.* 8:1852 | Transfer learning, 2,756 cassava field images (Tanzania) | 93% accuracy on held-out data; always answers | Cassava + maize, 12 classes; calibrated REFER threshold |
| Ramcharan et al. (2019), *Front. Plant Sci.* 10:272 | Mobile detector; app tested on 720 leaflets | F1 fell by 32% in real use; no reject option | Quality gate (RETAKE) + REFER; report coverage cost |
| Mensah et al. (2023), *Data in Brief* 49:109306 | CCMT dataset, Ghana | Data paper; no agent evaluation | Leakage-controlled split of CCMT raw images; agent evaluation |
| Geifman & El-Yaniv (2017), NIPS; Guo et al. (2017), ICML | Selective classification; temperature scaling | Generic benchmarks (ImageNet, CIFAR) | Applied to a CPU-only crop agent, threshold fixed in advance |

# 3. Research question and hypothesis

**RQ.** Can a MobileNetV2 fine-tuned on Ghanaian field images reach macro-F1 ≥ 0.85 on 12 cassava and
maize classes, and does a confidence threshold chosen on validation data raise the precision of
issued diagnoses to ≥ 0.90, with under 2 s per image on a CPU?

**H1.** A calibrated abstention threshold increases the precision of issued diagnoses but lowers
coverage. **Controlled factor:** the abstention policy (none vs calibrated threshold), with the same
model, split, test cases and hardware.

# 4. Agent specification (PEAS)

| Component | Specification |
|---|---|
| Performance | Precision of issued diagnoses ≥ 0.90; macro-F1 ≥ 0.85; coverage; latency < 2 s on CPU |
| Environment | Farmer's phone camera + web page; varying light, focus, background |
| Actuators (actions) | DIAGNOSE (with sourced guidance + "confirm with an extension officer"), RETAKE, REFER; a log row |
| Sensors (observations) | Crop choice + one RGB photo; no personal data |
| State / knowledge | Model weights, temperature, threshold, quality cut-offs (config.json), guidance.json |
| Decision policy | Quality gate → calibrated, crop-masked CNN probabilities → threshold rule |
| Safeguards | Mandatory officer confirmation; abstention; no pesticide names or doses; no photo stored |

# 5. Architecture

![Proposed architecture (offline training on Kaggle; online agent).](docs/figures/architecture.png)

# 6. Baseline and proposed method

- **Trivial baselines:** majority class overall; majority class within the chosen crop.
- **Reasonable baseline:** ImageNet MobileNetV2 with a frozen backbone and a new softmax head.
- **Proposed:** fine-tune the top layers with class weights and train-only augmentation. Then add
  temperature scaling, crop masking, a photo-quality gate (variance of Laplacian, brightness) and a
  REFER threshold, chosen as the lowest value whose validation precision is ≥ 0.90.
- **Ablations:** remove the threshold; remove the quality gate.

# 7. Dataset and ethics pathway

- **Data:** CCMT raw cassava and maize images (Mensah et al., 2023), CC BY 4.0, from Mendeley Data
  (DOI 10.17632/bwh3zbpkpv.1) or its Kaggle mirror.
- **Access demonstrated:** the Kaggle mirror is attached in notebook 01. It lists 12,866 cassava and
  maize raw images in 12 folders.
- **Quality and leakage control:**
  - exclude the augmented copies;
  - remove near-duplicates with perceptual hashing before a stratified 70/15/15 split (seed 42);
  - lock the test set in code until the final evaluation.
- **Ethics:** no human participants and no personal data, so no ethics application is needed for
  this scope. Any later farmer feedback will first be discussed with the lecturer and go through the
  University of Ghana ethics process. Otherwise a lecturer-approved classroom review will be used.

# 8. Evaluation protocol

- **Metrics chosen in advance:**
  - macro-F1 and accuracy;
  - precision of issued diagnoses and coverage;
  - DIAGNOSE/REFER/RETAKE shares;
  - calibration error (ECE);
  - CPU latency;
  - bootstrap 95% confidence intervals.
- **Comparison:** all variants on the same frozen test cases, evaluated once.
- **Failure analysis:** at least five real failures, with case IDs.
- **Test classes:** normal, ambiguous (REFER) and failure / out-of-distribution.

# 9. Sprint plan and roles

| Dates | Sprint goal | Lead |
|---|---|---|
| 27 Nov – 6 Dec | Data preparation, split, leakage checks, datasheet | Antwi Gladys Anobea (data & research) + Roland Yeboah Tenkorang |
| 7 – 17 Dec | Baseline trained, frozen test list, first results, 5 logged failures (M3) | Roland Yeboah Tenkorang (ML & backend) |
| 18 Dec – 8 Jan | Fine-tuning, calibration, threshold, agent + app + tests, demo (M4) | Roland (model), Joseph Amuasi (agent), Wendy Afi Adeti (app), Sadiq Moro Ayariga (tests) |
| 9 – 14 Jan | Final evaluation, report, system card, viva practice | Joseph Amuasi (team lead, report) + all; Sadiq (evaluation) |

# 10. Key risks

| Risk | Mitigation |
|---|---|
| Duplicate images inflate test scores | pHash de-duplication before splitting |
| Label noise between similar diseases | Drop duplicate groups with conflicting labels; report per-class errors |
| Class imbalance (e.g. maize healthy) | Class weights; macro-F1; per-class reporting |
| Model too slow or large for a free CPU host | MobileNetV2 + TFLite; latency measured |
| Unsafe advice | Guidance only from cited sources; no pesticide names or doses; officer confirmation |
| Free GPU/hosting limits | Kaggle notebooks with saved outputs; app also runs on a laptop |
