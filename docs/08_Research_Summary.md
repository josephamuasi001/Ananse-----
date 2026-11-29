---
title: "ANANSE – One-Page Research Summary"
author: "Team [G##] · DCIT 313, University of Ghana · January 2027"
---

**Problem.** Ghanaian smallholder farmers often cannot get a quick diagnosis when cassava or maize
leaves show damage. Photo-based classifiers could help, but they usually answer every photo, including
blurry or ambiguous ones, and a confident wrong answer can mislead.

**System.** ANANSE is an AI agent (no LLM) that observes a crop choice and one photo and takes one
action:

- **DIAGNOSE:** names the likely problem, gives sourced guidance and says to confirm with an extension officer;
- **RETAKE:** the photo is blurry, dark or bright;
- **REFER:** the model is not confident; see an extension officer.

Its decision core is a fine-tuned MobileNetV2 with temperature calibration, crop masking, a
photo-quality gate and a confidence threshold fixed on validation data. Each case is logged with no
personal data. The app is live at https://ananse.onrender.com/.

**Research question.** Does the fine-tuned model reach macro-F1 ≥ 0.85 on 12 classes, and does a
calibrated threshold raise the precision of issued diagnoses to ≥ 0.90, at < 2 s per photo on a CPU?

**Method.** We used 12,866 raw CCMT images from Ghana (Mensah et al., 2023, CC BY 4.0). We removed
752 near-duplicates (pHash), including every image in 225 duplicate groups with conflicting labels,
and made a stratified 70/15/15 split with seed 42. The comparison used two trivial baselines, a
frozen-backbone baseline, the fine-tuned model, and ablations without the threshold or without the
quality gate. Everything was evaluated **once** on the same frozen test set of 1,807 images.

**Main findings.**

| Question | Target | Result | Met? |
|---|---|---|---|
| Macro-F1 (12 classes) | ≥ 0.85 | **0.889** (CI 0.875–0.906); best trivial baseline 0.072 | Yes |
| Threshold raises precision of diagnoses | higher | 0.887 → **0.898** at 96.1% coverage | Yes |
| Precision of issued diagnoses | ≥ 0.90 | **0.898** (CI 0.882–0.912) | No, by 0.002 |
| CPU time per photo | < 2 s | **18 ms** | Yes |

- REFER was justified: the model's guess was right for only 44% of referred photos, against 90% of
  diagnosed ones.
- The main errors are visually similar lesions: cassava brown spot vs bacterial blight, and maize leaf
  blight / leaf spot / streak virus. The data audit had flagged the maize classes for label conflicts.
- All 28 RETAKEs were insect close-ups flagged by the whole-image blur score.
- Images that are not leaves can still receive confident diagnoses.

**Contribution.** A carefully evaluated, transparent agent design for a Ghanaian crop use-case:

- leakage-controlled data preparation;
- a pre-registered abstention rule;
- an honest single test evaluation with ablations, a precision–coverage analysis and logged failures;
- a working, free-to-host prototype that shows its reasoning ("How ANANSE decided").

**Implications.** Abstention makes answers more trustworthy at a small coverage cost (2.4% referred),
and pays off when a wrong diagnosis costs more than a referral. A threshold chosen from a point
estimate can miss its target on new data, so a confidence bound should be used. Softmax confidence
alone does not catch confident errors on unfamiliar images.

**Next research steps.**

1. Choose the threshold from a lower confidence bound and validate it on a new test set.
2. Add an out-of-distribution ("not a cassava/maize leaf") check.
3. Measure blur on the sharpest region of the photo.
4. Externally validate on real farmer photos, after ethics approval and with extension officers.
5. Add local-language guidance cards.
6. Run multiple training seeds and report the variance.
