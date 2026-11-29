---
title: "ANANSE – Data Datasheet"
subtitle: "DCIT 313 Semester Project · following Gebru et al. (2021), Datasheets for Datasets"
author: "Team [G##]"
date: "January 2027"
---

# 1. Motivation

**Why is this data used?** To train and evaluate ANANSE, an agent that triages cassava and maize leaf
problems from one smartphone-style photo for Ghanaian smallholder farmers.

**Who created the original data?** Mensah, P. K. et al. (2023). *CCMT: Dataset for crop pest and
disease detection.* Data in Brief, 49, 109306. https://doi.org/10.1016/j.dib.2023.109306. The data
itself is on Mendeley Data: https://doi.org/10.17632/bwh3zbpkpv.1.

**Who prepared the version used here?** Team [G##], DCIT 313, University of Ghana (notebook
`01_data_prep.ipynb`).

# 2. Composition

| Item | Value |
|---|---|
| Unit | One RGB photo (JPEG/PNG) of a cassava or maize leaf or plant part, with one class label |
| Crops used | Cassava, maize (cashew and tomato in CCMT were **not** used) |
| Classes | 12: cassava bacterial blight, brown spot, green mite, healthy, mosaic; maize fall armyworm, grasshopper, healthy, leaf beetle, leaf blight, leaf spot, streak virus |
| Version | CCMT **raw** images only; the augmented copies were excluded (they are transformations of the raw photos and would leak across splits) |
| Personal data | None known. The dataset authors state the images were de-identified. The photos show plants, not people |
| Labels | Folder names given by the dataset authors (expert-validated per the authors); mapped to our 12 labels in `config.json → data.folder_aliases` |

**Counts after cleaning** (`data/class_counts.csv`):

| Class | Found | Train | Val | Test | Kept | Removed |
|---|---|---|---|---|---|---|
| cassava_bacterial_blight | 2,614 | 1,775 | 381 | 380 | 2,536 | 78 |
| cassava_brown_spot | 1,481 | 1,016 | 218 | 217 | 1,451 | 30 |
| cassava_green_mite | 1,015 | 697 | 149 | 150 | 996 | 19 |
| cassava_healthy | 1,193 | 813 | 174 | 175 | 1,162 | 31 |
| cassava_mosaic | 1,205 | 768 | 164 | 165 | 1,097 | 108 |
| maize_fall_armyworm | 285 | 198 | 42 | 42 | 282 | 3 |
| maize_grasshopper | 673 | 468 | 101 | 100 | 669 | 4 |
| maize_healthy | 208 | 142 | 31 | 30 | 203 | 5 |
| maize_leaf_beetle | 948 | 649 | 139 | 139 | 927 | 21 |
| maize_leaf_blight | 1,006 | 548 | 117 | 118 | 783 | 223 |
| maize_leaf_spot | 1,259 | 716 | 154 | 153 | 1,023 | 236 |
| maize_streak_virus | 979 | 641 | 137 | 138 | 916 | 63 |
| **Total** | **12,866** | **8,431** | **1,807** | **1,807** | **12,045** | **821** |

"Removed" = 69 unreadable files + 752 near-duplicates.

# 3. Collection process (original data)

According to Mensah et al. (2023), the images were collected on local farms in Ghana and validated by
plant virologists. We did not collect any images ourselves. We downloaded the raw images from a public
Kaggle mirror of the same data (`irakozekelly/crop-pest-and-disease-dataset`, folder
`Raw Data/CCMT Dataset`).

# 4. Pre-processing, cleaning and labelling (our changes)

1. **Folder → label mapping** with explicit aliases (e.g. the misspelt folder "grasshoper" maps to
   `maize_grasshopper`). Unmapped folders are reported, not guessed.
2. **Unreadable files:** 69 maize files that could not be decoded were skipped.
3. **Near-duplicate removal:** perceptual hash (pHash, 64-bit). Images within Hamming distance ≤ 4
   were grouped with union-find. One image per group was kept.
4. **Conflicting labels:** 225 duplicate groups contained the *same* photo under *different* labels.
   We cannot know the true label, so **all** images in these groups were dropped.

| Conflicting label pair | Groups |
|---|---|
| maize_leaf_blight + maize_leaf_spot | 171 |
| maize_leaf_blight + maize_streak_virus | 31 |
| maize_leaf_spot + maize_streak_virus | 17 |
| cassava_bacterial_blight + cassava_brown_spot | 2 |
| cassava_green_mite + cassava_mosaic | 2 |
| cassava_brown_spot + cassava_healthy | 1 |
| maize_healthy + maize_leaf_spot | 1 |

5. **Split:** stratified by label, 70/15/15, seed 42 → `data/splits.csv` (path, crop, label, split).
6. **Frozen evaluation list:** the 1,807 test images, sorted by path, received case IDs T0001–T1807
   (`evaluation/test_case_ids.csv`).
7. **Training-time processing** (not stored): resize to 224×224 with antialiasing; MobileNetV2 scaling
   to [−1, 1]; augmentation on the training split only (rotation ±20°, zoom 0.1, brightness and contrast 0.2).

**Leakage checks:** 0 paths in more than one split; 0 removed duplicates remaining in any split; the
test split was loaded only in notebooks 05 and 06, behind an explicit `allow_test=True` flag
(`results/tables/leakage_checks.csv`).

# 5. Uses

**Used for:** training (train), model selection, calibration and threshold choice (validation), and
one final evaluation (test).

**Should not be used for:**

- claims about real-world farm accuracy without external validation;
- crops or diseases outside the 12 classes;
- any identification of people or places.

# 6. Distribution and licence

CCMT is licensed **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/). It may be shared and
adapted with credit, a licence link and a statement of changes; see `data/LICENCE.txt`.

**Our repository does NOT redistribute the images.** It contains only file paths, labels, split
assignments, counts, the duplicate report and per-image predictions on the test set.

# 7. Maintenance

The split file and cleaning notebook are versioned in the repository. If CCMT is updated, notebook 01
must be re-run, which produces a new split. Results from different splits must not be mixed.

# 8. Known limitations and representativeness

- **Curated field photos.** The images are mostly well-framed single leaves. Real farmer photos may be
  blurrier, darker, show several leaves or problems at once, or have busy backgrounds.
- **Label noise.** The label conflicts above suggest that some remaining images in the maize leaf
  blight / leaf spot / streak classes may be mislabelled.
- **Imbalance.** The largest class has 12.5× more images than the smallest (maize healthy: 203).
  Per-class test results for maize healthy (30) and fall armyworm (42) are uncertain.
- **Coverage.** There are no images of other cassava/maize problems (e.g. cassava brown streak
  disease, nutrient deficiency), mixed infections or other crops. The agent cannot recognise these
  and may give a confident wrong answer.
- **Single source.** Train and test come from the same collection campaign, so the test is not an
  external validation.
- **Quality-gate statistics** (600 training photos): blur score 1st percentile 3.8, 5th 11.4, median
  237; brightness 1st percentile 79.7. These were used to set `blur_min = 5.0`.
