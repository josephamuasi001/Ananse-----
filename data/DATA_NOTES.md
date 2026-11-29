# Data preparation findings (notebook 01, run on Kaggle 2026-11-29)

Source: CCMT raw images (Kaggle mirror `irakozekelly/crop-pest-and-disease-dataset`,
folder `Raw Data/CCMT Dataset`), Cassava and Maize only. Augmented copies were not used.

| Step | Images |
|---|---|
| Found (12 classes) | 12,866 |
| Unreadable/corrupt files skipped (all maize) | 69 |
| Removed as near-duplicates (phash Hamming ≤ 4) | 752 |
| **Kept** | **12,045** (train 8,431 · val 1,807 · test 1,807) |

## Near-duplicates with conflicting labels
225 duplicate groups contained images filed under **different** labels. Every image in those
groups was dropped, because the true label is unknown.

| Label pair | Groups |
|---|---|
| maize_leaf_blight + maize_leaf_spot | 171 |
| maize_leaf_blight + maize_streak_virus | 31 |
| maize_leaf_spot + maize_streak_virus | 17 |
| cassava_bacterial_blight + cassava_brown_spot | 2 |
| cassava_green_mite + cassava_mosaic | 2 |
| cassava_brown_spot + cassava_healthy | 1 |
| maize_healthy + maize_leaf_spot | 1 |

No group mixed cassava with maize. The heavy overlap between maize leaf blight and maize leaf
spot suggests label noise between these two classes in the original dataset. Expect them to be
the most confused pair in the confusion matrix.

## Class balance after cleaning
Largest class: cassava_bacterial_blight (2,536). Smallest: maize_healthy (203; 30 in test) and
maize_fall_armyworm (282; 42 in test). Notebook 03 uses class weights to handle this. Per-class
test scores for the small classes rest on few images, so read them with care.

## Photo-quality cut-off
On 600 good training photos, blur score (variance of Laplacian at 512 px): 1st percentile 3.8,
5th 11.4, median 237. The starting cut-off of 100 would have rejected 25.7 % of good photos, so
`quality.blur_min` was set to **5.0** (about 1–2 % rejected). Brightness was fine (1st percentile 79.7).

Full lists: `class_counts.csv`, `removed_duplicates.csv`.
