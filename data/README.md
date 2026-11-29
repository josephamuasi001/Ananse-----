# Data: provenance, licence and acquisition

| File | What it is |
|---|---|
| `splits.csv` | Every kept image: `path, crop, label, split` (train / val / test), made by notebook 01 with seed 42 |
| `class_counts.csv` | Images per class before and after cleaning, per split |
| `removed_duplicates.csv` | Near-duplicates removed (pHash, Hamming ≤ 4) and their group IDs |
| `DATA_NOTES.md` | Cleaning findings, including label conflicts and the photo-quality statistics |
| `LICENCE.txt` | Full citation of the CCMT dataset, its CC BY 4.0 licence and our changes |

**Source:** CCMT raw images (Mensah et al., 2023, *Data in Brief* 49:109306; data DOI
10.17632/bwh3zbpkpv.1), downloaded from the Kaggle mirror `irakozekelly/crop-pest-and-disease-dataset`.
The images themselves are **not** in this repository. Attach the Kaggle dataset to the notebooks
(README, Part B).

**Frozen evaluation cases:** `../evaluation/test_case_ids.csv` (T0001–T1807).

**Full datasheet:** [`../docs/04_Data_Datasheet.md`](../docs/04_Data_Datasheet.md).
