# models/

| File | Made by | In git? |
|---|---|---|
| `ananse_best.keras` | `03_finetune.ipynb` (Stage 4) | No (too large; keep it on Kaggle) |
| `ananse_v1.tflite` | `04_calibrate_threshold.ipynb` (Stage 5) | Yes |
| `threshold.json` | `04_calibrate_threshold.ipynb` (Stage 5) | Yes |

`ananse_v1.tflite` does not exist yet. Until it does, keep `"fake_model": true`
in `config.json` so the app and tests run without it.
