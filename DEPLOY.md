# Deploying ANANSE to Hugging Face Spaces (free CPU)

The setup: your code lives on **GitHub**. Every push to `main` runs the tests and then copies the
repo to a **Hugging Face Space**, which runs `app.py` for free on CPU.

The Space reads its settings from the block at the top of `README.md`:

```yaml
---
title: ANANSE
emoji: 🌿
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.32.0      # the Gradio version we tested with
python_version: "3.11"
app_file: app.py
pinned: false
---
```

The Space installs `requirements.txt`. That file has no TensorFlow (too big); the model runs with
the small `ai-edge-litert` package instead.

---

## Step 0 · Check before deploying
- [ ] `models/ananse_v1.tflite` and the real `models/threshold.json` are in the repo (from notebook 04).
- [ ] `config.json` has `"fake_model": false`.
- [ ] `pytest` passes and `python app.py` works on your laptop.

(You *can* deploy in demo mode first, with `fake_model: true`; the app shows a DEMO banner.)

## Step 1 · Install Git and Git LFS (once)
- Git: https://git-scm.com/downloads
- Git LFS: https://git-lfs.com, then run `git lfs install` once.

`.gitattributes` already tells Git to store `.tflite`, `.png` and other binary files with LFS.
Hugging Face refuses binary files that are not stored this way.

## Step 2 · Put the code on GitHub
1. On github.com create a **new empty repository** called `ananse` (no README).
2. In PowerShell, inside the project folder:
   ```powershell
   git init -b main
   git add .
   git commit -m "ANANSE first version"
   git remote add origin https://github.com/YOUR-GITHUB-NAME/ananse.git
   git push -u origin main
   ```
   `.gitignore` keeps out `.venv/`, `logs/`, `outputs/` and `.keras` checkpoints.

## Step 3 · Create the Space
1. https://huggingface.co → sign up / log in → **New Space**.
2. Name: `ananse`. SDK: **Gradio**. Hardware: **CPU basic (free)**. Visibility: your choice.
3. Leave it empty; GitHub will fill it.

## Step 4 · Connect GitHub to the Space (once)
1. Hugging Face → avatar → **Settings → Access Tokens → New token**, type **Write**. Copy it.
2. GitHub repo → **Settings → Secrets and variables → Actions**:
   - *Secrets* tab → **New repository secret**: name `HF_TOKEN`, value = the token.
   - *Variables* tab → **New repository variable**: name `HF_SPACE`, value = `YOUR-HF-NAME/ananse`.
3. GitHub repo → **Actions** tab → "Sync to Hugging Face Space" → **Run workflow**
   (or just push any commit).

The workflow (`.github/workflows/sync_to_hf.yml`) first runs `pytest`. **If a test fails, nothing
is deployed**, which is what we want.

## Step 5 · Watch it start
Open `https://huggingface.co/spaces/YOUR-HF-NAME/ananse`. The **Logs** tab shows the build
(2–4 minutes the first time). When it says *Running*, test it on your phone:
- an upload and a webcam photo,
- cassava and maize,
- a deliberately blurry photo (expect RETAKE).

## Updating later
Change code → `git add . ; git commit -m "..." ; git push`. The Space updates by itself.

## Troubleshooting
| Problem | Fix |
|---|---|
| Push rejected: "binary files" | Run `git lfs install`, then `git add --renormalize .`, commit and push again |
| Space log: `No module named ai_edge_litert` | Check that `python_version` in README is 3.10–3.12 |
| Space log: model file not found | `models/ananse_v1.tflite` is missing from the repo, or `fake_model` is false too early |
| Action fails at "Push to Hugging Face" | Check that the token type is **Write** and `HF_SPACE` is exactly `name/space` |
| Gradio version error | Set `sdk_version` in README to the version shown by `pip show gradio` |

## Privacy on the Space
- No photos are stored by our code. Gradio's temporary upload cache is cleared every
  `app.delete_cache_seconds` (600 s).
- `logs/cases.csv` on the Space holds only numbers and labels. Free Spaces lose this file when they
  restart, so for long-term evaluation, download it from time to time.
