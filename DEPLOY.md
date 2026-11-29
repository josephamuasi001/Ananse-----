# Deploying ANANSE to Render (free web host)

How it works: your code lives on **GitHub**. Render watches the `main` branch, and every push
rebuilds and restarts the app. GitHub Actions runs the tests on each push (`.github/workflows/tests.yml`).

Why Render and not Hugging Face Spaces: since 2026, Gradio Spaces need a paid Hugging Face plan.
Render's free web service runs the same `app.py` without changes.

The settings are in `render.yaml`:

| Setting | Value |
|---|---|
| Build command | `pip install -r requirements.txt` |
| Start command | `python app.py` (the app listens on Render's `PORT`) |
| Python | 3.11.11 (`PYTHON_VERSION`) |
| Plan | free (512 MB RAM) |

`requirements.txt` has no TensorFlow (too big). On Linux the model runs with the small
`ai-edge-litert` package.

**Free-plan limits:**
- The app **sleeps after 15 minutes** without visitors. The next visit wakes it in about a minute.
  Open the link a minute before a demo.
- The disk is **temporary**: `logs/cases.csv` is wiped on each restart or redeploy. To keep a log for
  the report, collect the cases during one session, or run the app on a laptop.

---

## Step 0 · Check before deploying
- [ ] `models/ananse_v1.tflite` and the real `models/threshold.json` are committed.
- [ ] `config.json` has `"fake_model": false`.
- [ ] `pytest` passes.

## Step 1 · Push the code to GitHub
```powershell
git push
```

## Step 2 · Create the Render service (once)
1. Go to https://render.com → **Get Started** → **GitHub**, and allow Render to use your account.
2. In the dashboard: **+ New** → **Blueprint**.
3. Connect your ANANSE repository. If it isn't listed, click **Configure account** and give Render
   access to that repository.
4. Render reads `render.yaml` and shows one service, **ananse (free)**. Click **Apply** / **Deploy Blueprint**.
5. Wait 3–6 minutes. The log ends with `Running on local URL: http://0.0.0.0:...` and the
   service turns **Live**.
6. Your app's address is shown at the top, for example `https://ananse-xxxx.onrender.com`.

If Render asks for a card: the free plan doesn't need one. Choose **Web Service** manually instead
(**+ New → Web Service**), pick the repo, and enter the settings from the table above, with
**Instance type: Free** and the environment variable `PYTHON_VERSION = 3.11.11`.

## Step 3 · Check the live app
1. Open the link. Wait up to a minute if it was asleep.
2. Make sure there is **no** "Demo mode" banner.
3. Upload a clear cassava leaf photo → expect DIAGNOSE. A very dark photo → expect RETAKE.

## Updating later
Change code → `git add -A` → `git commit -m "..."` → `git push`. Render redeploys by itself.

## If something goes wrong
| Symptom in the Render log | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'tensorflow'` | Check that `requirements.txt` still has the `ai-edge-litert` line |
| `Out of memory` / restarts | Free plan is 512 MB. Redeploy, and tell Claude if it keeps happening |
| `Model file ... not found` | `models/ananse_v1.tflite` was not committed: `git add models/ananse_v1.tflite` |
| Page shows "Demo mode" | Set `"fake_model": false` in `config.json`, commit, push |
