---
title: "ANANSE – Demonstration Script (06_Demonstration.mp4, 5–8 minutes)"
author: "Team [G##]"
---

The handbook asks for a 5–8 minute recording showing **a normal, an edge and a failure case**. This
script takes about 7 minutes. Each speaker should present the part they can explain best.

# Before recording

1. Open https://ananse.onrender.com/ **two minutes early**. The free server sleeps and needs about a
   minute to wake.
   - Backup: run it on a laptop (`python app.py`, README Part A).
2. Prepare five images in one folder:
   - **A:** a clear cassava mosaic or maize streak photo, e.g. a CCMT test image
     (`evaluation/test_case_ids.csv` gives file names);
   - **B:** a clear photo of a *different* cassava problem that looks similar, e.g. brown spot;
   - **C:** a very dark photo (a phone photo taken with a finger over the lens);
   - **D:** a blurry photo (move the phone while taking it);
   - **E:** a picture that is **not a leaf** (e.g. a photo of a wall, or the random-noise image
     `results/trace_OOD_noise.jpg` from notebook 06).
3. Recording tool:
   - Windows: **Win + G** (Xbox Game Bar) → Record, or **Clipchamp** → Record screen.
   - Or OBS Studio, free.
   - Record the browser window plus your voice. A phone recording of the screen is acceptable if it is readable.

# Script

| Time | Show | Say (in your own words) |
|---|---|---|
| 0:00–0:45 | Title slide or README | "ANANSE helps Ghanaian cassava and maize farmers with a first check of a leaf problem from one photo. It is an AI agent, not a chatbot: it observes, checks quality, infers, decides one of three actions, and logs the case. There is no LLM." |
| 0:45–1:30 | `docs/figures/architecture.png` | Walk through the loop: photo + crop → quality gate → MobileNetV2 (calibrated, crop-masked) → threshold rule → DIAGNOSE / REFER / RETAKE → log. Point to the humans in the loop (farmer, extension officer) and the privacy boundary. |
| 1:30–2:45 | **Normal case:** crop *Cassava*, image A | Press *Check my leaf*. Read the card: problem name, confidence word, guidance with its source, and the warning to confirm with an extension officer. Open **"How ANANSE decided"**: quality scores vs cut-offs, top-3 probabilities, confidence ≥ 0.50 → DIAGNOSE, case ID logged. |
| 2:45–3:45 | **Edge case – bad photo:** image C, then D | Show RETAKE with the reason (too dark / blurry) and the tips. Open the trace: "the model was not even run; a bad photo should never get a diagnosis." |
| 3:45–4:45 | **Edge case – ambiguous:** image B (or any image that gives REFER) | If REFER appears: "the top probability was below 0.50, so the agent refuses to guess and sends the farmer to an officer." If it diagnoses instead, say so honestly and show T0165 from the report (Table 11), a real test case that was referred. |
| 4:45–5:30 | **Incomplete input:** press the button with no photo | Show the message "Please add a photo of one leaf first." |
| 5:30–6:30 | **Failure case – out of distribution:** image E with crop *Maize* | The agent may give a confident DIAGNOSE on something that is not a leaf. Say clearly: "This is a known failure. The model only knows 12 classes and has no 'not a leaf' detector. That is why every diagnosis says to confirm with an officer, and it is our top future-work item." |
| 6:30–7:15 | Report Table 5 (research-question answers) | "On 1,807 frozen test photos evaluated once: macro-F1 0.889 (target 0.85, met); the threshold raised precision of diagnoses from 0.887 to 0.898 (target 0.90, narrowly missed); 18 ms per photo on CPU. We did not change the threshold after seeing the test data." |
| 7:15–7:30 | Close | Team names and roles; the repository link. |

# After recording

- Keep it between 5 and 8 minutes. Export as **06_Demonstration.mp4**.
- If the file is too large for Sakai, upload it to Google Drive or OneDrive, set "anyone with the link
  can view", and submit the link (if your lecturer approves links).
