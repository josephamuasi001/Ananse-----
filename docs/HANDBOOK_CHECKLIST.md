# Handbook compliance checklist (DCIT 313 Project Handbook 2026/2027)

Status key: ✅ done · 🟡 you must do or confirm · ⏳ needs one more run

## 1.1 Non-negotiable requirements
| Requirement | Evidence | Status |
|---|---|---|
| Approved Ghana-relevant problem and use-case | Report §1; M1 pitch (already submitted) | ✅ |
| Visible agent loop (input → decision → action → log) | `ananse/agent.py`; Fig. 1–2; app "How ANANSE decided" panel; `logs/cases.csv` | ✅ |
| Working Python prototype, documented I/O, at least one meaningful test | `app.py`, README; 32 pytest checks | ✅ |
| Baseline, held-out set, quantitative comparison, error analysis | Report Tables 4–10; `evaluation/make_tables.py` | ⏳ frozen-baseline-on-test row needs notebook 06 |
| Provenance and permissions; safeguards; AI-use disclosure | `data/LICENCE.txt`, datasheet (04), system card (05), AI-use log (07) | 🟡 fill in the AI-use details in 07 |
| Short related-work review + one precise research question | Report §1.2, §2 (12 verified references, novelty matrix) | ✅ |
| Reproducible project folder + live demo; every member explains their part | GitHub repo; https://ananse.onrender.com/; `docs/VIVA_GUIDE.md` | 🟡 practise the viva |

## 2.1–2.2 Agent specification and operational sequence
| Requirement | Evidence | Status |
|---|---|---|
| Goal, environment, observations, state, policy, actions, success, safeguards | Report Table 2; M2 §4 | ✅ |
| Diagram of the sequence + trace at least 3 actual cases | Fig. 1; Report Table 11 (T0001, T0165, T1144, OOD, no-photo) | ✅ (⏳ notebook 06 adds top-3 detail and thumbnails) |
| Tests: normal, ambiguous/incomplete, failure/out-of-distribution | Table 11; demo script | ✅ |
| High-stakes domains refer to a human | REFER + "confirm with an extension officer" on every diagnosis | ✅ |

## 4.1 Evidence chain
| Step | Evidence | Status |
|---|---|---|
| Problem + beneficiary | Report §1.1 | ✅ |
| ≥ 5 credible sources, ≥ 3 research papers | 12 references, all checked against DOI/publisher pages | ✅ |
| RQ + falsifiable hypothesis | Report §1.2 (H1) | ✅ |
| Fair baseline (same split, cases, budget) | Table 4: all variants on the same 1,807 test cases | ⏳ notebook 06 |
| One justified improvement | Calibrated abstention threshold (+ quality gate) | ✅ |
| Results, failures, limitations, reproducibility | Report §5–6; `make_tables.py` | ✅ |

## 5 Data and ethics
| Requirement | Evidence | Status |
|---|---|---|
| Documented origin, method, allowed use, quality checks, limits | `docs/04_Data_Datasheet.md` | ✅ |
| Dev/test separated; test frozen before final tuning | `evaluation/test_case_ids.csv`; test lock in code (tested) | ✅ |
| Classification sample size, sampling and labelling described | Datasheet §2–4 | ✅ |
| Ethics gate: no human-participant research without approval | No participants; feedback log only for lecturer-approved review | ✅ (🟡 only if you do a classroom review) |
| Safeguards: intended users, excluded uses, human confirmation | System card | ✅ |

## 6 Engineering
| Requirement | Evidence | Status |
|---|---|---|
| Input handler rejects malformed input | unknown crop / no photo / grey or RGBA images (tested) | ✅ |
| Decision core explained | Report §3.2, §4 | ✅ |
| Action layer with controlled abstention | REFER, RETAKE | ✅ |
| Logs: test ID, decision, reason, outcome, no private data | `logs/cases.csv` (case_id, action, reason); `results/test_predictions.csv` + `evaluation/test_case_ids.csv` for outcomes | ✅ |
| Error handling: missing files, out-of-scope, failed dependencies | Clear errors for missing model / runtime; demo mode | ✅ |
| ≥ 5 automated checks + held-out evaluation | 32 tests + notebook 05 | ✅ |
| README, dependencies, seeds, scripts that regenerate tables and figures | README; `requirements*.txt`; seed 42; `make_tables.py`, `make_figures.py` | ✅ |
| Architecture figure with services, models, humans, data boundaries | `docs/figures/architecture.png` | ✅ |
| Suggested repo structure | `ananse/` (= src), `data/README.md`, `tests/`, `evaluation/`, `results/`, `docs/`, `ai_use_log.md` | ✅ |

## 7 Evaluation protocol
| Requirement | Evidence | Status |
|---|---|---|
| Measures chosen before results | Report §3.6 | ✅ |
| Confusion matrix, precision/recall/F1, error costs | Fig. 4, Table 9, Table 7 utility analysis | ✅ |
| Trivial and reasonable baseline on the same split | Table 4 | ⏳ notebook 06 |
| Evaluation table: baseline / proposed / ablation (n, metric, failures, runtime) | Table 4 | ⏳ notebook 06 |
| Variation / significance claims supported | Bootstrap 95% CIs (Table 5); single seed stated as a threat | ✅ |
| ≥ 5 real failures with case ID, expected, output, reason; error classes | Table 10 + failure types | ✅ |
| Threats to validity | Report §5.6 | ✅ |

## 9 Final package
| File | Source | Status |
|---|---|---|
| 01_Final_Report (10–14 pages) | `docs/01_Final_Report.md` → .docx/.pdf | 🟡 add names; ⏳ notebook 06 numbers |
| 02_Source_Code | GitHub URL or `submission/02_Source_Code.zip` | ✅ |
| 03_Experiment_Artefacts | `submission/03_Experiment_Artefacts.zip` (case IDs, predictions, tables, figures, scripts) | ✅ |
| 04_Data_Datasheet.pdf | `docs/04_Data_Datasheet.md` | ✅ |
| 05_Model_or_System_Card.pdf | `docs/05_System_Card.md` | 🟡 team contact |
| 06_Demonstration.mp4 | Record with `docs/06_Demo_Script.md` | 🟡 record |
| 07_Team_Contribution_and_AI_Use_Log.pdf | `docs/07_...md` | 🟡 fill in names, roles, evidence |
| 08_Research_Summary.pdf | `docs/08_Research_Summary.md` | ✅ |

## Template D – Reproducibility checklist
- [x] One command or clear sequence runs the demonstration (`python app.py`); dependencies pinned.
- [x] Datasets have permitted sources and documented splits (`data/splits.csv`).
- [x] Every main table/figure regenerates from source and saved test cases (`make_tables.py`, notebooks).
- [ ] Baseline and enhanced model use the same evaluation cases and comparable resources (⏳ notebook 06).
- [x] Seeds, thresholds and key choices recorded (`config.json`, `models/threshold.json`).
- [x] No passwords, API keys, personal data or prohibited copies in the repository.
- [ ] Each team member can explain a component and one genuine failure (🟡 `docs/VIVA_GUIDE.md`).

## Things to double-check before submitting
- Team ID (`G##`), names and IDs on every document.
- Guidance sources: open each link in `guidance.json` and confirm the text matches.
- The live link works on the day; it takes about a minute to wake.

## Team roadmap (28 Nov 2026) – what changed and what is still open
| Roadmap item | Status / deviation (state it in the report if asked) |
|---|---|
| Deploy to Hugging Face Spaces | **Changed:** Gradio Spaces now need a paid plan, so the app is on Render (free): https://ananse.onrender.com/ |
| Threshold "start at 0.70" | Rule from step C3 applied (lowest threshold with val precision ≥ 0.90) → **0.50** |
| Quality cut-offs from 100 hand-labelled images | **Changed:** set from percentiles of 600 good training photos (blur_min 5.0); synthetic bad photos are covered by unit tests. 🟡 Optional: Sadiq hand-checks 50 good + 50 degraded images |
| TFLite "default optimisation" | **Changed:** float32 export (8.9 MB) to keep 100% agreement with Keras; latency 18 ms, so quantisation was not needed |
| Tag `model-v1.0` | ✅ tag on the commit that added the model |
| Spot-check 20 images per class | 🟡 Gladys: open 20 random images per class on Kaggle; note mislabelled ones in the datasheet (do NOT change the frozen split) |
| Field check on 30–50 own photos | 🟡 Sadiq + Gladys: `python evaluation/field_check.py` (instructions at the top of the file) |
| Error analysis with example images | ✅ Report §5.4 + traced-case thumbnails in `results/trace_*.jpg` |
| Slides (~10) | 🟡 not yet made |
| Demo video | Roadmap says 2 min; the **handbook requires 5–8 min**: follow the handbook (`docs/06_Demo_Script.md`) |
| Report with 8 roadmap sections | ✅ covered by the handbook's report structure (§1–6 + appendices) |
| Every member's contribution in the report | ✅ Appendix C + document 07 (🟡 each member fills in their own row) |
