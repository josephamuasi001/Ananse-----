---
title: "ANANSE – Team Contribution Statement and AI-Use Log"
author: "Team [G##]"
date: "January 2027"
---

> **Fill in honestly before submitting.** The handbook (§11, §10.2) penalises fabricated contributions
> and undisclosed AI use. Each member must be able to explain the parts listed against their name in
> the viva. Delete this box when done.

# 1. Team roles and individual contributions

| Member (name, ID) | Role (handbook §11) | What they did (specific) | Evidence (commit, file, notebook run, date) |
|---|---|---|---|
| [Name 1] | Problem/ethics lead + agent/system lead | [e.g. framed the problem and RQ; ran Kaggle notebooks 01–06; chose threshold rule 0.50; deployed on Render; verified results] | [e.g. commits `0327ddd`, `e280a18`; Kaggle runs 2026-11-29] |
| [Name 2] | Data and evaluation lead | [e.g. checked data provenance and licence; reviewed the duplicate report; wrote the error analysis] | [ ] |
| [Name 3] | Software/testing lead | [e.g. ran and extended the tests; tested the live app on phones] | [ ] |
| [Name 4] | Research/reporting lead | [e.g. verified every reference and guidance source; edited the report; recorded the demo] | [ ] |

# 2. Weekly progress log (handbook §11)

| Week / date | Task promised | Task completed | Evidence (commit / link) | Blockers | Next task | Author |
|---|---|---|---|---|---|---|
| 2026-11-12 | Problem pitch (M1) | [ ] | [ ] | | | |
| 2026-11-26 | Proposal (M2) | [ ] | [ ] | | | |
| 2026-11-29 | Data prep, training, calibration, test evaluation, deployment | Notebooks 01–05 run on Kaggle; app live on Render | commits `f84c48b`, `0327ddd`, `e280a18`, `bbbd65d`; `results/` | Kaggle GPU session limits; free Hugging Face Spaces no longer host Gradio → moved to Render | Baseline on test (notebook 06), documents | [ ] |
| [date] | Notebook 06, guidance verification, demo recording | [ ] | [ ] | | | |

# 3. Decision log (key choices and who made them)

| Date | Decision | Alternatives considered | Reason | Decided by |
|---|---|---|---|---|
| 2026-11-29 | Use CCMT **raw** images only; remove near-duplicates before splitting | Use augmented set; random split | Augmented copies and duplicates leak across splits | [ ] |
| 2026-11-29 | `blur_min` 5.0 instead of 100 | Keep 100 | 100 rejected 25.7% of good photos; 5.0 rejects about 1–2% | [ ] |
| 2026-11-29 | Threshold **0.50** by the pre-registered rule | 0.60 (Wilson lower bound ≥ 0.90) | Keep the original protocol; risk documented before testing | Team (student choice) |
| 2026-11-29 | Host on Render (free) | Hugging Face PRO ($9/month); laptop share link | Gradio Spaces now need a paid plan | Team (student choice) |

# 4. AI-use disclosure (handbook §11)

| Tool, version, licence, cost | What it was used for | How the output was verified |
|---|---|---|
| **Claude Code** (Anthropic), model Claude Opus 5.5, used through the VS Code extension; [free/paid account: state which] | Drafted most of the Python code (`ananse/`, `app.py`, tests), the Kaggle notebooks, the evaluation and figure scripts, the deployment configuration and first drafts of these documents. Explained errors and suggested fixes during Kaggle runs and deployment. | Notebooks were **run by the team on Kaggle**, and their printed outputs and saved files are the source of every number. 32 automated tests pass. The deployed app was tested by hand. Every reference was checked against its publisher or DOI page. The guidance sources were checked against the linked pages by [name] on [date]. [Add anything else you checked.] |
| Kaggle (free GPU/CPU notebooks) | Data preparation, training, calibration and evaluation | Run logs and outputs saved with each notebook version |
| Render (free web service), GitHub (free) | Hosting the demo; version control and automated tests | Live app checked on [phone/laptop] on [date] |

**Statement.** No language model is part of the ANANSE system itself. No results, data, interviews,
user feedback or citations were invented. Numbers in the report come only from notebook outputs saved
in `results/` and from `evaluation/make_tables.py`. No private or personal data was given to any AI
tool. The team takes responsibility for all submitted work and can explain it.

# 5. Reflection (about half a page; write in your own words)

- What worked: [ ]
- What did not work and what we learned (e.g. the threshold rule without a safety margin; the quality
  gate's insect close-ups; the out-of-distribution failure): [ ]
- What each member would do differently: [ ]
