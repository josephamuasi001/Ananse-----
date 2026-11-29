"""Rebuild every results table in the report from saved files. No model needed.

Run from the repo root:
    python evaluation/make_tables.py

Inputs (all in the repo):
    data/splits.csv                    which image is in train / val / test
    data/removed_duplicates.csv        near-duplicates removed before splitting
    results/test_predictions.csv       one row per TEST image, written ONCE by notebook 05
    results/baseline_test_predictions.csv   (optional) frozen baseline on TEST, notebook 06
    models/threshold.json              threshold chosen on VALIDATION before testing

Outputs:
    evaluation/test_case_ids.csv       frozen evaluation-case list with IDs T0001 ...
    results/tables/*.csv               every table, machine-readable
    results/tables/evaluation_tables.md  the same tables, ready to paste into the report

Nothing here changes the model, the threshold or any rule: it only counts.
Seed 42 is used for the bootstrap confidence intervals.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ananse import load_config  # noqa: E402

CONFIG = load_config()
SEED = CONFIG["seed"]
CLASSES = CONFIG["class_names"]
TABLES = ROOT / "results" / "tables"
N_BOOT = 1000

md_parts = []


def md(title, df=None, note=None, floatfmt=3):
    """Collect a Markdown section for evaluation_tables.md."""
    md_parts.append(f"## {title}\n")
    if df is not None:
        shown = df.copy()
        for col in shown.columns:  # format numbers ourselves: 1736, 0.898, blank for NaN
            if pd.api.types.is_integer_dtype(shown[col]):
                shown[col] = shown[col].astype(str)
            elif pd.api.types.is_float_dtype(shown[col]):
                shown[col] = shown[col].map(lambda v: "" if pd.isna(v) else f"{v:.{floatfmt}f}")
            else:
                shown[col] = shown[col].map(lambda v: "" if v is None or v != v else str(v))
        md_parts.append(shown.to_markdown(index=False, disable_numparse=True) + "\n")
    if note:
        md_parts.append(note + "\n")


def save(df, name):
    df.to_csv(TABLES / f"{name}.csv", index=False)


def macro_f1(y, p):
    return f1_score(y, p, labels=CLASSES, average="macro", zero_division=0)


def bootstrap(fn, n, rng):
    """95% percentile interval of fn(indices) over N_BOOT resamples."""
    vals = [fn(rng.integers(0, n, n)) for _ in range(N_BOOT)]
    return np.percentile(vals, [2.5, 97.5])


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    splits = pd.read_csv(ROOT / "data" / "splits.csv")
    preds = pd.read_csv(ROOT / "results" / "test_predictions.csv")
    thr_info = json.loads((ROOT / "models" / "threshold.json").read_text())
    threshold = float(thr_info["threshold"])

    # ---- 1. Frozen evaluation-case list ---------------------------------
    test = splits[splits["split"] == "test"].sort_values("path").reset_index(drop=True)
    test.insert(0, "case_id", [f"T{i:04d}" for i in range(1, len(test) + 1)])
    test[["case_id", "path", "crop", "label"]].to_csv(
        ROOT / "evaluation" / "test_case_ids.csv", index=False
    )
    preds = preds.merge(test[["case_id", "path"]], on="path", how="left")
    assert preds["case_id"].notna().all(), "a prediction has no matching test case"
    assert len(preds) == len(test), "notebook 05 must have scored every test image once"
    y = preds["label"]
    correct = preds["pred_masked"] == y

    # ---- 2. Data split and leakage checks -------------------------------
    counts = splits.groupby("split").size()
    overlap = len(splits) - splits["path"].nunique()
    removed = pd.read_csv(ROOT / "data" / "removed_duplicates.csv")
    leaked_removed = splits["path"].isin(removed["path"]).sum()
    leak = pd.DataFrame(
        [
            ("images in train / val / test",
             f"{counts.get('train', 0)} / {counts.get('val', 0)} / {counts.get('test', 0)}"),
            ("image paths that appear in more than one split", str(overlap)),
            ("removed near-duplicates that are still in a split", str(int(leaked_removed))),
            ("test images scored by notebook 05 (each exactly once)", str(len(preds))),
            ("threshold fixed on validation before the test run", f"{threshold:.2f}"),
        ],
        columns=["Check", "Result"],
    )
    save(leak, "leakage_checks")
    md("Table A. Split integrity and leakage checks", leak,
       "Near-duplicates (perceptual hash, Hamming distance ≤ 4) were removed BEFORE the "
       "stratified split, so copies of one photo cannot sit in both train and test.")

    # ---- 3. Baselines and proposed agent on the SAME test cases ---------
    train = splits[splits["split"] == "train"]
    majority = train["label"].value_counts().idxmax()
    crop_majority = train.groupby("crop")["label"].agg(lambda s: s.value_counts().idxmax())
    pred_major = pd.Series(majority, index=preds.index)
    pred_crop_major = preds["crop"].map(crop_majority)

    rows = []

    def add(name, pred, kind, coverage=1.0, precision=None, latency=None):
        rows.append({
            "Variant": name,
            "Test cases": len(preds),
            "Accuracy": accuracy_score(y, pred) if pred is not None else np.nan,
            "Macro-F1": macro_f1(y, pred) if pred is not None else np.nan,
            "Coverage (share given a diagnosis)": coverage,
            "Precision of diagnoses given": precision,
            "Mean CPU time (ms)": latency,
            "Kind": kind,
        })

    add("Trivial: always the most common training class", pred_major, "trivial baseline",
        precision=accuracy_score(y, pred_major), latency=0.0)
    add("Trivial: most common class of the chosen crop", pred_crop_major, "trivial baseline",
        precision=accuracy_score(y, pred_crop_major), latency=0.0)

    base_file = ROOT / "results" / "baseline_test_predictions.csv"
    if base_file.exists():
        base = pd.read_csv(base_file).merge(preds[["path"]], on="path", how="right")
        add("Reasonable baseline: frozen MobileNetV2 + new head (notebook 02)",
            base["pred_masked"], "reasonable baseline",
            precision=accuracy_score(y, base["pred_masked"]),
            latency=base["latency_s"].mean() * 1000 if "latency_s" in base else None)

    lat = preds["latency_s"].mean() * 1000
    add("Fine-tuned MobileNetV2, no crop mask, no abstention", preds["pred_12class"],
        "model only", precision=accuracy_score(y, preds["pred_12class"]), latency=lat)
    add("Fine-tuned + crop mask, no abstention", preds["pred_masked"], "model only",
        precision=correct.mean(), latency=lat)

    passed = preds["action"] != "RETAKE"
    confident = preds["confidence"] >= threshold - 1e-9
    agent_diag = preds["action"] == "DIAGNOSE"
    add(f"Ablation: threshold {threshold:.2f} but NO photo-quality gate", None, "ablation",
        coverage=confident.mean(), precision=correct[confident].mean(), latency=lat)
    add("Ablation: quality gate but NO threshold", None, "ablation",
        coverage=passed.mean(), precision=correct[passed].mean(), latency=lat)
    add(f"PROPOSED AGENT: quality gate + crop mask + calibrated threshold {threshold:.2f}",
        None, "proposed", coverage=agent_diag.mean(), precision=correct[agent_diag].mean(),
        latency=lat)
    comp = pd.DataFrame(rows)
    save(comp, "baseline_vs_agent")
    note = ("Accuracy and macro-F1 are for variants that label every image. For variants that "
            "can abstain (REFER or RETAKE) the main metric is the precision of the diagnoses "
            "they actually give, with coverage as the cost. Time = quality check + model, per "
            "image, Kaggle CPU.")
    if not base_file.exists():
        note += (" **The frozen-baseline row is missing: run notebooks/06_baseline_on_test.ipynb "
                 "and re-run this script.**")
    md("Table B. Baselines, proposed agent and ablations (same 1,807 test cases)", comp, note)

    # ---- 4. Bootstrap confidence intervals ------------------------------
    rng = np.random.default_rng(SEED)
    yv, pm = y.to_numpy(), preds["pred_masked"].to_numpy()
    f1_ci = bootstrap(lambda i: macro_f1(yv[i], pm[i]), len(yv), rng)
    dc = correct[agent_diag].to_numpy()
    prec_ci = bootstrap(lambda i: dc[i].mean(), len(dc), rng)
    nc = correct.to_numpy()
    acc_ci = bootstrap(lambda i: nc[i].mean(), len(nc), rng)
    ci = pd.DataFrame([
        ("Macro-F1 (crop-masked, 12 classes)", macro_f1(y, preds["pred_masked"]), *f1_ci,
         CONFIG["research"]["target_macro_f1"]),
        ("Precision without abstention", correct.mean(), *acc_ci, None),
        ("Precision of issued diagnoses (agent)", dc.mean(), *prec_ci,
         CONFIG["calibration"]["target_precision"]),
    ], columns=["Metric", "Value", "95% CI low", "95% CI high", "Target"])
    save(ci, "confidence_intervals")
    md("Table C. Research-question metrics with 95% bootstrap confidence intervals", ci,
       f"{N_BOOT} bootstrap resamples of the test cases, seed {SEED}.")

    # ---- 5. What the threshold buys: errors avoided vs correct answers lost
    q = preds[passed]
    qc = correct[passed]
    trade = []
    for t in np.round(np.arange(0.50, 0.951, 0.05), 2):
        acc = q["confidence"] >= t - 1e-9
        trade.append({
            "Threshold": t,
            "Diagnoses": int(acc.sum()),
            "Wrong diagnoses": int((~qc[acc]).sum()),
            "Referred": int((~acc).sum()),
            "Referred but model was right": int(qc[~acc].sum()),
            "Precision": qc[acc].mean(),
            "Coverage of good photos": acc.mean(),
        })
    trade = pd.DataFrame(trade)
    no_thr_wrong = int((~qc).sum())
    save(trade, "threshold_tradeoff")
    md("Table D. Threshold trade-off on test (descriptive only; the threshold was NOT re-chosen)",
       trade, f"Without any threshold the agent would give {len(q)} diagnoses with "
       f"{no_thr_wrong} wrong. Thresholds are listed for discussion only: choosing one from "
       "this table would leak the test set.")

    # ---- 6. Simple error-cost view ---------------------------------------
    cost_rows = []
    for c in [1, 2, 5]:
        def utility(diag_mask):
            # +1 for a correct diagnosis, -c for a wrong one, 0 for REFER/RETAKE
            return (correct[diag_mask].sum() - c * (~correct[diag_mask]).sum()) / len(preds)
        cost_rows.append({
            "Cost of a wrong diagnosis (c)": c,
            "Utility: diagnose everything": utility(pd.Series(True, index=preds.index)),
            "Utility: proposed agent": utility(agent_diag),
        })
    cost = pd.DataFrame(cost_rows)
    save(cost, "error_cost_utility")
    md("Table E. Utility per photo under different error costs", cost,
       "Utility = (+1 per correct diagnosis − c per wrong diagnosis) / number of photos; "
       "REFER and RETAKE score 0. An illustrative cost model, not measured farm losses.")

    # ---- 7. Agent action outcomes ----------------------------------------
    outc = []
    for act in ["DIAGNOSE", "REFER", "RETAKE"]:
        m = preds["action"] == act
        outc.append({
            "Action": act,
            "Cases": int(m.sum()),
            "Share": m.mean(),
            "Model's best guess was right": int(correct[m].sum()),
            "Model's best guess was wrong": int((~correct[m]).sum()),
            "Guess accuracy": correct[m].mean() if m.any() else np.nan,
        })
    outc = pd.DataFrame(outc)
    save(outc, "action_outcomes")
    md("Table F. What happened to each test photo", outc,
       "For REFER and RETAKE the farmer never sees the guess; the columns show whether "
       "abstaining was justified.")

    # ---- 8. Per-class and per-crop results -------------------------------
    per = []
    for cls in CLASSES:
        m = y == cls
        d = agent_diag & (preds["pred_masked"] == cls)
        per.append({
            "Class": cls,
            "Test images": int(m.sum()),
            "Recall (model)": correct[m].mean(),
            "F1 (model)": f1_score(y == cls, preds["pred_masked"] == cls, zero_division=0),
            "Agent diagnoses of this class": int(d.sum()),
            "Precision of those diagnoses": correct[d].mean() if d.any() else np.nan,
            "Referred or retake": int((m & ~agent_diag).sum()),
        })
    per = pd.DataFrame(per)
    save(per, "per_class")
    md("Table G. Per-class results (crop-masked model and agent)", per)

    crop_rows = []
    for crop in CONFIG["crops"]:
        m = preds["crop"] == crop
        crop_rows.append({
            "Crop": crop,
            "Test images": int(m.sum()),
            "Macro-F1 (model)": f1_score(y[m], preds.loc[m, "pred_masked"],
                                         labels=[c for c in CLASSES if c.startswith(crop)],
                                         average="macro", zero_division=0),
            "Agent coverage": agent_diag[m].mean(),
            "Agent precision": correct[m & agent_diag].mean(),
        })
    crop_df = pd.DataFrame(crop_rows)
    save(crop_df, "per_crop")
    md("Table H. Results by crop", crop_df)

    # ---- 9. Most frequent confusions --------------------------------------
    cm = confusion_matrix(y, preds["pred_masked"], labels=CLASSES)
    pairs = [
        {"True class": CLASSES[i], "Predicted as": CLASSES[j], "Count": int(cm[i, j]),
         "Share of true class": cm[i, j] / cm[i].sum()}
        for i in range(len(CLASSES)) for j in range(len(CLASSES)) if i != j and cm[i, j] > 0
    ]
    pairs = pd.DataFrame(pairs).sort_values("Count", ascending=False).head(10)
    save(pairs, "top_confusions")
    md("Table I. The ten most frequent confusions (crop-masked model, all test images)", pairs)

    # ---- 10. Failure log: real failures with case IDs ----------------------
    def category(r):
        t, p = r["label"], r["pred_masked"]
        maize_leaf = {"maize_leaf_blight", "maize_leaf_spot", "maize_streak_virus"}
        if r["action"] == "RETAKE":
            return "quality-gate false alarm (sharp subject, soft background)"
        if t in maize_leaf and p in maize_leaf:
            return "label overlap / similar lesions (blight-spot-streak)"
        if p.endswith("_healthy"):
            return "disease missed as healthy (class weight, early symptoms)"
        if t.endswith("_healthy"):
            return "healthy leaf flagged as diseased"
        if {t, p} == {"cassava_brown_spot", "cassava_bacterial_blight"}:
            return "similar lesions (brown spot vs bacterial blight)"
        return "other visual confusion"

    wrong_diag = preds[agent_diag & ~correct].sort_values("confidence", ascending=False)
    wrong_retake = preds[(preds["action"] == "RETAKE") & correct]
    fail = pd.concat([wrong_diag.head(8), wrong_retake.head(2)])
    fail = fail.assign(**{
        "Expected": fail["label"],
        "Agent output": fail["action"] + " " + fail["pred_masked"].where(fail["action"] != "RETAKE", "(blurry)"),
        "Confidence": fail["confidence"].round(3),
        "Blur": fail["blur"].round(1).astype(str),
        "Failure type": fail.apply(category, axis=1),
    })[["case_id", "Expected", "Agent output", "Confidence", "Blur", "Failure type"]]
    save(fail, "failure_log")
    md("Table J. Logged failures from the test run (real cases)", fail,
       "Wrong diagnoses sorted by confidence (most confident errors first), plus two "
       "unnecessary RETAKEs.")

    all_fail = preds[agent_diag & ~correct].apply(category, axis=1).value_counts()
    retake_fa = int(((preds["action"] == "RETAKE") & correct).sum())
    ftypes = pd.DataFrame({"Failure type": all_fail.index, "Wrong diagnoses": all_fail.values})
    ftypes.loc[len(ftypes)] = ["quality-gate false alarm (RETAKE although model was right)", retake_fa]
    save(ftypes, "failure_types")
    md("Table K. All agent failures on test, by type", ftypes)

    # ---- 11. Three traced cases from the test run ---------------------------
    pick = [
        preds[agent_diag & correct].sort_values("case_id").iloc[0],
        preds[preds["action"] == "REFER"].sort_values("case_id").iloc[0],
        preds[preds["action"] == "RETAKE"].sort_values("case_id").iloc[0],
    ]
    traces = pd.DataFrame([{
        "Case": r["case_id"], "Crop": r["crop"], "True label": r["label"],
        "Blur (≥ 5)": round(r["blur"], 1), "Brightness (40–220)": round(r["brightness"], 1),
        "Top crop-masked guess": r["pred_masked"], "Confidence": round(r["confidence"], 3),
        "Action": r["action"],
        "Correct?": ("yes" if r["action"] == "DIAGNOSE" and r["label"] == r["pred_masked"]
                     else "yes (safe abstention)" if r["action"] == "REFER" and r["label"] != r["pred_masked"]
                     else "abstained; guess would have been right" if r["label"] == r["pred_masked"]
                     else "abstained"),
    } for r in pick])
    save(traces, "traced_cases")
    md("Table L. Three test cases traced through the agent", traces)

    (TABLES / "evaluation_tables.md").write_text(
        "# Evaluation tables (generated by evaluation/make_tables.py — do not edit by hand)\n\n"
        + "\n".join(md_parts), encoding="utf-8")
    print(f"Wrote {len(list(TABLES.glob('*.csv')))} tables to {TABLES}")


if __name__ == "__main__":
    main()
