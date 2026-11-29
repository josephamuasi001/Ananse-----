"""Calibration and threshold maths (pure NumPy, so it is easy to test).

Plain English:
    Temperature scaling
        A neural network is often over-confident: it says 0.99 when it is
        right only 90% of the time. We divide its raw scores by one number T
        (the "temperature") before softmax. T > 1 makes it less confident.
        We pick the T that gives the lowest NLL (negative log-likelihood) on
        the validation set - i.e. the T that makes the true answers most
        probable. We search a grid of T values, which is simple and exact.

    Threshold sweep
        For each threshold t, we "accept" (DIAGNOSE) only predictions whose
        top probability is >= t, and REFER the rest.
          coverage  = share of images we accept
          precision = share of accepted images that are correct
        Higher t -> fewer, but more accurate, diagnoses. We choose the LOWEST
        t that still reaches the target precision (0.90), so we help as many
        farmers as possible while staying accurate.
"""

import math

import numpy as np

from ananse.model import mask_to_crop, softmax


def nll(logits, labels, temperature=1.0):
    """Mean negative log-likelihood of the true labels."""
    probs = softmax(np.asarray(logits) / temperature)
    true_p = probs[np.arange(len(labels)), labels]
    return float(-np.mean(np.log(np.clip(true_p, 1e-12, 1.0))))


def fit_temperature(logits, labels, config):
    """Grid-search the T in config range that minimises validation NLL."""
    cal = config["calibration"]
    grid = np.geomspace(
        cal["temperature_grid_min"], cal["temperature_grid_max"], cal["temperature_grid_steps"]
    )
    losses = [nll(logits, labels, t) for t in grid]
    return float(grid[int(np.argmin(losses))])


def expected_calibration_error(probs, labels, n_bins):
    """ECE: average gap between confidence and accuracy (lower is better)."""
    probs = np.asarray(probs)
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == np.asarray(labels)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return float(ece)


def mask_batch(probs, crops, class_names):
    """mask_to_crop() for every row, using each image's own crop."""
    return np.stack([mask_to_crop(p, c, class_names) for p, c in zip(probs, crops)])


def threshold_values(config):
    """[0.50, 0.55, ..., 0.95] from config, rounded to avoid 0.7000000001."""
    cal = config["calibration"]
    n = int(round((cal["threshold_sweep_stop"] - cal["threshold_sweep_start"])
                  / cal["threshold_sweep_step"])) + 1
    return [round(cal["threshold_sweep_start"] + i * cal["threshold_sweep_step"], 4)
            for i in range(n)]


def threshold_sweep(probs, labels, thresholds):
    """Coverage and precision of accepted predictions at each threshold.

    Returns a list of dicts: threshold, coverage, precision, n_accepted.
    precision is NaN when nothing is accepted.
    """
    probs = np.asarray(probs)
    labels = np.asarray(labels)
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    rows = []
    for t in thresholds:
        accepted = (conf >= t) | np.isclose(conf, t)
        n_acc = int(accepted.sum())
        rows.append({
            "threshold": float(t),
            "coverage": float(accepted.mean()),
            "precision": float(correct[accepted].mean()) if n_acc else float("nan"),
            "n_accepted": n_acc,
        })
    return rows


def choose_threshold(sweep_rows, target_precision):
    """Lowest threshold whose precision >= target.

    Returns (threshold, met_target). If no threshold reaches the target, we
    return the one with the best precision and met_target=False, so the
    notebook can warn loudly instead of failing silently.
    """
    for row in sorted(sweep_rows, key=lambda r: r["threshold"]):
        if not math.isnan(row["precision"]) and row["precision"] >= target_precision:
            return row["threshold"], True
    valid = [r for r in sweep_rows if not math.isnan(r["precision"])]
    best = max(valid, key=lambda r: (r["precision"], -r["threshold"]))
    return best["threshold"], False
