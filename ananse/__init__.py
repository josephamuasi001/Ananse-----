"""ANANSE: a crop-disease agent for cassava and maize leaves.

The package has small, separate parts:
    quality.py      - is the photo good enough? (blur, brightness)
    model.py        - what does the CNN think? (calibrated probabilities)
    agent.py        - what should we do? (DIAGNOSE / RETAKE / REFER)
    logger.py       - write down what happened (one CSV row per case)
    cards.py        - turn an action into a simple Markdown card for the app
    calibration.py  - temperature scaling + threshold maths (pure NumPy)
    train_utils.py  - TensorFlow helpers used only by the Kaggle notebooks

This file provides load_config() and resolve_path(), so every module reads
its numbers from config.json instead of hard-coding them.
"""

import json
from pathlib import Path

# The repo root is the folder above this package (where config.json lives).
REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "config.json"


def load_config(path=CONFIG_PATH):
    """Read config.json and return it as a Python dict."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_path(path):
    """Turn a path from config.json into a full path.

    Relative paths (like "models/ananse_v1.tflite") are measured from the repo
    root, so the code works no matter which folder you run it from.
    """
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path
