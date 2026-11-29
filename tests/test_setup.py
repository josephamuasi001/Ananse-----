"""Stage 1 sanity tests: check that config.json and guidance.json agree.

These need no model and no images. Run with:  pytest
The real agent tests (with fake models) arrive in STAGE 7.
"""

import json

import pytest

from ananse import REPO_ROOT, load_config


def test_config_has_12_classes():
    config = load_config()
    assert len(config["class_names"]) == 12
    # No duplicates
    assert len(set(config["class_names"])) == 12


def test_every_class_starts_with_a_known_crop():
    config = load_config()
    for name in config["class_names"]:
        crop = name.split("_")[0]
        assert crop in config["crops"], f"{name} does not start with a crop name"


def test_seed_is_42():
    assert load_config()["seed"] == 42


def test_guidance_matches_class_names():
    config = load_config()
    with open(REPO_ROOT / "guidance.json", encoding="utf-8") as f:
        guidance = json.load(f)
    guidance.pop("_comment", None)
    assert set(guidance) == set(config["class_names"])
    for label, entry in guidance.items():
        for field in ("name", "what_it_is", "next_steps", "source"):
            assert field in entry, f"{label} is missing '{field}'"


def test_test_set_is_locked():
    """Only the final evaluation notebooks may open the test split."""
    pytest.importorskip("pandas")  # train_utils needs pandas (installed on Kaggle / for notebooks)
    from ananse import load_config
    from ananse.train_utils import load_split

    with pytest.raises(RuntimeError, match="locked"):
        load_split(load_config(), "test")
