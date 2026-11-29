"""Stage 7: the agent's decision rules, tested with fakes."""

import csv

import numpy as np
import pytest

from ananse.agent import DIAGNOSE, REFER, RETAKE
from ananse.quality import BLURRY, TOO_BRIGHT, TOO_DARK

from .conftest import TEST_THRESHOLD, probs_with_top


def count_rows(path):
    if not path.exists():
        return 0
    with open(path, newline="", encoding="utf-8") as f:
        return sum(1 for _ in csv.DictReader(f))


# ---- RETAKE ---------------------------------------------------------------
def test_blurry_photo_gives_retake(make_agent, blurry_image):
    action = make_agent().decide(blurry_image, "cassava")
    assert action.type == RETAKE
    assert BLURRY in action.reason
    assert action.label is None and action.confidence is None


def test_dark_photo_gives_retake(make_agent, dark_image):
    action = make_agent().decide(dark_image, "maize")
    assert action.type == RETAKE
    assert TOO_DARK in action.reason


def test_bright_photo_gives_retake(make_agent, bright_image):
    action = make_agent().decide(bright_image, "maize")
    assert action.type == RETAKE
    assert TOO_BRIGHT in action.reason


# ---- DIAGNOSE / REFER -----------------------------------------------------
def test_confidence_095_gives_diagnose(config, make_agent, sharp_image):
    agent = make_agent(probs_with_top(config, "cassava_mosaic", 0.95))
    action = agent.decide(sharp_image, "cassava")
    assert action.type == DIAGNOSE
    assert action.label == "cassava_mosaic"
    assert action.confidence == pytest.approx(0.95)


def test_confidence_055_gives_refer(config, make_agent, sharp_image):
    agent = make_agent(probs_with_top(config, "maize_streak_virus", 0.55))
    action = agent.decide(sharp_image, "maize")
    assert action.type == REFER
    assert action.confidence == pytest.approx(0.55)


def test_exactly_at_threshold_gives_diagnose(config, make_agent, sharp_image):
    agent = make_agent(probs_with_top(config, "cassava_green_mite", TEST_THRESHOLD))
    action = agent.decide(sharp_image, "cassava")
    assert action.type == DIAGNOSE


def test_just_below_threshold_gives_refer(config, make_agent, sharp_image):
    agent = make_agent(probs_with_top(config, "cassava_green_mite", TEST_THRESHOLD - 0.01))
    assert agent.decide(sharp_image, "cassava").type == REFER


# ---- Crop masking ---------------------------------------------------------
def test_cassava_never_returns_maize_label(config, make_agent, sharp_image):
    names = config["class_names"]
    # Model is VERY sure it is a maize pest...
    probs = np.full(len(names), 0.01)
    probs[names.index("maize_fall_armyworm")] = 0.89
    action = make_agent(probs / probs.sum()).decide(sharp_image, "cassava")
    assert action.label.startswith("cassava_")

    # ...and the same holds for many random probability vectors (seed 42).
    rng = np.random.default_rng(config["seed"])
    for _ in range(50):
        p = rng.dirichlet(np.ones(len(names)))
        a = make_agent(p).decide(sharp_image, "cassava")
        assert a.label.startswith("cassava_")


def test_unknown_crop_is_rejected(make_agent, sharp_image):
    with pytest.raises(ValueError):
        make_agent().decide(sharp_image, "yam")


# ---- Logging --------------------------------------------------------------
def test_every_call_writes_exactly_one_log_row(
    config, make_agent, sharp_image, blurry_image, tmp_path
):
    log = tmp_path / "cases.csv"
    agents = {
        "diagnose": make_agent(probs_with_top(config, "cassava_mosaic", 0.95)),
        "refer": make_agent(probs_with_top(config, "cassava_mosaic", 0.55)),
    }
    cases = [
        (agents["diagnose"], sharp_image, DIAGNOSE),
        (agents["refer"], sharp_image, REFER),
        (agents["diagnose"], blurry_image, RETAKE),
    ]
    for i, (agent, image, expected) in enumerate(cases, start=1):
        assert agent.decide(image, "cassava").type == expected
        assert count_rows(log) == i

    with open(log, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["action"] for r in rows] == [DIAGNOSE, REFER, RETAKE]
    # Privacy: only these columns, nothing personal.
    assert list(rows[0].keys()) == [
        "timestamp", "case_id", "crop", "blur", "brightness",
        "top_label", "confidence", "action", "reason",
    ]
    # Every row says WHY (the rule that fired) and has its own case ID.
    assert [r["reason"] for r in rows] == ["confident", "low_confidence", "blurry"]
    ids = [r["case_id"] for r in rows]
    assert len(set(ids)) == 3 and all(len(i) == 8 for i in ids)


def test_action_carries_the_evidence_behind_the_decision(config, make_agent, sharp_image, blurry_image):
    agent = make_agent(probs_with_top(config, "maize_streak_virus", 0.95))
    action = agent.decide(sharp_image, "maize")
    ev = action.evidence
    assert ev["quality_passed"] and ev["threshold"] == agent.threshold
    assert ev["top3"][0][0] == action.label == "maize_streak_virus"
    assert all(name.startswith("maize_") for name, _ in ev["top3"])  # crop mask applied
    assert ev["top3"][0][1] >= ev["top3"][1][1] >= ev["top3"][2][1]

    retake = agent.decide(blurry_image, "maize")
    assert not retake.evidence["quality_passed"] and retake.evidence["top3"] == []
    assert retake.evidence["blur"] < retake.evidence["blur_min"]


def test_missing_image_is_rejected(make_agent):
    with pytest.raises(ValueError):
        make_agent().decide(None, "cassava")
