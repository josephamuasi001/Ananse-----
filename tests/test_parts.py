"""Unit tests for quality checks, masking, calibration maths and cards."""

import math

import numpy as np
import pytest

from ananse import calibration as cal
from ananse.agent import DIAGNOSE, REFER, RETAKE, Action
from ananse.cards import format_card, load_guidance
from ananse.model import FakeModel, mask_to_crop, softmax
from ananse.quality import check_quality, ensure_rgb


# ---- quality --------------------------------------------------------------
def test_sharp_image_passes(config, sharp_image):
    q = check_quality(sharp_image, config)
    assert q["passed"] and q["reason"] == ""
    assert q["blur"] > config["quality"]["blur_min"]


def test_ensure_rgb_handles_gray_and_rgba():
    assert ensure_rgb(np.zeros((10, 12), np.uint8)).shape == (10, 12, 3)
    assert ensure_rgb(np.zeros((10, 12, 4), np.uint8)).shape == (10, 12, 3)


# ---- masking --------------------------------------------------------------
def test_mask_to_crop_zeroes_other_crop_and_sums_to_one(config):
    names = config["class_names"]
    p = softmax(np.arange(len(names), dtype=float))
    m = mask_to_crop(p, "cassava", names)
    assert math.isclose(m.sum(), 1.0)
    for name, value in zip(names, m):
        if name.startswith("maize_"):
            assert value == 0


def test_mask_to_crop_all_zero_falls_back_to_uniform(config):
    names = config["class_names"]
    p = np.zeros(len(names))
    p[names.index("maize_healthy")] = 1.0
    m = mask_to_crop(p, "cassava", names)
    assert m.max() == pytest.approx(1 / 5)  # 5 cassava classes, evenly spread


def test_fake_model_is_repeatable(config, sharp_image):
    fm = FakeModel(config["class_names"], seed=42)
    assert np.allclose(fm.predict(sharp_image), fm.predict(sharp_image))


# ---- calibration ----------------------------------------------------------
def test_fit_temperature_recovers_overconfidence(config):
    """Make labels from probs softmax(z), then show the model logits 3*z.
    The best temperature should come out close to 3."""
    rng = np.random.default_rng(config["seed"])
    z = rng.normal(0, 1.5, size=(4000, 12))
    p = softmax(z)
    labels = np.array([rng.choice(12, p=row) for row in p])
    t = cal.fit_temperature(3 * z, labels, config)
    assert 2.5 < t < 3.5


def test_threshold_values_are_clean(config):
    values = cal.threshold_values(config)
    assert values[0] == 0.5 and values[-1] == 0.95 and len(values) == 10
    assert 0.7 in values  # not 0.7000000000000001


def test_choose_threshold_picks_lowest_meeting_target():
    rows = [
        {"threshold": 0.5, "precision": 0.85, "coverage": 1.0},
        {"threshold": 0.6, "precision": 0.91, "coverage": 0.9},
        {"threshold": 0.7, "precision": 0.95, "coverage": 0.8},
    ]
    assert cal.choose_threshold(rows, 0.90) == (0.6, True)


def test_choose_threshold_reports_when_target_missed():
    rows = [
        {"threshold": 0.5, "precision": 0.70, "coverage": 1.0},
        {"threshold": 0.6, "precision": 0.80, "coverage": 0.5},
        {"threshold": 0.7, "precision": float("nan"), "coverage": 0.0},
    ]
    assert cal.choose_threshold(rows, 0.90) == (0.6, False)


def test_threshold_sweep_counts():
    probs = np.array([[0.9, 0.1], [0.6, 0.4], [0.3, 0.7]])
    labels = np.array([0, 1, 1])
    rows = cal.threshold_sweep(probs, labels, [0.5, 0.8])
    assert rows[0]["coverage"] == pytest.approx(1.0)
    assert rows[0]["precision"] == pytest.approx(2 / 3)
    assert rows[1]["coverage"] == pytest.approx(1 / 3)
    assert rows[1]["precision"] == pytest.approx(1.0)


# ---- cards ----------------------------------------------------------------
def test_cards_use_words_not_numbers(config):
    guidance = load_guidance(config)
    high = format_card(Action(DIAGNOSE, "cassava_mosaic", 0.97, "confident"), guidance, config)
    medium = format_card(Action(DIAGNOSE, "cassava_mosaic", 0.81, "confident"), guidance, config)
    assert "High confidence" in high and "0.97" not in high
    assert "Medium confidence" in medium
    assert "extension officer" in high

    retake = format_card(Action(RETAKE, None, None, "blurry,too_dark"), guidance, config)
    assert "blurry" in retake and "too dark" in retake

    refer = format_card(Action(REFER, "maize_leaf_spot", 0.5, "low_confidence"), guidance, config)
    assert "extension officer" in refer
    assert "Leaf spot" not in refer  # a referral must not show a guess


def test_demo_banner_only_in_demo_mode(config):
    guidance = load_guidance(config)
    a = Action(REFER, None, 0.4, "low_confidence")
    assert "DEMO" in format_card(a, guidance, config, demo=True)
    assert "DEMO" not in format_card(a, guidance, config, demo=False)


def test_trace_shows_every_step_of_the_agent_loop(config, make_agent, sharp_image, blurry_image):
    from ananse.cards import format_trace
    from tests.conftest import probs_with_top

    agent = make_agent(probs_with_top(config, "cassava_mosaic", 0.95))
    action = agent.decide(sharp_image, "cassava")
    trace = format_trace(action)
    for step in ["1. Observe", "2. Check photo quality", "3. Model", "4. Decide", "5. Log"]:
        assert step in trace
    assert "DIAGNOSE" in trace and action.case_id in trace

    retake = format_trace(agent.decide(blurry_image, "cassava"))
    assert "RETAKE" in retake and "skipped" in retake


def test_placeholder_guidance_is_never_shown_as_advice(config):
    fake_guidance = {"cassava_mosaic": {"name": "Cassava mosaic disease", "what_it_is": "TODO",
                                        "next_steps": "TODO: fill in", "source": "TODO"}}
    card = format_card(Action(DIAGNOSE, "cassava_mosaic", 0.95, "confident"), fake_guidance, config)
    assert "TODO" not in card
    assert "not available yet" in card and "extension officer" in card


def test_ece_is_zero_when_confidence_matches_accuracy():
    # 4 predictions at confidence 0.75, 3 of them right -> perfectly calibrated
    probs = np.array([[0.75, 0.25]] * 4)
    labels = np.array([0, 0, 0, 1])
    assert cal.expected_calibration_error(probs, labels, n_bins=10) == pytest.approx(0.0)
    # always 0.99 confident but only half right -> badly calibrated
    over = np.array([[0.99, 0.01]] * 4)
    assert cal.expected_calibration_error(over, np.array([0, 1, 0, 1]), n_bins=10) > 0.4
