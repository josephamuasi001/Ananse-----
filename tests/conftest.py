"""Shared test helpers ("fixtures"). pytest loads this file automatically.

Everything here is FAKE: synthetic images and a FakeModel with fixed
probabilities. No real model, no internet and no TensorFlow are needed.
"""

import copy

import numpy as np
import pytest

from ananse import load_config
from ananse.agent import Agent
from ananse.model import FakeModel

TEST_THRESHOLD = 0.80


@pytest.fixture
def config():
    """A copy of config.json that tests may change freely."""
    return copy.deepcopy(load_config())


def checkerboard(low, high, size=600, square=8):
    """A sharp image: lots of hard edges -> high Laplacian variance."""
    yy, xx = np.indices((size, size)) // square
    gray = np.where((yy + xx) % 2 == 0, low, high).astype(np.uint8)
    return np.stack([gray] * 3, axis=-1)


@pytest.fixture
def sharp_image():
    return checkerboard(100, 160)  # mean 130: well lit, sharp


@pytest.fixture
def blurry_image():
    return np.full((600, 600, 3), 128, dtype=np.uint8)  # no edges at all


@pytest.fixture
def dark_image():
    return checkerboard(0, 20)  # sharp but mean brightness 10


@pytest.fixture
def bright_image():
    return checkerboard(235, 255)  # sharp but mean brightness 245


def probs_with_top(config, label, top):
    """12 probabilities with `top` on `label`; the rest spread over the SAME crop.

    Because all the mass is on one crop, masking to that crop leaves the
    numbers unchanged, so the agent sees exactly `top` as its confidence.
    """
    names = config["class_names"]
    crop = label.split("_")[0]
    same_crop = [i for i, n in enumerate(names) if n.startswith(crop + "_") and n != label]
    probs = np.zeros(len(names))
    probs[names.index(label)] = top
    probs[same_crop[0]] = 1.0 - top  # all of the rest on one class: sums exactly
    return probs


@pytest.fixture
def make_agent(config, tmp_path):
    """Build an Agent with a FakeModel that always returns `probs`."""

    def _make(probs=None):
        if probs is None:
            probs = probs_with_top(config, "cassava_mosaic", 0.95)
        model = FakeModel(config["class_names"], fixed_probs=probs)
        return Agent(
            config=config,
            model=model,
            threshold=TEST_THRESHOLD,
            log_path=tmp_path / "cases.csv",
        )

    return _make
