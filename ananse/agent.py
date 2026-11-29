"""The decision-maker: turns a photo + crop into exactly ONE action.

Plain English - the rules, in order:
    1. If the photo fails the quality check        -> RETAKE
    2. Else if the top (crop-masked) probability
       is >= the threshold                         -> DIAGNOSE
    3. Else                                        -> REFER (to an extension officer)

There is no LLM here. The "intelligence" is the CNN in model.py plus these
explicit rules. Every decision is logged by logger.py.

choose_action() holds the rules with no side effects, so the evaluation
notebook can use EXACTLY the same rules on the test set.
"""

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ananse import load_config, resolve_path
from ananse.logger import log_case
from ananse.model import load_calibration, load_model, mask_to_crop
from ananse.quality import check_quality, ensure_rgb

# The three possible actions. Using constants avoids typos like "DIAGNOSIS".
DIAGNOSE = "DIAGNOSE"
RETAKE = "RETAKE"
REFER = "REFER"

# Reason codes for the two non-quality outcomes.
CONFIDENT = "confident"
LOW_CONFIDENCE = "low_confidence"


@dataclass
class Action:
    """What the agent decided for one photo."""

    type: str                    # DIAGNOSE, RETAKE or REFER
    label: Optional[str]         # e.g. "cassava_mosaic" (None for RETAKE)
    confidence: Optional[float]  # top masked probability (None for RETAKE)
    reason: str                  # short code: "blurry", "confident", ...


def choose_action(quality_result, masked_probs, threshold, class_names):
    """Apply the three rules. No logging, no model calls: just the logic."""
    if not quality_result["passed"]:
        return Action(RETAKE, None, None, quality_result["reason"])

    top = int(np.argmax(masked_probs))
    confidence = float(masked_probs[top])
    # math.isclose makes "exactly at the threshold" count as a pass, even if
    # floating-point arithmetic gives 0.7999999999 instead of 0.8.
    if confidence >= threshold or math.isclose(confidence, threshold):
        return Action(DIAGNOSE, class_names[top], confidence, CONFIDENT)
    return Action(REFER, class_names[top], confidence, LOW_CONFIDENCE)


class Agent:
    """Holds the model, threshold and log file so they are loaded only once."""

    def __init__(self, config=None, model=None, threshold=None, log_path=None):
        self.config = config or load_config()
        self.class_names = self.config["class_names"]
        self.model = model if model is not None else load_model(self.config)
        if threshold is None:
            threshold = load_calibration(self.config)["threshold"]
        self.threshold = float(threshold)
        self.log_path = log_path or resolve_path(self.config["paths"]["log"])

    def decide(self, image, crop):
        """Look at one photo for one crop, log it, and return an Action."""
        if crop not in self.config["crops"]:
            raise ValueError(f"crop must be one of {self.config['crops']}, got '{crop}'")
        if image is None:
            raise ValueError("No image given")

        image = ensure_rgb(image)
        quality = check_quality(image, self.config)

        masked = None
        if quality["passed"]:  # don't waste time running the model on a bad photo
            probs = self.model.predict(image)
            masked = mask_to_crop(probs, crop, self.class_names)

        action = choose_action(quality, masked, self.threshold, self.class_names)

        log_case(
            self.log_path,
            crop=crop,
            blur=quality["blur"],
            brightness=quality["brightness"],
            top_label=action.label,
            confidence=action.confidence,
            action=action.type,
        )
        return action


_default_agent = None


def decide(image, crop):
    """Shortcut: decide(image, crop) using settings from config.json."""
    global _default_agent
    if _default_agent is None:
        _default_agent = Agent()
    return _default_agent.decide(image, crop)
