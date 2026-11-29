"""Turns an agent Action into a short Markdown card for the farmer.

Plain English:
    - Simple words, no raw numbers: "High confidence" / "Medium confidence".
    - DIAGNOSE always says "confirm with an extension officer".
    - Guidance text comes ONLY from guidance.json (with its source shown).
      If an entry is still a "TODO" placeholder we say guidance is not ready
      instead of making anything up.
"""

import json

from ananse import resolve_path
from ananse.agent import DIAGNOSE, RETAKE
from ananse.quality import BLURRY, TOO_BRIGHT, TOO_DARK

CONFIRM_NOTE = (
    "> ⚠️ **This is a computer's guess, not a final answer.** "
    "Please confirm with an agricultural extension officer before you act."
)

RETAKE_MESSAGES = {
    BLURRY: "The photo is **blurry**. Hold the phone still and tap the screen to focus on the leaf.",
    TOO_DARK: "The photo is **too dark**. Take it in daylight, or move out of deep shade.",
    TOO_BRIGHT: "The photo is **too bright**. Avoid direct harsh sun; stand so your shadow covers the leaf.",
}

DEMO_BANNER = (
    "> 🧪 **DEMO MODE** - the real model is not loaded. "
    "This answer is random and must not be used.\n\n"
)


def load_guidance(config):
    """Read guidance.json (skipping the "_comment" key)."""
    with open(resolve_path(config["paths"]["guidance"]), encoding="utf-8") as f:
        data = json.load(f)
    return {k: v for k, v in data.items() if not k.startswith("_")}


def confidence_word(confidence, config):
    """Plain-English confidence. Only diagnoses reach this, so the lowest
    possible value is already at or above the threshold."""
    if confidence >= config["app"]["high_confidence_min"]:
        return "High confidence"
    return "Medium confidence"


def _is_placeholder(text):
    return not text or text.strip().upper().startswith("TODO")


def _diagnose_card(action, guidance, config):
    entry = guidance.get(action.label, {})
    name = entry.get("name", action.label)
    healthy = action.label.endswith("_healthy")
    title = f"## ✅ Your leaf looks healthy" if healthy else f"## 🔎 Likely: {name}"

    lines = [title, f"**{confidence_word(action.confidence, config)}**", ""]
    what = entry.get("what_it_is", "")
    steps = entry.get("next_steps", "")
    if _is_placeholder(what) and _is_placeholder(steps):
        lines.append("_Guidance for this result is not available yet._")
    else:
        if not _is_placeholder(what):
            lines += ["**What it is:** " + what, ""]
        if not _is_placeholder(steps):
            lines += ["**What you can do next:** " + steps, ""]
    lines += ["", CONFIRM_NOTE]
    source = entry.get("source", "")
    if not _is_placeholder(source):
        lines += ["", f"<sub>Source: {source}</sub>"]
    return "\n".join(lines)


def _retake_card(action):
    codes = [c for c in action.reason.split(",") if c]
    lines = ["## 📷 Please take another photo", ""]
    lines += [f"- {RETAKE_MESSAGES.get(c, c)}" for c in codes]
    lines += ["", "**Tip:** fill the picture with one leaf, showing the damaged part clearly."]
    return "\n".join(lines)


def _refer_card():
    return "\n".join(
        [
            "## 🧑🏾‍🌾 Please see an extension officer",
            "",
            "We are **not sure** what is wrong with this leaf, so we will not guess.",
            "",
            "Please show the plant (or this photo) to your local agricultural "
            "extension officer or the MoFA district agriculture office.",
            "",
            "You can also try again with a clearer, closer photo of a different "
            "affected leaf.",
        ]
    )


def format_card(action, guidance, config, demo=False):
    """Return the Markdown card for one Action."""
    if action.type == DIAGNOSE:
        body = _diagnose_card(action, guidance, config)
    elif action.type == RETAKE:
        body = _retake_card(action)
    else:
        body = _refer_card()
    return (DEMO_BANNER if demo else "") + body


def _nice(label):
    return label.replace("_", " ")


def format_trace(action):
    """The agent loop for one photo, step by step, as a Markdown table.

    Shown in the app under "How ANANSE decided", for demonstrations and for
    anyone checking a decision. Uses only the numbers in action.evidence.
    """
    ev = action.evidence
    if not ev:
        return ""
    quality = (
        f"blur {ev['blur']:.1f} (needs ≥ {ev['blur_min']:g}); "
        f"brightness {ev['brightness']:.0f} (needs {ev['brightness_min']:g}–{ev['brightness_max']:g})"
    )
    if ev["quality_passed"]:
        q_result = "passed"
    else:
        q_result = "failed: " + ", ".join(c.replace("_", " ") for c in action.reason.split(",") if c)

    rows = [
        "| Step | What the agent looked at | Result |",
        "|---|---|---|",
        f"| 1. Observe | crop chosen: **{ev['crop']}**, one photo | photo received |",
        f"| 2. Check photo quality | {quality} | {q_result} |",
    ]
    if ev["top3"]:
        top = "; ".join(f"{_nice(n)} {p:.2f}" for n, p in ev["top3"])
        rows.append(
            f"| 3. Model (MobileNetV2, calibrated, only {ev['crop']} classes) | top 3: {top} | "
            f"best guess {_nice(ev['top3'][0][0])} |"
        )
        rule = "≥" if action.type == "DIAGNOSE" else "<"
        rows.append(
            f"| 4. Decide | confidence {action.confidence:.2f} {rule} threshold {ev['threshold']:.2f} | "
            f"**{action.type}** |"
        )
    else:
        rows.append("| 3. Model | skipped: a bad photo is not sent to the model | — |")
        rows.append("| 4. Decide | photo quality failed | **RETAKE** |")
    rows.append(f"| 5. Log | case ID `{action.case_id}`, numbers only (no photo, no personal data) | saved |")
    return "\n".join(rows)
