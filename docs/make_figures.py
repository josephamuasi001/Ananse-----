"""Draw the report figures that are not produced by the notebooks.

Run from the repo root:  python docs/make_figures.py
Writes docs/figures/architecture.png and docs/figures/agent_loop.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

C_DATA, C_PERC, C_POL, C_ACT, C_LOG, C_HUM = (
    "#dbe9f6", "#e3f1de", "#fdf0d5", "#f9dcdc", "#ececec", "#efe3f6")


def box(ax, x, y, w, h, text, color, bold_first=True, size=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="#444444", lw=1))
    lines = text.split("\n")
    if bold_first:
        ax.text(x + w / 2, y + h - 0.17, lines[0], ha="center", va="top", fontsize=size,
                fontweight="bold")
        ax.text(x + w / 2, y + h - 0.45, "\n".join(lines[1:]), ha="center", va="top",
                fontsize=size - 1.2, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size)


def arrow(ax, a, b, label=None, style="-|>", color="#333333", ls="-", rad=0.0, lpos=0.5, loff=(0, 0.12)):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=12, color=color, lw=1.2,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))
    if label:
        x = a[0] + (b[0] - a[0]) * lpos + loff[0]
        y = a[1] + (b[1] - a[1]) * lpos + loff[1]
        ax.text(x, y, label, ha="center", va="bottom", fontsize=7.3, color=color,
                bbox=dict(fc="white", ec="none", pad=0.5))


def architecture():
    fig, ax = plt.subplots(figsize=(13, 7.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    # Offline / training zone
    ax.add_patch(FancyBboxPatch((0.15, 4.95), 12.7, 2.5, boxstyle="round,pad=0.02", fc="none",
                                ec="#7a9cc6", lw=1.2, ls="--"))
    ax.text(0.3, 7.3, "OFFLINE · Kaggle notebooks 01–06 (GPU/CPU), seed 42", fontsize=8.5,
            color="#3b6aa0", fontweight="bold", va="top")
    box(ax, 0.4, 5.15, 2.3, 1.85, "Data source\nCCMT raw images\n(Mensah et al. 2023,\nCC BY 4.0)\ncassava + maize,\n12 classes", C_DATA)
    box(ax, 3.1, 5.15, 2.4, 1.85, "01 Data prep\nphash de-duplication\n(752 removed) →\nstratified split\n70/15/15 → splits.csv", C_DATA)
    box(ax, 5.9, 5.15, 2.4, 1.85, "02–03 Train\nMobileNetV2 (ImageNet)\nfrozen baseline →\nfine-tune top layers,\nclass weights", C_DATA)
    box(ax, 8.7, 5.15, 2.0, 1.85, "04 Calibrate\ntemperature T=1.19\nthreshold 0.50\n(on VALIDATION)\n→ .tflite", C_DATA)
    box(ax, 11.0, 5.15, 1.7, 1.85, "05–06 Test\nONCE on frozen\ntest set\n(1,807 images)\n→ results/", C_DATA)
    for x0, x1 in [(2.7, 3.1), (5.5, 5.9), (8.3, 8.7), (10.7, 11.0)]:
        arrow(ax, (x0, 6.07), (x1, 6.07))

    # Online / runtime zone
    ax.add_patch(FancyBboxPatch((0.15, 0.15), 12.7, 4.55, boxstyle="round,pad=0.02", fc="none",
                                ec="#5b9a4f", lw=1.2, ls="--"))
    ax.text(0.3, 4.6, "ONLINE · ANANSE agent (Gradio app, Render free CPU) — no LLM, no paid API",
            fontsize=8.5, color="#3f7a35", fontweight="bold", va="top")

    box(ax, 0.35, 2.3, 1.75, 1.55, "Farmer\n(human user)\nchooses crop,\ntakes 1 photo", C_HUM)
    box(ax, 2.5, 2.3, 1.85, 1.55, "Perception\ninput handler:\ncrop ∈ {cassava, maize},\nimage → RGB", C_PERC)
    box(ax, 4.75, 2.3, 1.9, 1.55, "Quality gate\n(OpenCV)\nblur = var. of Laplacian\n≥ 5; brightness\nin 40–220", C_PERC)
    box(ax, 7.05, 2.3, 2.15, 1.55, "Model\nMobileNetV2 .tflite\nlogits ÷ T → softmax\n→ keep only the\nchosen crop's classes", C_POL)
    box(ax, 9.6, 2.3, 1.55, 1.55, "Policy\nconfidence\n≥ 0.50 ?", C_POL)
    box(ax, 11.4, 3.05, 1.35, 0.95, "DIAGNOSE\n+ guidance card\n+ 'confirm with\nofficer'", C_ACT, size=7.8)
    box(ax, 11.4, 1.85, 1.35, 0.95, "REFER\nsee extension\nofficer", C_ACT, size=7.8)
    box(ax, 4.85, 0.45, 1.7, 1.0, "RETAKE\nwhy + photo tips", C_ACT, size=7.8)

    arrow(ax, (2.1, 3.07), (2.5, 3.07))
    arrow(ax, (4.35, 3.07), (4.75, 3.07))
    arrow(ax, (6.65, 3.07), (7.05, 3.07), "pass", lpos=0.5)
    arrow(ax, (5.7, 2.3), (5.7, 1.45), "fail", loff=(0.25, 0))
    arrow(ax, (9.2, 3.07), (9.6, 3.07))
    arrow(ax, (11.15, 3.3), (11.4, 3.5), "yes", loff=(0, 0.05))
    arrow(ax, (11.15, 2.8), (11.4, 2.35), "no", loff=(0, -0.25))

    box(ax, 7.05, 0.45, 2.15, 1.25, "Knowledge (DIAGNOSE card)\nguidance.json: 12 entries,\neach with a published\nsource; no pesticide\nnames or doses", C_LOG)

    box(ax, 9.55, 0.3, 1.7, 1.35, "Log\nlogs/cases.csv:\ncase ID, crop, scores,\nlabel, confidence,\naction, reason", C_LOG, size=8)
    arrow(ax, (12.07, 1.85), (12.07, 1.6))
    arrow(ax, (10.4, 2.3), (10.4, 1.65), "every action", ls="--", color="#777777", loff=(0.0, -0.05))
    arrow(ax, (5.7, 0.45), (10.0, 0.3), ls="--", color="#777777", rad=0.12)

    box(ax, 11.4, 0.3, 1.35, 1.3, "Extension\nofficer\n(human in\nthe loop)", C_HUM, size=8)

    ax.text(0.35, 1.95, "Data boundary: the photo stays in memory\nonly; it is never saved or sent elsewhere.\n"
            "No names, phone numbers or locations.\nGradio cache auto-deleted (600 s).",
            fontsize=7.4, color="#8a2a2a", va="top")
    arrow(ax, (9.7, 5.15), (8.3, 3.85), ls=":", color="#3b6aa0")
    ax.text(10.95, 4.62, "artefacts: .tflite, threshold.json, config.json", fontsize=7.3,
            color="#3b6aa0", ha="center", va="top")

    fig.savefig(OUT / "architecture.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def agent_loop():
    fig, ax = plt.subplots(figsize=(11, 1.9))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 1.9)
    ax.axis("off")
    steps = [
        ("1. Observe", "crop + photo", C_HUM),
        ("2. Perceive", "blur, brightness", C_PERC),
        ("3. Infer", "calibrated, crop-masked\nprobabilities", C_POL),
        ("4. Decide", "rules: quality →\nthreshold", C_POL),
        ("5. Act", "DIAGNOSE / REFER /\nRETAKE card", C_ACT),
        ("6. Log", "case ID + reason\n(no personal data)", C_LOG),
    ]
    for i, (t, s, c) in enumerate(steps):
        x = 0.1 + i * 1.82
        box(ax, x, 0.35, 1.55, 1.2, f"{t}\n{s}", c, size=8.5)
        if i:
            arrow(ax, (x - 0.27, 0.95), (x, 0.95))
    fig.savefig(OUT / "agent_loop.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    agent_loop()
    print("Wrote", sorted(p.name for p in OUT.glob("*.png")))
