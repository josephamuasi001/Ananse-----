"""ANANSE web app (Gradio). Run with:  python app.py

Plain English:
    The farmer picks a crop, uploads or takes a photo, and gets ONE card:
      - DIAGNOSE: disease name, "High/Medium confidence", guidance, and
                  "confirm with an extension officer"
      - RETAKE:   why the photo was rejected and tips for a better one
      - REFER:    "we are not sure - please see an extension officer"

    If config.json has "fake_model": true, the app uses a pretend model so we
    can build and test the screen before the real model exists. A big DEMO
    banner is shown so nobody mistakes it for a real answer.

Privacy: we never save the photo. Gradio briefly keeps uploads in a temporary
folder; delete_cache removes them automatically (see config app.delete_cache_seconds).
Analytics are switched off.
"""

import os

import gradio as gr

from ananse import load_config
from ananse.agent import Agent
from ananse.cards import format_card, format_trace, load_guidance

config = load_config()
guidance = load_guidance(config)
agent = Agent(config)  # loads the model ONCE, when the app starts
DEMO = bool(config.get("fake_model", False))

CROP_CHOICES = [(crop.capitalize(), crop) for crop in config["crops"]]

INTRO = """# 🌿 ANANSE
**Check a cassava or maize leaf from a photo.**

1. Choose your crop.
2. Take or upload a clear photo of **one leaf**, in daylight.
3. Press **Check my leaf**.
"""

FOOTER = """<sub>ANANSE is a student research tool (DCIT313, University of Ghana). It does not
replace an agricultural extension officer. We do not save your photo, your name,
your phone number or your location.</sub>"""


def check_leaf(crop, image):
    """Called when the button is pressed. Returns (card, agent trace)."""
    if image is None:
        return "### 📷 Please add a photo of one leaf first.", ""
    if crop not in config["crops"]:
        return "### Please choose your crop first.", ""
    action = agent.decide(image, crop)
    return format_card(action, guidance, config, demo=DEMO), format_trace(action)


cache_seconds = config["app"]["delete_cache_seconds"]
with gr.Blocks(analytics_enabled=False, delete_cache=(cache_seconds, cache_seconds)) as demo:
    gr.Markdown(INTRO)
    if DEMO:
        gr.Markdown("> 🧪 **Demo mode:** the real model is not loaded yet. Answers are random.")
    crop_input = gr.Dropdown(
        choices=CROP_CHOICES, value=config["crops"][0], label="1. Your crop"
    )
    image_input = gr.Image(
        sources=["upload", "webcam"], type="numpy", label="2. Photo of one leaf"
    )
    button = gr.Button("3. Check my leaf", variant="primary", size="lg")
    result = gr.Markdown()
    with gr.Accordion("How ANANSE decided (agent trace)", open=False):
        trace = gr.Markdown()
    gr.Markdown(FOOTER)

    button.click(check_leaf, inputs=[crop_input, image_input], outputs=[result, trace])


if __name__ == "__main__":
    # On a web host (Render) the PORT environment variable is set: listen on all
    # network interfaces at that port. On a laptop, use Gradio's defaults.
    port = os.environ.get("PORT")
    if port:
        demo.launch(server_name="0.0.0.0", server_port=int(port))
    else:
        demo.launch()
