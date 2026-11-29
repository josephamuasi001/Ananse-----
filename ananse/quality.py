"""Photo quality checks: run these BEFORE the model sees the image.

Plain English:
    A blurry or very dark photo gives the model rubbish input, so we ask the
    farmer to retake it instead of guessing.

    - Blur score       = variance of the Laplacian (an edge detector).
                         Sharp photo -> many strong edges -> HIGH variance.
                         Blurry photo -> soft edges -> LOW variance.
    - Brightness score = mean of the grayscale pixels (0 = black, 255 = white).

    The blur score depends on image size (a huge photo has more pixels per
    edge), so we first shrink every photo to the same size
    (config "quality.analysis_long_side") before measuring. That way one
    cut-off works for every phone.

All cut-offs come from config.json -> "quality". Nothing is hard-coded here.
"""

import cv2
import numpy as np

# Reason codes. cards.py turns these into friendly sentences.
BLURRY = "blurry"
TOO_DARK = "too_dark"
TOO_BRIGHT = "too_bright"


def ensure_rgb(image):
    """Return `image` as an RGB uint8 array (H, W, 3), whatever it was before.

    Gradio and phones can give us grayscale (H, W) or RGBA (H, W, 4) images,
    and occasionally floats. This makes them all the same shape and type.
    """
    image = np.asarray(image)
    if image.dtype != np.uint8:
        # Floats in 0..1 are scaled up; anything else is clipped to 0..255.
        if np.issubdtype(image.dtype, np.floating) and image.max() <= 1.0:
            image = image * 255.0
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    return image


def _gray_for_analysis(image, long_side):
    """Grayscale copy, shrunk so its longest side is at most `long_side`."""
    gray = cv2.cvtColor(ensure_rgb(image), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    scale = long_side / max(h, w)
    if scale < 1:  # only shrink, never enlarge (enlarging adds fake blur)
        new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        gray = cv2.resize(gray, new_size, interpolation=cv2.INTER_AREA)
    return gray


def blur_score(image, long_side):
    """Variance of the Laplacian. Higher = sharper."""
    gray = _gray_for_analysis(image, long_side)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def brightness_score(image, long_side):
    """Mean grayscale value, 0 (black) to 255 (white)."""
    return float(_gray_for_analysis(image, long_side).mean())


def check_quality(image, config):
    """Score the image and decide pass/fail using the config cut-offs.

    Returns a dict like:
        {"blur": 153.2, "brightness": 118.0, "passed": True, "reason": ""}
    `reason` holds the failure codes joined by "," (e.g. "blurry,too_dark").
    """
    q = config["quality"]
    gray = _gray_for_analysis(image, q["analysis_long_side"])
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())

    reasons = []
    if blur < q["blur_min"]:
        reasons.append(BLURRY)
    if brightness < q["brightness_min"]:
        reasons.append(TOO_DARK)
    if brightness > q["brightness_max"]:
        reasons.append(TOO_BRIGHT)

    return {
        "blur": blur,
        "brightness": brightness,
        "passed": not reasons,
        "reason": ",".join(reasons),
    }
