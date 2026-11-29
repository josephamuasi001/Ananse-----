"""The CNN wrapper: loads the TFLite model and returns calibrated probabilities.

Plain English:
    - We load the model file ONCE (it is slow) and reuse it for every photo.
    - The model outputs "logits" (raw scores). We divide them by a temperature
      T and apply softmax. This is "temperature scaling": it makes the
      probabilities more honest, so 0.9 means "right about 90% of the time".
    - The farmer already told us the crop, so mask_to_crop() sets the other
      crop's classes to zero and rescales the rest to add up to 1 again.
      (A cassava photo can never be labelled as a maize disease.)
    - FakeModel is a pretend model so the app and tests work before the real
      model is trained. It is switched on by "fake_model": true in config.json.

T and the threshold come from models/threshold.json. While that file is still
a placeholder, we fall back to config.json -> "calibration".
"""

import hashlib
import json
import threading

import numpy as np
from PIL import Image

from ananse import resolve_path


def softmax(logits):
    """Turn raw scores into probabilities that add up to 1 (numerically safe)."""
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def crop_indices(crop, class_names):
    """Positions of the classes that belong to `crop` (e.g. all "cassava_*")."""
    idx = [i for i, name in enumerate(class_names) if name.startswith(crop + "_")]
    if not idx:
        raise ValueError(f"Unknown crop '{crop}'")
    return idx


def mask_to_crop(probs, crop, class_names):
    """Zero out the classes that do not belong to `crop`, then renormalise.

    Args:
        probs: array (12,) of probabilities.
        crop: "cassava" or "maize".
        class_names: list of 12 names like "cassava_mosaic".
    Returns:
        array (12,) where only `crop` classes are non-zero and the total is 1.
    """
    probs = np.asarray(probs, dtype=np.float64)
    keep = crop_indices(crop, class_names)
    masked = np.zeros_like(probs)
    masked[keep] = probs[keep]
    total = masked.sum()
    if total <= 0:
        # The model gave this crop no probability at all (very unlikely).
        # Spread it evenly: that is maximum uncertainty, so the agent will REFER.
        masked[keep] = 1.0 / len(keep)
        return masked
    return masked / total


def load_calibration(config):
    """Return {"temperature": T, "threshold": t, "source": ...}.

    Uses models/threshold.json if notebook 04 has filled it in; otherwise the
    defaults in config.json -> "calibration".
    """
    cal = config["calibration"]
    result = {
        "temperature": cal["default_temperature"],
        "threshold": cal["default_threshold"],
        "source": "config.json defaults",
    }
    path = resolve_path(config["paths"]["threshold"])
    if path.is_file():
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("temperature") is not None and saved.get("threshold") is not None:
            result["temperature"] = float(saved["temperature"])
            result["threshold"] = float(saved["threshold"])
            result["source"] = str(path.name)
    return result


def _make_interpreter(model_path):
    """Create a TFLite interpreter using whichever library is installed.

    1. ai-edge-litert  (small; used on the Render web host / Linux)
    2. tflite-runtime  (older small package)
    3. tensorflow      (big; used on Kaggle and on Windows)
    """
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            try:
                import tensorflow as tf
            except ImportError as err:
                raise ImportError(
                    "No TFLite runtime found to run the model. Linux/macOS: "
                    "pip install ai-edge-litert. Windows: use Python 3.10-3.12 and "
                    "pip install tensorflow-cpu (see README, Part A). Or set "
                    '"fake_model": true in config.json for demo mode.'
                ) from err

            Interpreter = tf.lite.Interpreter
    return Interpreter(model_path=str(model_path))


class AnanseModel:
    """The real model: a TFLite MobileNetV2 that outputs 12 logits."""

    def __init__(self, config, model_path=None, temperature=None):
        self.class_names = config["class_names"]
        self.size = config["image"]["size"]
        path = resolve_path(model_path or config["paths"]["model"])
        if not path.is_file():
            raise FileNotFoundError(
                f"Model file not found: {path}. Train it with the notebooks, or set "
                '"fake_model": true in config.json to use the demo model.'
            )
        self.interpreter = _make_interpreter(path)
        self.interpreter.allocate_tensors()
        self.input_index = self.interpreter.get_input_details()[0]["index"]
        self.output_index = self.interpreter.get_output_details()[0]["index"]
        if temperature is None:
            temperature = load_calibration(config)["temperature"]
        self.temperature = float(temperature)
        # A TFLite interpreter must not be used by two requests at once.
        self._lock = threading.Lock()

    def preprocess(self, image):
        """RGB array -> (1, size, size, 3) float32, scaled like mobilenet_v2.

        MobileNetV2's preprocess_input maps pixels 0..255 to -1..1, i.e.
        x / 127.5 - 1. These constants belong to the architecture, not to us.
        PIL's bilinear resize smooths while shrinking, which matches the
        training pipeline's tf.image.resize(..., antialias=True).
        """
        from ananse.quality import ensure_rgb

        pil = Image.fromarray(ensure_rgb(image))
        pil = pil.resize((self.size, self.size), Image.BILINEAR)
        x = np.asarray(pil, dtype=np.float32) / 127.5 - 1.0
        return x[np.newaxis]

    def predict_logits(self, image):
        """Raw 12 scores from the network (before temperature and softmax)."""
        x = self.preprocess(image)
        with self._lock:
            self.interpreter.set_tensor(self.input_index, x)
            self.interpreter.invoke()
            logits = self.interpreter.get_tensor(self.output_index)[0]
        return np.array(logits, dtype=np.float64)

    def predict(self, image):
        """Calibrated probabilities for all 12 classes: softmax(logits / T)."""
        return softmax(self.predict_logits(image) / self.temperature)


class FakeModel:
    """A PRETEND model for building the app and for tests. NOT a diagnosis.

    - With `fixed_probs`, it always returns exactly those probabilities
      (tests use this to force a 0.95 or 0.55 confidence).
    - Without it, it makes up repeatable random probabilities from the
      photo's pixels, so the same photo always gives the same demo answer.
    """

    def __init__(self, class_names, fixed_probs=None, seed=42, logit_scale=3.0):
        self.class_names = class_names
        self.fixed_probs = None if fixed_probs is None else np.asarray(fixed_probs, float)
        self.seed = seed
        self.logit_scale = logit_scale

    def predict(self, image):
        if self.fixed_probs is not None:
            return self.fixed_probs.copy()
        small = np.ascontiguousarray(np.asarray(image)[::16, ::16])
        digest = hashlib.sha256(small.tobytes()).digest()
        rng = np.random.default_rng([self.seed, int.from_bytes(digest[:8], "little")])
        return softmax(rng.normal(0.0, self.logit_scale, len(self.class_names)))


def load_model(config):
    """FakeModel if config says "fake_model": true, otherwise the real one."""
    if config.get("fake_model", False):
        return FakeModel(
            config["class_names"],
            seed=config["seed"],
            logit_scale=config["fake_model_logit_scale"],
        )
    return AnanseModel(config)
