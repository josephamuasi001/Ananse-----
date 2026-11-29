"""Training helpers shared by the Kaggle notebooks (needs TensorFlow).

Plain English:
    The notebooks all need the same pieces: find files on Kaggle, load a
    split, build a tf.data pipeline, build the model. Putting them here means
    every notebook prepares images in EXACTLY the same way.

    The app does NOT import this file, so the deployed app does not need
    TensorFlow.

Safety rule: load_split(..., "test") refuses to run unless you pass
allow_test=True. Only notebook 05 does that.
"""

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd

from ananse import REPO_ROOT, resolve_path

KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")


# --------------------------------------------------------------------------
# Finding files (works on Kaggle and on a laptop)
# --------------------------------------------------------------------------
def output_dir():
    """Where notebooks save things: /kaggle/working on Kaggle, else the repo."""
    out = KAGGLE_WORKING if KAGGLE_WORKING.exists() else REPO_ROOT / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _is_real(path):
    """False for the empty placeholders shipped in the repo.

    data/splits.csv starts as a header line only, and models/threshold.json
    starts with "_placeholder": true. Skipping them lets a notebook use the
    real file from an attached notebook output instead.
    """
    if path.suffix == ".csv":
        with open(path, encoding="utf-8") as f:
            return sum(1 for _ in zip(range(2), f)) > 1
    if path.suffix == ".json":
        with open(path, encoding="utf-8") as f:
            return '"_placeholder": true' not in f.read()
    return True


def find_file(name, required=True):
    """Look for a file by name in the usual places, newest outputs first.

    Order: /kaggle/working, the repo (root, data/, models/), then anything
    attached under /kaggle/input (datasets or other notebooks' outputs).
    Empty placeholder files are skipped.
    """
    candidates = [
        KAGGLE_WORKING / name,
        REPO_ROOT / "outputs" / name,  # where notebooks save when run locally
        Path.cwd() / name,
        REPO_ROOT / name,
        REPO_ROOT / "data" / name,
        REPO_ROOT / "models" / name,
    ]
    for c in candidates:
        if c.is_file() and _is_real(c):
            return c
    if KAGGLE_INPUT.exists():
        for depth in range(1, 6):
            hits = sorted(KAGGLE_INPUT.glob("/".join(["*"] * depth) + "/" + name))
            hits = [h for h in hits if _is_real(h)]
            if hits:
                return hits[0]
    if required:
        raise FileNotFoundError(
            f"Could not find '{name}'. On Kaggle, click 'Add Input' and attach the "
            "dataset or notebook output that contains it."
        )
    return None


def is_augmented(path):
    """True if any folder in `path` is an augmented-data folder."""
    return any("augment" in part.lower() for part in Path(path).parts)


def find_raw_dir(config):
    """The folder that directly holds the RAW Cassava/ and Maize/ folders.

    The full CCMT download contains BOTH "Raw Data" and "...-Augmented"
    copies. We search inside data.raw_dir (or all of /kaggle/input) for a
    folder that has both a Cassava and a Maize subfolder, skip anything
    augmented, and prefer a path that says "raw".
    """
    configured = Path(config["data"]["raw_dir"])
    search_roots = [configured] if configured.is_dir() else []
    if KAGGLE_INPUT.exists():
        search_roots.append(KAGGLE_INPUT)

    crops = {c.lower() for c in config["crops"]}
    for root in search_roots:
        found = []
        for depth in range(0, 7):
            pattern = "/".join(["*"] * depth) if depth else "."
            for d in sorted(root.glob(pattern)):
                if not d.is_dir() or is_augmented(d):
                    continue
                children = {c.name.lower() for c in d.iterdir() if c.is_dir()}
                if crops <= children:
                    found.append(d)
            if found:
                raw_first = sorted(found, key=lambda p: "raw" not in str(p).lower())
                return raw_first[0]
    raise FileNotFoundError(
        f"No folder with raw Cassava/ and Maize/ subfolders found (looked in "
        f"{[str(r) for r in search_roots]}). Attach the CCMT dataset and/or "
        "fix data.raw_dir in config.json."
    )


# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
def set_seed(seed):
    """Seed Python, NumPy and TensorFlow (seed 42 from config)."""
    import tensorflow as tf

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------
def load_split(config, split, allow_test=False):
    """Rows of splits.csv for one split, with full paths and integer labels."""
    if split == "test" and not allow_test:
        raise RuntimeError(
            "The test set is locked. Only notebooks/05_evaluate.ipynb may use it."
        )
    df = pd.read_csv(find_file("splits.csv"))
    df = df[df["split"] == split].reset_index(drop=True)
    raw_dir = find_raw_dir(config)
    df["abs_path"] = [str(raw_dir / p) for p in df["path"]]
    df["y"] = [config["class_names"].index(lbl) for lbl in df["label"]]
    return df


def class_weights(df, num_classes):
    """'Balanced' weights: rare classes count more in the loss."""
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.arange(num_classes)
    weights = compute_class_weight("balanced", classes=classes, y=df["y"].values)
    return {int(c): float(w) for c, w in zip(classes, weights)}


# --------------------------------------------------------------------------
# tf.data pipeline
# --------------------------------------------------------------------------
def make_augmenter(config):
    """Random flips, rotation, zoom, brightness and contrast (TRAIN ONLY)."""
    import tensorflow as tf

    a = config["training"]["augment"]
    seed = config["seed"]
    L = tf.keras.layers
    return tf.keras.Sequential(
        [
            L.RandomFlip("horizontal_and_vertical", seed=seed),
            L.RandomRotation(a["rotation_degrees"] / 360.0, seed=seed),
            L.RandomZoom(a["zoom"], seed=seed),
            L.RandomBrightness(a["brightness"], value_range=(0, 255), seed=seed),
            L.RandomContrast(a["contrast"], seed=seed),
        ],
        name="augment",
    )


def make_dataset(df, config, training=False, augment=False):
    """Images -> 224x224 -> (optional augmentation) -> preprocess_input.

    - Decoded, resized images are cached in memory as uint8 so each big JPEG
      is decoded only once.
    - training=True shuffles (seeded) every epoch.
    - augment=True adds random augmentation. Use it for TRAIN only.
    """
    import tensorflow as tf

    size = config["image"]["size"]
    seed = config["seed"]
    batch = config["training"]["batch_size"]
    AUTOTUNE = tf.data.AUTOTUNE
    preprocess = tf.keras.applications.mobilenet_v2.preprocess_input

    def load(path, label):
        raw = tf.io.read_file(path)
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, [size, size], method="bilinear", antialias=True)
        img = tf.cast(tf.clip_by_value(tf.round(img), 0, 255), tf.uint8)
        return img, label

    ds = tf.data.Dataset.from_tensor_slices(
        (df["abs_path"].tolist(), df["y"].values.astype("int32"))
    )
    ds = ds.map(load, num_parallel_calls=AUTOTUNE).cache()
    if training:
        ds = ds.shuffle(len(df), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch).map(lambda x, y: (tf.cast(x, tf.float32), y))
    if augment:
        augmenter = make_augmenter(config)
        ds = ds.map(
            lambda x, y: (tf.clip_by_value(augmenter(x, training=True), 0.0, 255.0), y),
            num_parallel_calls=AUTOTUNE,
        )
    ds = ds.map(lambda x, y: (preprocess(x), y), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


def images_only(ds):
    """Drop the labels from a (image, label) dataset (for model.predict)."""
    return ds.map(lambda x, y: x)


def labels_of(ds):
    """All labels of a dataset, in order, as a NumPy array."""
    return np.concatenate([y.numpy() for _, y in ds])


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def build_model(config):
    """Frozen MobileNetV2 -> GAP -> Dropout -> Dense(12) "logits" -> softmax.

    The Dense layer and the softmax are separate layers so we can later grab
    the logits for temperature scaling.
    """
    import tensorflow as tf

    size = config["image"]["size"]
    n = len(config["class_names"])
    L = tf.keras.layers

    base = tf.keras.applications.MobileNetV2(
        input_shape=(size, size, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(size, size, 3), name="image")
    x = base(inputs, training=False)  # training=False keeps BatchNorm frozen
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(config["training"]["baseline_dropout"], seed=config["seed"])(x)
    logits = L.Dense(n, name="logits")(x)
    outputs = L.Activation("softmax", name="probs")(logits)
    return tf.keras.Model(inputs, outputs, name="ananse")


def get_base(model):
    """The MobileNetV2 sub-model inside our model."""
    import tensorflow as tf

    return next(layer for layer in model.layers if isinstance(layer, tf.keras.Model))


def unfreeze_top_layers(model, n_layers):
    """Make the top `n_layers` of MobileNetV2 trainable, except BatchNorm."""
    import tensorflow as tf

    base = get_base(model)
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    return sum(layer.trainable for layer in base.layers)


def logits_model(model):
    """Same network, but it outputs the logits instead of probabilities."""
    import tensorflow as tf

    return tf.keras.Model(model.inputs, model.get_layer("logits").output)


def train_baseline(config, train_ds, val_ds):
    """Stage 3 recipe: frozen base, Adam 1e-3, 10 epochs. Returns (model, history)."""
    import tensorflow as tf

    t = config["training"]
    model = build_model(config)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(t["baseline_lr"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    history = model.fit(train_ds, validation_data=val_ds, epochs=t["baseline_epochs"])
    return model, history


# --------------------------------------------------------------------------
# Metrics and plots
# --------------------------------------------------------------------------
def basic_metrics(y_true, y_pred):
    from sklearn.metrics import accuracy_score, f1_score

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def plot_history(history, title):
    import matplotlib.pyplot as plt

    h = history.history
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, ["loss", "accuracy"]):
        ax.plot(h[key], label="train")
        ax.plot(h["val_" + key], label="val")
        ax.set_title(f"{title}: {key}")
        ax.set_xlabel("epoch")
        ax.legend()
    plt.tight_layout()
    return fig


def plot_confusion(y_true, y_pred, class_names, title, normalize=True):
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, ax = plt.subplots(figsize=(10, 9))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        display_labels=class_names,
        normalize="true" if normalize else None,
        values_format=".2f" if normalize else "d",
        xticks_rotation=60,
        cmap="Greens",
        ax=ax,
        colorbar=False,
    )
    ax.set_title(title)
    plt.tight_layout()
    return fig


def plot_precision_coverage(sweep_rows, chosen, target, title):
    import matplotlib.pyplot as plt

    t = [r["threshold"] for r in sweep_rows]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(t, [r["precision"] for r in sweep_rows], "o-", label="precision of diagnoses")
    ax.plot(t, [r["coverage"] for r in sweep_rows], "s-", label="coverage (share diagnosed)")
    ax.axhline(target, ls="--", c="grey", lw=1, label=f"target precision {target}")
    if chosen is not None:
        ax.axvline(chosen, ls=":", c="red", lw=1.5, label=f"chosen threshold {chosen}")
    ax.set_xlabel("confidence threshold")
    ax.set_ylim(0, 1.02)
    ax.set_title(title)
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig


def resolve(path_from_config):
    """Re-export so notebooks can write train_utils.resolve(...)."""
    return resolve_path(path_from_config)
