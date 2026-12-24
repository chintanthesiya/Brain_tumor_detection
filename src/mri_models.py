from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
CLASSIFIER_PATH = MODEL_DIR / "classifier.keras"
CLASS_NAMES_PATH = MODEL_DIR / "classifier_classes.json"
SEGMENTER_PATH = MODEL_DIR / "segmenter.keras"
CLASSIFIER_SIZE = (224, 224)
SEGMENTER_SIZE = (256, 256)


def _tensorflow():
    try:
        import tensorflow as tf
    except ImportError as error:
        raise RuntimeError(
            "TensorFlow is required for model inference. Install dependencies from requirements.txt."
        ) from error
    return tf


def load_classifier():
    if not CLASSIFIER_PATH.is_file() or not CLASS_NAMES_PATH.is_file():
        return None
    tf = _tensorflow()
    return tf.keras.models.load_model(CLASSIFIER_PATH, compile=False)


def load_segmenter():
    if not SEGMENTER_PATH.is_file():
        return None
    tf = _tensorflow()
    return tf.keras.models.load_model(SEGMENTER_PATH, compile=False)


def class_names() -> list[str]:
    if not CLASS_NAMES_PATH.is_file():
        raise FileNotFoundError(f"Class metadata not found: {CLASS_NAMES_PATH}")
    with CLASS_NAMES_PATH.open("r", encoding="utf-8") as file:
        names = json.load(file)
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) and name for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError(f"Invalid class metadata in {CLASS_NAMES_PATH}")
    return names


def prepare_classifier_image(image: Image.Image) -> np.ndarray:
    resized = image.convert("RGB").resize(CLASSIFIER_SIZE, Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32)


def predict_class(model, image: Image.Image) -> tuple[str, float, dict[str, float]]:
    names = class_names()
    probabilities = np.asarray(model.predict(prepare_classifier_image(image)[None, ...], verbose=0))[0]
    if probabilities.ndim != 1 or len(probabilities) != len(names):
        raise ValueError("Classifier output does not match the saved class metadata.")
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
        raise ValueError("Classifier returned invalid class scores.")
    total = float(probabilities.sum())
    if total <= 0:
        raise ValueError("Classifier returned scores with no positive total.")
    probabilities = probabilities / total
    order = np.argsort(probabilities)[::-1]
    score_map = {names[index]: float(probabilities[index]) for index in order}
    top_index = int(order[0])
    return names[top_index], float(probabilities[top_index]), score_map


def predict_mask(model, image: Image.Image, threshold: float = 0.5) -> np.ndarray:
    gray = image.convert("L").resize(SEGMENTER_SIZE, Image.Resampling.BILINEAR)
    values = np.asarray(gray, dtype=np.float32) / 255.0
    output = np.asarray(model.predict(values[None, ..., None], verbose=0))[0]
    if output.ndim == 3:
        output = output[..., 0]
    if output.shape != (SEGMENTER_SIZE[1], SEGMENTER_SIZE[0]):
        raise ValueError(f"Unexpected segmentation output shape: {output.shape}")
    if not np.all(np.isfinite(output)):
        raise ValueError("Segmenter returned non-finite values.")
    return output >= threshold


def compute_occlusion_map(model, image: Image.Image, grid_size: int = 7) -> np.ndarray:
    """Estimate score sensitivity by replacing image tiles with the image mean."""
    original = prepare_classifier_image(image)
    baseline = np.asarray(model.predict(original[None, ...], verbose=0))[0]
    target_index = int(np.argmax(baseline))
    tile_h = int(np.ceil(original.shape[0] / grid_size))
    tile_w = int(np.ceil(original.shape[1] / grid_size))
    variants = []
    locations = []
    fill_value = float(original.mean())

    for row in range(grid_size):
        for column in range(grid_size):
            y0, x0 = row * tile_h, column * tile_w
            y1, x1 = min(y0 + tile_h, original.shape[0]), min(x0 + tile_w, original.shape[1])
            changed = original.copy()
            changed[y0:y1, x0:x1] = fill_value
            variants.append(changed)
            locations.append((y0, y1, x0, x1))

    scores = np.asarray(model.predict(np.asarray(variants), verbose=0))[:, target_index]
    sensitivity = np.zeros(original.shape[:2], dtype=np.float32)
    for score, (y0, y1, x0, x1) in zip(scores, locations):
        sensitivity[y0:y1, x0:x1] = max(float(baseline[target_index] - score), 0.0)
    maximum = float(sensitivity.max())
    if maximum > 0:
        sensitivity /= maximum
    return sensitivity
