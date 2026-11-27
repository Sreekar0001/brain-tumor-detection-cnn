"""Shared constants and image helpers."""
from pathlib import Path

import numpy as np
from PIL import Image

IMG_SIZE = 128
CLASSES = ["no_tumor", "tumor"]  # index 0 / 1
MODEL_PATH = Path("models/brain_tumor_cnn.keras")
METRICS_PATH = Path("models/metrics.json")


def load_image(source) -> np.ndarray:
    """Open an image path/file object, convert to RGB, resize. Returns float32 (H, W, 3) in 0-255."""
    img = Image.open(source).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    return np.asarray(img, dtype="float32")
