"""Part 9: the function the course staff call.

    from predict_gps import predict_gps
    predict_gps(image)  ->  np.array([latitude, longitude], dtype=np.float32)
"""
import sys
from pathlib import Path

import numpy as np

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from campus_gps import WEIGHTS_DIR  # noqa: E402
from campus_gps.predictor import Predictor  # noqa: E402

_predictor = None  # loaded on the first call, then kept in memory


def _as_rgb(image):
    """The expected input passes through unchanged; gray, RGBA and float images are converted."""
    image = np.asarray(image)
    if image.ndim == 2:
        image = image[:, :, None]
    if image.ndim != 3 or image.shape[2] not in (1, 3, 4) or 0 in image.shape:
        raise ValueError(f"expected an image of shape (H, W, 3), got {image.shape}")
    image = np.repeat(image, 3, axis=2) if image.shape[2] == 1 else image[:, :, :3]
    if image.dtype != np.uint8:
        x = np.nan_to_num(image.astype(np.float64))
        if np.issubdtype(image.dtype, np.floating) and x.max() <= 1:
            x = x * 255
        image = np.clip(np.round(x), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def predict_gps(image: np.ndarray) -> np.ndarray:
    """Predict GPS latitude and longitude from a single RGB image."""
    global _predictor
    if _predictor is None:
        _predictor = Predictor.load(WEIGHTS_DIR)
    return _predictor.locate([_as_rgb(image)])[0]
