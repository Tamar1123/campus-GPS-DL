"""Part 7: a trained model plus post-processing. Evaluation and predict_gps both use this class."""
import json
from pathlib import Path

import numpy as np

from . import geo
from .models import make_model


class Predictor:
    def __init__(self, model, fallback_xy, margin_m):
        self.model, self.margin_m = model, float(margin_m)
        self.fallback_xy = np.asarray(fallback_xy, dtype=np.float64)  # center of the training photos
        self.outline = geo.load_outline()

    def to_latlon(self, xy):
        """Model answer in meters -> final (N, 2) float32 [latitude, longitude]."""
        xy = np.array(xy, dtype=np.float64).reshape(-1, 2)
        xy[~np.isfinite(xy).all(1)] = self.fallback_xy
        xy = geo.clamp_to_area(xy, self.margin_m, self.outline)
        return geo.meters_to_degrees(xy).astype(np.float32)

    def locate(self, images):
        return self.to_latlon(self.model.predict(images))

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        info = {"config": self.model.config, "fallback_xy": self.fallback_xy.tolist(), "margin_m": self.margin_m}
        (folder / "model.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        self.model.save(folder)

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        info = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        model = make_model(info["config"])
        model.load(folder)
        return cls(model, info["fallback_xy"], info["margin_m"])
