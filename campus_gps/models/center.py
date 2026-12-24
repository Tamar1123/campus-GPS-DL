"""The simplest model: always answer the center of the training photos. The score every real model must beat."""
import json
from pathlib import Path

import numpy as np

from .base import LocationModel, register


@register("center")
class CenterModel(LocationModel):
    def fit(self, train, val, context):
        self.center = train.xy.mean(0)

    def predict(self, images):
        return np.tile(self.center, (len(images), 1))

    def save(self, folder):
        (Path(folder) / "center.json").write_text(json.dumps(self.center.tolist()), encoding="utf-8")

    def load(self, folder):
        self.center = np.array(json.loads((Path(folder) / "center.json").read_text(encoding="utf-8")))
