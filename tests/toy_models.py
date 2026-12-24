"""Throwaway models that only test the infrastructure. They are NOT candidates for the project."""
import torch
import numpy as np
from torch import nn

from campus_gps import geo
from campus_gps.losses import location_loss
from campus_gps.models import LocationModel, register
from campus_gps.neural import NeuralModel
from campus_gps.preprocessing import Preprocessor, ShrinkAndPad, augmentation, make_preprocessor, preprocessor
from campus_gps.trainer import Trainer, apply_network, load_torch, prepare_all, save_torch


def small_net(outputs):
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 24, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, outputs))


@register("toy_regression")
class ToyRegression(NeuralModel):
    def build_network(self, pretrained):
        self.loss = location_loss(**self.config["model"]["loss"])
        return small_net(2)

    def compute_loss(self, output, target, index):
        return self.loss(output, target)


@register("toy_regions")
class ToyRegions(NeuralModel):
    """A different kind of model: choose the nearest training region, then answer its center."""

    def prepare(self, train):
        xy = torch.tensor(geo.scale(train.xy), dtype=torch.float32)
        self.centers = torch.stack([xy[xy[:, 0] < 1].mean(0), xy[xy[:, 0] >= 1].mean(0)])
        self.labels = torch.cdist(xy, self.centers).argmin(1)

    def build_network(self, pretrained):
        return small_net(len(self.centers))

    def compute_loss(self, output, target, index):
        return nn.functional.cross_entropy(output, self.labels.to(output.device)[index])

    def to_location(self, output):
        return self.centers.to(output.device)[output.argmax(1)]

    def extra_state(self):
        return {"centers": self.centers}

    def load_extra_state(self, state):
        self.centers = state["centers"]


@register("toy_two_networks")
class ToyTwoNetworks(LocationModel):
    """The README idea in small: one network chooses a region, then another finds the offset inside it."""

    def __init__(self, config):
        super().__init__(config)
        self.pre = make_preprocessor(config["input"])

    def fit(self, train, val, context):
        xy = torch.tensor(geo.scale(train.xy), dtype=torch.float32)
        self.centers = torch.stack([xy[xy[:, 0] < 1].mean(0), xy[xy[:, 0] >= 1].mean(0)])
        labels = torch.cdist(xy, self.centers).argmin(1)
        val_xy = torch.tensor(geo.scale(val.xy), dtype=torch.float32)
        val_labels = torch.cdist(val_xy, self.centers).argmin(1).numpy()

        def trainer(name):
            return Trainer(self.config["training"], self.config["seed"], context.run_dir / name,
                           self.config["augmentation"])
        self.regions, _ = trainer("regions").train(
            lambda pretrained: small_net(2), self.pre, train, labels, val,
            lambda out, y, i: nn.functional.cross_entropy(out, y), lambda out: out.argmax(1),
            lambda answer: np.mean(answer != val_labels), metric="val_wrong_regions")
        region = self._region(prepare_all(val, self.pre))  # the predicted region, as for a new photo
        self.offsets, _ = trainer("offsets").train(
            lambda pretrained: small_net(2), self.pre, train, xy - self.centers[labels], val,
            lambda out, y, i: nn.functional.mse_loss(out, y), lambda out: out,
            lambda z: context.val_error(geo.unscale(z + self.centers.numpy()[region])), metric="val_median_m")

    def _region(self, prepared):
        return apply_network(self.regions, prepared, self.pre, lambda out: out.argmax(1), 4).astype(int)

    def predict(self, images):
        prepared = prepare_all(images, self.pre)
        offset = apply_network(self.offsets, prepared, self.pre, lambda out: out, 4)
        return geo.unscale(self.centers.numpy()[self._region(prepared)] + offset)

    def save(self, folder):
        save_torch({"regions": self.regions.state_dict(), "offsets": self.offsets.state_dict(),
                    "centers": self.centers}, folder / "model.pt")

    def load(self, folder):
        s = load_torch(folder / "model.pt")
        self.regions, self.offsets, self.centers = small_net(2), small_net(2), s["centers"]
        self.regions.load_state_dict(s["regions"])
        self.offsets.load_state_dict(s["offsets"])


@preprocessor("toy_crop")
class ToyCrop(ShrinkAndPad):
    """Same network input, another method: cut the center square out first."""

    def prepare(self, image):
        h, w = image.shape[:2]
        s = min(h, w)
        return super().prepare(image[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2])


@preprocessor("toy_tiles")
class ToyTiles(Preprocessor):
    """A method whose result has another shape: the top and bottom half as two tiles."""

    def __init__(self, **size):
        self.one = ShrinkAndPad(**size)

    def prepare(self, image):
        h = max(1, image.shape[0] // 2)
        return np.stack([self.one.prepare(image[:h]), self.one.prepare(image[-h:])])

    def to_tensor(self, prepared):
        return torch.stack([self.one.to_tensor(p) for p in prepared])


@register("toy_tiles")
class ToyTilesModel(NeuralModel):
    def build_network(self, pretrained):
        return nn.Sequential(nn.Flatten(), nn.Linear(2 * 3 * 32 * 24, 32), nn.ReLU(), nn.Linear(32, 2))

    def compute_loss(self, output, target, index):
        return nn.functional.mse_loss(output, target)


CALLS = []


@augmentation("toy_brightness")
def toy_brightness(strength):
    def f(image, rng):
        CALLS.append(1)
        return (image * (1 - strength * rng.random())).astype("uint8")
    return f


def toy_config(kind="toy_regression", method="pad", epochs=30, **extra):
    model = {"type": kind}
    if kind == "toy_regression":
        model["loss"] = {"name": "huber", "delta_m": 5}
    return {"name": "toy", "seed": 1, "model": model,
            "input": {"method": method, "height": 32, "width": 24, "mean": [.5] * 3, "std": [.25] * 3, "multiple_of": 8},
            "training": {"optimizer": "Adam", "lr": 3e-3, "batch_size": 4, "epochs": epochs, "patience": epochs},
            **extra}
