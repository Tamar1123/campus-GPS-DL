"""Part 4: photo -> model input. The same code runs in training, evaluation and predict_gps."""
from abc import ABC, abstractmethod

import numpy as np
import torch
from PIL import Image

from .images import COPY_LONG_SIDE, shrink_long_side

PREPROCESSORS = {}
AUGMENTATIONS = {}


def _add_to(registry, name):
    def add(item):
        if name in registry:
            raise ValueError(f"the name '{name}' is already used")
        registry[name] = item
        return item
    return add


# ---------- preprocessing methods ----------

class Preprocessor(ABC):
    """One way to turn a photo into network input. The config names it: `input: {method: pad, ...}`.

    To add a method, inherit from this class and decorate it with @preprocessor("name").
    The other values of the `input` section are passed to its __init__.
    """

    @abstractmethod
    def prepare(self, image):
        """Upright RGB uint8 photo of any size -> uint8 array. No randomness: the result is kept in memory."""

    @abstractmethod
    def to_tensor(self, prepared):
        """What `prepare` returned (after augmentation, in training) -> float tensor for the network."""


def preprocessor(name):
    return _add_to(PREPROCESSORS, name)


def make_preprocessor(settings):
    if not settings:
        raise ValueError("a neural model needs an `input` section (method, height, width, mean, std, ...)")
    settings = dict(settings)
    name = settings.pop("method", "pad")
    if name not in PREPROCESSORS:
        raise ValueError(f"unknown input method '{name}'; available: {sorted(PREPROCESSORS)}")
    return PREPROCESSORS[name](**settings)


@preprocessor("pad")
class ShrinkAndPad(Preprocessor):
    """Whole photo in its original proportions. Bars appear only if the photo's shape does not match the input."""

    def __init__(self, height, width, mean, std, multiple_of=1):
        self.height, self.width = height, width
        self.mean, self.std = np.float32(mean), np.float32(std)  # RGB, on a 0-1 scale
        if self.mean.shape != (3,) or self.std.shape != (3,) or self.std.min() <= 0:
            raise ValueError("input mean and std need 3 values each, and std must be positive")
        if min(height, width) <= 0 or height % multiple_of or width % multiple_of:
            raise ValueError(f"input size {height}x{width} does not divide by {multiple_of}")
        if max(height, width) > COPY_LONG_SIDE:
            raise ValueError(f"input is larger than the {COPY_LONG_SIDE} px training copies")

    def prepare(self, image):
        im = shrink_long_side(Image.fromarray(image))  # full-size photos take the same first step as the copies
        k = min(self.width / im.width, self.height / im.height)
        size = (min(self.width, max(1, round(im.width * k))), min(self.height, max(1, round(im.height * k))))
        if size != im.size:
            im = im.resize(size, Image.Resampling.LANCZOS)
        if size == (self.width, self.height):
            return np.asarray(im)
        canvas = Image.new("RGB", (self.width, self.height), tuple(round(255 * float(m)) for m in self.mean))
        canvas.paste(im, ((self.width - size[0]) // 2, (self.height - size[1]) // 2))
        return np.asarray(canvas)

    def to_tensor(self, prepared):
        x = (prepared.astype(np.float32) / 255 - self.mean) / self.std
        return torch.from_numpy(x.transpose(2, 0, 1))


# ---------- augmentation: training only, off by default ----------
# Nothing is registered yet: which ones we use is an open decision.
# To add one, write a factory that returns f(prepared, rng) -> prepared (uint8, same shape), and decorate it:
#     @augmentation("name")
#     def make(strength): ...
# Then list it in the config:  augmentation: [{name: name, strength: 0.2}]
# Never add a horizontal flip: a mirrored photo shows a place that does not exist.

def augmentation(name):
    return _add_to(AUGMENTATIONS, name)


def make_augmentations(items):
    out = []
    for item in items or []:
        item = dict(item)
        name = item.pop("name")
        if name not in AUGMENTATIONS:
            raise ValueError(f"unknown augmentation '{name}'; available: {sorted(AUGMENTATIONS) or 'none yet'}")
        out.append(AUGMENTATIONS[name](**item))
    return out
