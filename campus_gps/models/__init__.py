"""Part 5: the model interface. Import a new model file at the bottom and it can be used in configs."""
from .base import MODELS, LocationModel, make_model, register

__all__ = ["MODELS", "LocationModel", "make_model", "register"]

from . import center  # noqa: E402,F401
