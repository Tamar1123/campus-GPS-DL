from abc import ABC, abstractmethod

MODELS = {}


def register(name):
    """Class decorator: makes the model available as `model: {type: name}` in a config."""
    def add(cls):
        if name in MODELS:
            raise ValueError(f"two models are called '{name}'")
        MODELS[name], cls.type_name = cls, name
        return cls
    return add


class LocationModel(ABC):
    """What every model must offer. What happens inside is free.

    Neural networks should inherit from campus_gps.neural.NeuralModel, which already uses the shared Trainer.
    A model with several networks can call campus_gps.trainer.Trainer once per network.
    """

    def __init__(self, config):
        self.config = config  # the whole run config

    @abstractmethod
    def fit(self, train, val, context):
        """Learn from `train` (a Photos list: images, .xy in meters, .table).

        `val` is only for measuring. `context.val_error(xy)` gives the median error of validation predictions,
        and `context.run_dir` is the run folder.
        """

    @abstractmethod
    def predict(self, images):
        """`images`: a list-like of upright RGB uint8 arrays of any size -> (N, 2) array of [east, north] meters."""

    @abstractmethod
    def save(self, folder):
        """Write what was learned into `folder` (the config is saved for you)."""

    @abstractmethod
    def load(self, folder):
        """Restore what `save` wrote."""


def make_model(config):
    kind = config["model"]["type"]
    if kind not in MODELS:
        raise ValueError(f"unknown model type '{kind}'; available: {sorted(MODELS)}")
    return MODELS[kind](config)
