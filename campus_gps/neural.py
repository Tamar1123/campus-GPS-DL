"""Base class for a model with one neural network. The training itself is in trainer.py."""
from abc import abstractmethod
from pathlib import Path

import torch

from . import geo
from .models.base import LocationModel
from .preprocessing import make_preprocessor
from .trainer import Trainer, apply_network, load_torch, pick_device, prepare_all, save_torch


class NeuralModel(LocationModel):
    def __init__(self, config):
        super().__init__(config)
        self.preprocessor = make_preprocessor(config.get("input"))
        self.network = None

    # ---- what a new model writes ----
    @abstractmethod
    def build_network(self, pretrained):
        """Return the torch network. pretrained=True only when training starts; loading never downloads anything."""

    @abstractmethod
    def compute_loss(self, output, target, index):
        """output of the network, true locations in scaled meters (B, 2), row numbers in the training set -> scalar."""

    # ---- optional ----
    def to_location(self, output):
        """Network output -> (B, 2) scaled meters. Override if the output is not already a location."""
        return output

    def prepare(self, train):
        """Called once before training, e.g. to create region labels from train.xy."""

    def parameters(self, network):
        """What to train. Return parameter groups to give parts of the network different learning rates."""
        return [p for p in network.parameters() if p.requires_grad]

    def lr_factor(self, epoch, epochs):
        """Learning rate multiplier for this epoch (1, 2, ...). Override for a schedule."""
        return 1.0

    def extra_state(self):
        """Anything besides the weights that predict() needs (tensors, numbers, strings, lists, dicts)."""
        return {}

    def load_extra_state(self, state):
        pass

    # ---- shared ----
    def fit(self, train, val, context):
        trainer = Trainer(self.config.get("training"), self.config["seed"], context.run_dir,
                          self.config.get("augmentation") or [])
        self.prepare(train)
        self.network, self.best_epoch = trainer.train(
            self.build_network, self.preprocessor, train, torch.tensor(geo.scale(train.xy), dtype=torch.float32), val,
            self.compute_loss, self.to_location, lambda z: context.val_error(geo.unscale(z)),
            self.parameters, self.lr_factor, metric="val_median_m")

    def predict(self, images):
        batch_size = self.config["training"]["batch_size"]
        prepared = prepare_all(images, self.preprocessor)
        return geo.unscale(apply_network(self.network, prepared, self.preprocessor, self.to_location, batch_size))

    def save(self, folder):
        save_torch({"network": {k: v.cpu() for k, v in self.network.state_dict().items()},
                    "extra": self.extra_state()}, Path(folder) / "model.pt")

    def load(self, folder):
        saved = load_torch(Path(folder) / "model.pt")
        self.load_extra_state(saved["extra"])
        self.network = self.build_network(pretrained=False)
        self.network.load_state_dict(saved["network"])
        self.network.to(pick_device()).eval()
