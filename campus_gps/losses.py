"""Losses for models that output a location. The choice is a config setting; there is no default.

All of them look at the distance r between the predicted and the true location, so the direction never matters.
"""
import torch

from .geo import SCALE_M


def location_loss(name, delta_m=None):
    """name: mse (r^2), l1 (r) or huber (r^2 for small errors, r above delta_m meters)."""
    if (name == "huber") != (delta_m is not None):
        raise ValueError("delta_m is needed for huber, and only for huber")

    def distance(pred, target):
        return torch.sqrt(((pred - target) ** 2).sum(1) + 1e-12)

    if name == "mse":
        return lambda p, t: ((p - t) ** 2).sum(1).mean()
    if name == "l1":
        return lambda p, t: distance(p, t).mean()
    if name == "huber":
        delta = float(delta_m) / SCALE_M
        return lambda p, t: torch.nn.functional.huber_loss(
            distance(p, t), torch.zeros(len(p), device=p.device), delta=delta)
    raise ValueError(f"unknown loss '{name}'; choose mse, l1 or huber")
