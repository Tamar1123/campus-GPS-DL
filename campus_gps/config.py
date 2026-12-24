"""Run settings: one YAML file per experiment."""
from pathlib import Path

import yaml

from .dataset import TRAINABLE

SECTIONS = {"name", "seed", "model", "data", "input", "training", "augmentation", "postprocessing"}


def check_config(cfg):
    if not isinstance(cfg, dict) or not cfg.get("name") or not (cfg.get("model") or {}).get("type"):
        raise ValueError("the config needs at least `name` and `model: {type: ...}`")
    if set(cfg) - SECTIONS:
        raise ValueError(f"unknown config section {sorted(set(cfg) - SECTIONS)}; allowed: {sorted(SECTIONS)}")
    if not all(c.isalnum() or c in "-_" for c in str(cfg["name"])):
        raise ValueError("the config name may only have letters, digits, - and _")
    out = {**cfg, "seed": int(cfg.get("seed", 0)), "augmentation": cfg.get("augmentation") or []}
    data = {"train_splits": ["train"], **(cfg.get("data") or {})}
    post = {"margin_m": 5.0, **(cfg.get("postprocessing") or {})}
    if set(data) != {"train_splits"} or set(post) != {"margin_m"}:
        raise ValueError("`data` only takes train_splits, and `postprocessing` only takes margin_m")
    if not data["train_splits"] or set(data["train_splits"]) - set(TRAINABLE):
        raise ValueError(f"train_splits may only use {TRAINABLE}; validation, test and passages are never trained on")
    if post["margin_m"] < 0:
        raise ValueError("margin_m cannot be negative")
    return {**out, "data": data, "postprocessing": post}


def load_config(path):
    return check_config(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
