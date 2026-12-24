"""Part 6: one folder per training run, and one table that compares them."""
import hashlib
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml

from . import DATA_DIR, ROOT, RUNS_DIR, geo
from .config import check_config
from .dataset import load_photos
from .evaluation import evaluate
from .models import make_model
from .predictor import Predictor


@dataclass
class FitContext:
    run_dir: Path
    val_error: Callable  # predicted (N, 2) meters for the validation photos -> median error in meters


def _new_folder(name, runs_dir):
    stamp = datetime.now().strftime("%m%d_%H%M")
    for n in range(1, 100):
        folder = Path(runs_dir) / (f"{stamp}_{name}" + (f"_{n}" if n > 1 else ""))
        try:
            folder.mkdir(parents=True)
            return folder
        except FileExistsError:
            continue
    raise RuntimeError("too many runs with the same name in one minute")


def _git_commit():
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty"], capture_output=True, text=True)
        return r.stdout.strip()
    except OSError:
        return ""


def _fingerprint(photos):
    """Changes whenever the photos or their labels change."""
    text = photos.table[["image_name", "latitude", "longitude"]].to_csv(index=False)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def train(config, tiny=0, resume=None, data_dir=DATA_DIR, runs_dir=RUNS_DIR):
    """Train one model and save everything about the run. Returns (run folder, metrics).

    tiny=N: the bug check. Train on N photos without augmentation and measure on the same N.
    """
    if resume:
        folder = Path(resume)
        if (folder / "metrics.json").exists():
            raise ValueError(f"{folder.name} already finished")
        saved = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
        config, tiny = check_config(saved["config"]), saved["tiny"]
    else:
        config = check_config(config)
    train_set, val = load_photos(config["data"]["train_splits"], data_dir), load_photos("val", data_dir)
    if tiny:
        train_set = val = train_set.spread_subset(tiny)
        config = {**config, "augmentation": []}
    if not len(train_set) or not len(val):
        raise ValueError("no training or validation photos")
    info = {"config": config, "tiny": tiny, "train_photos": len(train_set), "val_photos": len(val),
            "train_fingerprint": _fingerprint(train_set), "val_fingerprint": _fingerprint(val), "code": _git_commit()}
    if resume:
        if any(saved[k] != info[k] for k in ("train_fingerprint", "val_fingerprint")):
            raise ValueError("the data changed since this run started, so it cannot be resumed")
    model = make_model(config)
    if not resume:
        folder = _new_folder(config["name"] + ("_tiny" if tiny else ""), runs_dir)
        (folder / "config.yaml").write_text(yaml.safe_dump(info, sort_keys=False), encoding="utf-8")

    predictor = Predictor(model, train_set.xy.mean(0), config["postprocessing"]["margin_m"])
    model.fit(train_set, val, FitContext(
        folder, lambda xy: np.median(geo.haversine_m(val.latlon, predictor.to_latlon(xy)))))
    predictor.save(folder / "model")
    metrics = evaluate(predictor, val, folder, "val")
    for f in folder.rglob("last.pt"):  # only needed to resume an unfinished run
        f.unlink()
    return folder, metrics


def compare(runs_dir=RUNS_DIR):
    """All finished runs in one table (runs.csv), best first. Tiny bug-check runs are left out."""
    rows = []
    for f in sorted(Path(runs_dir).glob("*/metrics.json")):
        info = yaml.safe_load((f.parent / "config.yaml").read_text(encoding="utf-8"))
        if info["tiny"]:
            continue
        m, c = json.loads(f.read_text(encoding="utf-8")), info["config"]
        rows.append({"run": f.parent.name, "model": c["model"]["type"], "train_photos": info["train_photos"],
                     **{k: v for k, v in m["overall"].items() if k != "photos"},
                     **{f"{k}_median_m": v["median_m"] for k, v in m["condition"].items()},
                     "settings": json.dumps({k: c[k] for k in ("model", "input", "training", "augmentation", "data")
                                             if c.get(k)}),
                     "seed": c["seed"], "train_data": info["train_fingerprint"], "val_data": info["val_fingerprint"],
                     "code": info["code"]})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).sort_values("median_m")
    df.to_csv(Path(runs_dir) / "runs.csv", index=False, encoding="utf-8")
    return df
