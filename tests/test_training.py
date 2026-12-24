import json
import pickle

import numpy as np
import pandas as pd
import pytest
import torch
import toy_models
from toy_models import toy_config

from campus_gps import evaluation, runs, trainer
from campus_gps.dataset import load_photos
from campus_gps.losses import location_loss
from campus_gps.predictor import Predictor
from campus_gps.preprocessing import make_preprocessor


def test_center_run_saves_everything(data_dir, tmp_path):
    folder, m = runs.train({"name": "center", "model": {"type": "center"}}, data_dir=data_dir, runs_dir=tmp_path)
    for f in ("config.yaml", "metrics.json", "predictions.csv", "map.png", "worst.jpg", "model/model.json"):
        assert (folder / f).exists(), f
    assert m["overall"] == m["center_baseline"]
    assert len(runs.compare(tmp_path)) == 1 and (tmp_path / "runs.csv").exists()


@pytest.mark.parametrize("kind, method, limit_m", [
    ("toy_regression", "pad", 6), ("toy_regions", "pad", 12), ("toy_two_networks", "pad", 12),
    ("toy_regression", "toy_crop", 6), ("toy_tiles", "toy_tiles", 6)])
def test_neural_models_learn_and_reload(kind, method, limit_m, data_dir, tmp_path):
    folder, m = runs.train(toy_config(kind, method, epochs=150), tiny=10, data_dir=data_dir, runs_dir=tmp_path)
    assert m["overall"]["median_m"] < limit_m < m["center_baseline"]["median_m"]
    photos = load_photos("train", data_dir).spread_subset(10)
    again = Predictor.load(folder / "model").locate(photos)
    saved = pd.read_csv(folder / "predictions.csv")[["pred_latitude", "pred_longitude"]].to_numpy(np.float32)
    assert np.abs(again - saved).max() < 1e-5
    assert runs.compare(tmp_path).empty  # tiny runs never enter the comparison


def test_best_epoch_is_the_saved_one(data_dir, tmp_path):
    folder, m = runs.train(toy_config(epochs=8), data_dir=data_dir, runs_dir=tmp_path)
    h = pd.read_csv(folder / "history.csv")
    assert len(h) == 8 and abs(h.val_median_m.min() - m["overall"]["median_m"]) < 0.02


def test_early_stopping(data_dir, tmp_path):
    cfg = toy_config(epochs=20)
    cfg["training"].update(patience=2, lr=0.0)  # nothing can improve
    folder, _ = runs.train(cfg, data_dir=data_dir, runs_dir=tmp_path)
    assert len(pd.read_csv(folder / "history.csv")) == 3


@pytest.mark.parametrize("kind, crash_at", [("toy_regression", 3), ("toy_two_networks", 3), ("toy_two_networks", 8)])
def test_resume_equals_uninterrupted(kind, crash_at, data_dir, tmp_path, monkeypatch):
    cfg = toy_config(kind, epochs=6, augmentation=[{"name": "toy_brightness", "strength": 0.5}])
    full, _ = runs.train(cfg, data_dir=data_dir, runs_dir=tmp_path / "a")
    real, calls = trainer.save_torch, []

    def crash(obj, path):
        real(obj, path)
        calls.append(1)
        if len(calls) == crash_at:
            raise KeyboardInterrupt
    monkeypatch.setattr(trainer, "save_torch", crash)
    with pytest.raises(KeyboardInterrupt):
        runs.train(cfg, data_dir=data_dir, runs_dir=tmp_path / "b")
    monkeypatch.setattr(trainer, "save_torch", real)
    cut = next((tmp_path / "b").iterdir())
    runs.train(None, resume=cut, data_dir=data_dir)
    names = sorted(p.relative_to(full) for p in full.rglob("history.csv"))
    assert len(names) == (2 if kind == "toy_two_networks" else 1)
    for name in names:
        a, b = pd.read_csv(full / name), pd.read_csv(cut / name)
        assert len(b) == 6 and np.allclose(a, b, rtol=1e-5)
    assert not list(cut.rglob("last.pt"))
    with pytest.raises(ValueError, match="already finished"):
        runs.train(None, resume=cut, data_dir=data_dir)


def test_augmentation_is_off_by_default_and_only_in_training(data_dir, tmp_path):
    toy_models.CALLS.clear()
    runs.train(toy_config(epochs=1), data_dir=data_dir, runs_dir=tmp_path)
    assert not toy_models.CALLS
    aug = [{"name": "toy_brightness", "strength": 0.5}]
    runs.train(toy_config(epochs=2, augmentation=aug), data_dir=data_dir, runs_dir=tmp_path)
    assert len(toy_models.CALLS) == 2 * 12  # 2 epochs x 12 training photos, none for validation
    with pytest.raises(ValueError, match="unknown augmentation"):
        runs.train(toy_config(augmentation=[{"name": "flip"}]), data_dir=data_dir, runs_dir=tmp_path)


def test_loading_with_worker_processes(data_dir, tmp_path):
    cfg = toy_config(epochs=2)
    a, _ = runs.train(cfg, data_dir=data_dir, runs_dir=tmp_path)
    cfg["training"]["workers"] = 2
    b, _ = runs.train(cfg, data_dir=data_dir, runs_dir=tmp_path)
    assert np.allclose(pd.read_csv(a / "history.csv"), pd.read_csv(b / "history.csv"), rtol=1e-5)


def test_dataset_with_augmentation_can_be_sent_to_workers(data_dir):
    photos, pre = load_photos("val", data_dir), make_preprocessor(toy_config()["input"])
    data = trainer._TrainSet(photos, torch.zeros(len(photos), 2), pre, [{"name": "toy_brightness", "strength": 0.5}], 0)
    x = data[0][0]
    assert torch.equal(pickle.loads(pickle.dumps(data))[0][0], x)


def test_frozen_batchnorm_does_not_change():
    net = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    net[0].requires_grad_(False)
    trainer._train_mode(net)
    net(torch.randn(8, 2) + 5)
    assert (net[0].running_mean == 0).all() and (net[2].running_mean != 0).any()


def test_losses():
    p, t = torch.tensor([[0.03, 0.04]]), torch.zeros(1, 2)  # 5 m off
    assert abs(location_loss("l1")(p, t).item() - 0.05) < 1e-5
    assert abs(location_loss("mse")(p, t).item() - 0.0025) < 1e-6
    assert abs(location_loss("huber", 2)(p, t).item() - 0.02 * (0.05 - 0.01)) < 1e-6
    with pytest.raises(ValueError):
        location_loss("huber")


def test_test_log(tmp_path):
    log = tmp_path / "log.csv"
    assert evaluation.record_test_use("A", "run1", log) == []
    assert [r["run"] for r in evaluation.record_test_use("B", "run2", log)] == ["run1"]
    assert len(pd.read_csv(log)) == 2


def test_metrics():
    m = evaluation.summarize([1, 6, 15, 100])
    assert (m["median_m"], m["mean_m"], m["within_5m_pct"], m["within_20m_pct"]) == (10.5, 30.5, 25.0, 75.0)
    json.dumps(m)
