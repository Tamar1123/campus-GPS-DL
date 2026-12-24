import subprocess
import sys

import numpy as np
import pytest
from toy_models import toy_config

import predict_gps as module
from campus_gps import ROOT, runs
from campus_gps.dataset import load_photos
from campus_gps.predictor import Predictor


@pytest.fixture(params=["center", "toy_regression"])
def predictor(request, data_dir, tmp_path, monkeypatch):
    cfg = {"name": "c", "model": {"type": "center"}} if request.param == "center" else toy_config(epochs=3)
    folder, _ = runs.train(cfg, data_dir=data_dir, runs_dir=tmp_path)
    p = Predictor.load(folder / "model")
    monkeypatch.setattr(module, "_predictor", p)
    return p


def check(out):
    assert type(out) is np.ndarray and out.shape == (2,) and out.dtype == np.float32 and np.isfinite(out).all()
    assert 31.25 < out[0] < 31.27 and 34.79 < out[1] < 34.82


@pytest.mark.parametrize("shape", [(4096, 3072, 3), (3000, 4000, 3), (640, 480, 3), (1, 1, 3), (50, 2000, 3),
                                   (300, 200), (300, 200, 4)])
def test_output_format(predictor, shape):
    check(module.predict_gps(np.zeros(shape, np.uint8)))
    check(module.predict_gps(np.random.default_rng(0).integers(0, 256, shape, np.uint8)))


def test_float_image_equals_uint8(predictor):
    x = np.random.default_rng(0).integers(0, 256, (400, 300, 3), np.uint8)
    assert np.allclose(module.predict_gps(x), module.predict_gps(x / 255.0))


def test_input_is_not_changed(predictor):
    x = np.random.default_rng(0).integers(0, 256, (400, 300, 3), np.uint8)
    before = x.copy()
    module.predict_gps(x)
    assert (x == before).all()


def test_same_answer_as_evaluation(predictor, data_dir):
    photos = load_photos("val", data_dir)
    batch = predictor.locate(photos)
    single = np.stack([module.predict_gps(photos[i]) for i in range(len(photos))])
    assert np.abs(batch - single).max() < 1e-5


def test_invalid_model_output_falls_back_to_the_center(predictor):
    out = predictor.to_latlon([[np.nan, 0], [np.inf, 5]])
    assert np.allclose(out, predictor.to_latlon([predictor.fallback_xy] * 2))


@pytest.mark.skipif(not (ROOT / "weights/model.json").exists(), reason="no model chosen yet")
def test_works_from_another_folder_in_a_fresh_process(tmp_path):
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r}); import numpy as np; from predict_gps import predict_gps; "
            "o = predict_gps(np.zeros((800, 600, 3), np.uint8)); assert o.shape == (2,) and o.dtype == np.float32")
    subprocess.run([sys.executable, "-X", "utf8", "-c", code], cwd=tmp_path, check=True)
