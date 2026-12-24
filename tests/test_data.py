import numpy as np
import pandas as pd
import pytest
from conftest import write_photo
from PIL import Image

from campus_gps import dataset, geo
from campus_gps.config import check_config


def test_degrees_meters_round_trip_under_1_cm():
    xy = np.random.default_rng(0).uniform([-20, -60], [300, 40], (500, 2))
    back = geo.degrees_to_meters(geo.meters_to_degrees(xy))
    assert np.abs(back - xy).max() < 1e-6
    d = geo.haversine_m(geo.meters_to_degrees(xy[:-1]), geo.meters_to_degrees(xy[1:]))
    assert np.abs(d - np.linalg.norm(np.diff(xy, axis=0), axis=1)).max() < 0.01


def test_known_station_and_axis_order():
    # L1 as written in the project notes
    assert np.allclose(geo.meters_to_degrees([[217, 20]])[0], [31.262147, 34.804753], atol=2e-6)


def test_clamp():
    c = geo.clamp_to_area([[100, 0], [100, 28], [100, 60], [320, 0], [100, -80]], 5)
    assert np.allclose(c, [[100, 0], [100, 28], [100, 29], [279, 0], [100, -29]])


def test_build(raw, data_dir):
    df = pd.read_csv(data_dir / "metadata.csv")
    assert len(df) == 30 and df.image_name.is_unique
    a = df[df.image_name == "0102_PH2_ST_02_IMG_1.jpg"].iloc[0]
    assert (a.split, a.phone, a.condition, a.session_type, a.zone) == ("train", "PH2", "night", "ST", "East")
    assert abs(a.east_m - 203) < 0.01 and abs(a.north_m - 5) < 0.01
    assert a.heading == 3.0  # magnetic 358 + 5
    gt = pd.read_csv(data_dir / "dataset_root/gt.csv")
    assert list(gt.columns) == ["image_name", "Latitude", "Longitude"]
    files = sorted(p.name for p in (data_dir / "dataset_root/images").iterdir())
    assert files == sorted(gt.image_name) and not any("PSG" in f for f in files)
    original = raw / "0102_PH2_ST_02/IMG_1.JPG"
    assert (data_dir / "dataset_root/images/0102_PH2_ST_02_IMG_1.jpg").read_bytes() == original.read_bytes()


def test_copies_are_upright(data_dir):
    for name in ("0101_PH1_ST_01_IMG_0.jpg", "0102_PH2_ST_02_IMG_0.jpg"):
        with Image.open(data_dir / "images_1024" / name) as im:
            assert im.size == (768, 1024) and not im.getexif()
            r, g, b = im.getpixel((300, 20))
            assert r > 200 and g < 60  # the red strip is on top


def _bad_build(tmp_path, sessions):
    (tmp_path / "sessions.csv").write_text("session_id,split,notes\n" + sessions, encoding="utf-8")
    dataset.build([tmp_path], sessions_csv=tmp_path / "sessions.csv", data_dir=tmp_path / "out")


def test_build_stops_on_problems(tmp_path):
    write_photo(tmp_path / "0101_PH1_ST_01/a.jpg", 20, 0, gps=False)
    with pytest.raises(ValueError, match="no GPS"):
        _bad_build(tmp_path, "0101_PH1_ST_01,train,\n")
    assert not (tmp_path / "out/metadata.csv").exists()
    with pytest.raises(FileNotFoundError, match="0109_PH1_ST_09"):
        _bad_build(tmp_path, "0109_PH1_ST_09,train,\n")
    with pytest.raises(ValueError, match="unknown split"):
        _bad_build(tmp_path, "0101_PH1_ST_01,training,\n")
    with pytest.raises(ValueError, match="twice"):
        _bad_build(tmp_path, "0101_PH1_ST_01,train,\n0101_PH1_ST_01,val,\n")


def test_missing_optional_session_is_skipped(tmp_path, capsys):
    write_photo(tmp_path / "0101_PH1_ST_01/a.jpg", 20, 0)
    write_photo(tmp_path / "0102_PH1_ST_02/a.jpg", 20, 0)
    _bad_build(tmp_path, "0101_PH1_ST_01,train,\n0101_PH1_FW_07_opt,train_optional,\n")
    assert len(pd.read_csv(tmp_path / "out/metadata.csv")) == 1
    out = capsys.readouterr().out
    assert "0101_PH1_FW_07_opt was skipped" in out and "0102_PH1_ST_02 is not in sessions.csv" in out


def test_test_set_is_locked(data_dir):
    with pytest.raises(dataset.TestSetLocked):
        dataset.load_photos("test", data_dir)
    with pytest.raises(dataset.TestSetLocked):
        dataset.load_photos(["val", "test"], data_dir)
    assert len(dataset.load_photos("test", data_dir, final_test=True)) == 6


@pytest.mark.parametrize("split", ["val", "test", "passage"])
def test_config_refuses_to_train_on(split):
    with pytest.raises(ValueError, match="never trained on"):
        check_config({"name": "x", "model": {"type": "center"}, "data": {"train_splits": ["train", split]}})


def test_config_typos_stop():
    with pytest.raises(ValueError, match="unknown config section"):
        check_config({"name": "x", "model": {"type": "center"}, "trainning": {}})
