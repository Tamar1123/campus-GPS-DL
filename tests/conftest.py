"""Synthetic photos with real EXIF, so the tests need no campus photos."""
import numpy as np
import pytest
from PIL import Image

from campus_gps import dataset, geo

SESSIONS = {  # id: (split, east, north, hour, model, orientation)
    "0101_PH1_ST_01": ("train", 20, 0, 10, "24095PCADG", 1),
    "0102_PH2_ST_02": ("train", 200, 5, 18, "iPhone 11", 6),
    "0103_PH1_FW_03": ("val", 100, 0, 11, "24095PCADG", 1),
    "0104_PH2_FW_04": ("test", 60, 0, 12, "iPhone 11", 6),
    "0105_PH1_PSG_05": ("passage", 60, 20, 12, "24095PCADG", 1),
}


def dms(x):
    return (int(x), int(x * 60 % 60), round(x * 3600 % 60, 6))


def write_photo(path, east, north, hour=10, model="24095PCADG", orientation=1, gps=True, seed=0, size=(1200, 1600)):
    """An upright photo of `size`: red on top, a brightness that depends on east. Stored turned if orientation=6."""
    w, h = size
    a = np.full((h, w, 3), int(np.clip(east, 0, 255)), np.uint8)
    a[:, :, 2] = (np.linspace(0, 200, w) + 7 * seed).astype(np.uint8)
    a[: h // 8] = (255, 0, 0)
    im = Image.fromarray(a)
    if orientation == 6:
        im = im.rotate(90, expand=True)  # the phone asks to turn it 90 degrees clockwise for display
    lat, lon = geo.meters_to_degrees([[east, north]])[0]
    ex = Image.Exif()
    ex[272], ex[274] = model, orientation
    ex.get_ifd(0x8769)[36867] = f"2026:12:20 {hour:02d}:00:{seed % 60:02d}"
    if gps:
        ex.get_ifd(0x8825).update({1: "N", 2: dms(lat), 3: "E", 4: dms(lon), 27: b"ASCII\0\0\0gps", 16: "M", 17: 358.0})
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, exif=ex, quality=95)


@pytest.fixture(scope="session")
def raw(tmp_path_factory):
    root = tmp_path_factory.mktemp("raw")
    lines = ["session_id,split,notes"]
    for sid, (split, e, n, hour, model, orient) in SESSIONS.items():
        lines.append(f"{sid},{split},")
        for k in range(6):
            write_photo(root / sid / f"IMG_{k}.JPG", e + 3 * k, n, hour, model, orient, seed=k)
    (root / "sessions.csv").write_text("\n".join(lines), encoding="utf-8")
    return root


@pytest.fixture(scope="session")
def data_dir(raw, tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    dataset.build([raw], sessions_csv=raw / "sessions.csv", data_dir=out, official=True)
    return out
