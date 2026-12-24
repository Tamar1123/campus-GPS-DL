import numpy as np
import pytest

from campus_gps.images import shrink_long_side
from campus_gps.preprocessing import make_preprocessor
from PIL import Image


def spec(h, w, m=1):
    return make_preprocessor({"height": h, "width": w, "mean": [.5] * 3, "std": [.25] * 3, "multiple_of": m})


@pytest.mark.parametrize("photo, target, bars", [
    ((1024, 768), (448, 336), (0, 0)),    # same proportions: no bars
    ((4096, 3072), (448, 336), (0, 0)),
    ((1024, 768), (448, 448), (0, 56)),   # square network: bars left and right
    ((768, 1024), (448, 336), (98, 0)),   # horizontal photo: bars on top and bottom
])
def test_padding(photo, target, bars):
    out = spec(*target).prepare(np.full((*photo, 3), 255, np.uint8))
    assert out.shape == (*target, 3)
    rows, cols = np.where((out == 255).all(2))
    assert (rows.min(), cols.min()) == bars
    assert (target[0] - 1 - rows.max(), target[1] - 1 - cols.max()) == bars


def test_bad_sizes_stop():
    with pytest.raises(ValueError, match="divide"):
        spec(448, 340, 14)
    with pytest.raises(ValueError, match="larger"):
        spec(2048, 1536)


def test_original_and_copy_give_the_same_input():
    rng = np.random.default_rng(0)
    big = np.asarray(Image.fromarray(rng.integers(0, 255, (64, 48, 3), np.uint8)).resize((1536, 2048)))
    copy = np.asarray(shrink_long_side(Image.fromarray(big)))
    assert (spec(448, 336).prepare(big) == spec(448, 336).prepare(copy)).all()


def test_normalization():
    x = spec(4, 2).to_tensor(np.full((4, 2, 3), 255, np.uint8))
    assert tuple(x.shape) == (3, 4, 2) and np.allclose(x.numpy(), 2.0)


def test_unknown_method_stops():
    with pytest.raises(ValueError, match="unknown input method"):
        make_preprocessor({"method": "magic", "height": 4, "width": 4})
