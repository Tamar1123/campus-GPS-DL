"""Image steps shared by the dataset builder, training and predict_gps."""
import numpy as np
from PIL import Image, ImageOps

COPY_LONG_SIDE = 1024


def shrink_long_side(im, long_side=COPY_LONG_SIDE):
    """Shrink smoothly, keeping proportions. Smaller images are left as they are."""
    k = long_side / max(im.size)
    if k >= 1:
        return im
    size = tuple(max(1, round(s * k)) for s in im.size)
    return im.resize(size, Image.Resampling.LANCZOS)


def upright_rgb(im):
    """Apply the phone's 'rotate me' note and force RGB."""
    return ImageOps.exif_transpose(im).convert("RGB")


def read_rgb(path):
    """Upright RGB uint8 array (H, W, 3)."""
    with Image.open(path) as im:
        return np.asarray(upright_rgb(im))
