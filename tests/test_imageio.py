import io

import numpy as np
from PIL import Image

from chess_solver.imageio import load_image


def test_load_image_applies_exif():
    img = Image.new("RGB", (40, 20), (10, 200, 30))  # W x H = 40 x 20
    exif = Image.Exif()
    exif[0x0112] = 6  # orientation: rotate 90 CW to display
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    out = load_image(buf.getvalue())
    assert out.shape == (40, 20, 3) and out.dtype == np.uint8


def test_load_image_rgb_order(tmp_path):
    path = tmp_path / "red.png"
    Image.new("RGB", (8, 8), (255, 0, 0)).save(path)
    out = load_image(path)
    assert tuple(out[4, 4]) == (255, 0, 0)


def test_load_image_from_file_object():
    buf = io.BytesIO()
    Image.new("RGBA", (5, 7), (0, 0, 255, 128)).save(buf, format="PNG")
    buf.seek(0)
    out = load_image(buf)
    assert out.shape == (7, 5, 3)
