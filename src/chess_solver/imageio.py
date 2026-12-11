"""Image loading: everything enters the pipeline as an upright RGB uint8 array."""
import io
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps


def load_image(src: str | Path | bytes | BinaryIO) -> np.ndarray:
    """Path, raw bytes or file object -> RGB uint8 (H, W, 3) with EXIF orientation applied."""
    if isinstance(src, (bytes, bytearray)):
        src = io.BytesIO(src)
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im)  # phone portraits are stored sideways with an EXIF flag
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
