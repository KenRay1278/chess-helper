"""Square patches cut from the original photo, with upward context for tall pieces.

Crop rule (Wölflein & Arandjelović 2021: pieces extend upward in the image): for each square's image polygon,
x-range = polygon x-range padded by 10% of its width on each side; bottom = polygon max y;
top = polygon min y - height_factor * polygon width. Outside the image is black. Resized with INTER_AREA.
"""
import cv2
import numpy as np

from chess_solver import geometry


def extract_patches(image: np.ndarray, corners: np.ndarray, width: int = 64, height: int = 128,
                    height_factor: float = 1.0) -> np.ndarray:
    """RGB image (H, W, 3) + oriented corners (a1, h1, h8, a8) -> (64, height, width, 3) uint8, row s = square s."""
    H = geometry.plane_to_image_homography(corners)
    boxes = []
    for s in range(64):
        poly = geometry.square_polygon(H, s)
        (x_min, y_min), (x_max, y_max) = poly.min(0), poly.max(0)
        w = x_max - x_min
        # round (not floor/ceil) so tiny float noise between equivalent homographies can't shift a box by 1 px
        boxes.append(np.round([x_min - 0.1 * w, y_min - height_factor * w, x_max + 0.1 * w, y_max]).astype(int))
    boxes = np.array(boxes)
    ih, iw = image.shape[:2]
    pad = max(0, -boxes[:, :2].min(), boxes[:, 2].max() - iw, boxes[:, 3].max() - ih)
    padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0) if pad else image
    out = np.empty((64, height, width, 3), np.uint8)
    for s, (x0, y0, x1, y1) in enumerate(boxes + pad):
        crop = padded[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
        out[s] = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
    return out
