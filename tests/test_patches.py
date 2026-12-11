import cv2
import numpy as np
import pytest

from chess_solver import geometry as g
from chess_solver.patches import extract_patches

# 800x800 image, board fills it, White at the bottom: TL, TR, BR, BL
TLBR = np.array([[0, 0], [800, 0], [800, 800], [0, 800]], np.float32)


def _board_image() -> np.ndarray:
    """Checkerboard with a distinct grey level per square, so patches differ."""
    img = np.zeros((800, 800, 3), np.uint8)
    for r in range(8):
        for c in range(8):
            img[r * 100:(r + 1) * 100, c * 100:(c + 1) * 100] = 40 + 3 * (r * 8 + c)
    return img


def test_shape_dtype():
    p = extract_patches(_board_image(), g.orient_corners(TLBR, 0))
    assert p.shape == (64, 128, 64, 3) and p.dtype == np.uint8


def test_square_content_at_bottom():
    img = np.zeros((800, 800, 3), np.uint8)
    corners = g.orient_corners(TLBR, 0)
    H = g.plane_to_image_homography(corners)
    e4 = 28
    cv2.fillPoly(img, [g.square_polygon(H, e4).round().astype(np.int32)], (255, 0, 0))
    p = extract_patches(img, corners)
    red = (p[..., 0] > 200) & (p[..., 1] < 50)
    lower, upper = red[e4, 64:].sum(), red[e4, :64].sum()
    assert lower > 10 * max(upper, 1)
    assert red[0].sum() == 0  # a1 sees no red


@pytest.mark.parametrize("k", [1, 2, 3])
def test_orientation_permutation(k):
    img = _board_image()
    p0 = extract_patches(img, g.orient_corners(TLBR, 0))
    pk = extract_patches(img, g.orient_corners(TLBR, k))
    assert np.array_equal(pk, p0[g.rotate_labels(np.arange(64), k)])


def test_board_at_image_edge():
    p = extract_patches(_board_image(), g.orient_corners(TLBR, 0), height_factor=2.0)
    assert p.shape == (64, 128, 64, 3)
    assert p[56, :10].max() == 0  # a8's context above the image is black padding


def test_custom_size():
    p = extract_patches(_board_image(), g.orient_corners(TLBR, 0), width=32, height=48, height_factor=0.5)
    assert p.shape == (64, 48, 32, 3)
