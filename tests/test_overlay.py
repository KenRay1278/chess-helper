import numpy as np

from chess_solver import geometry as g
from chess_solver.overlay import draw_board_outline, draw_move_arrow

TLBR = np.array([[0, 0], [800, 0], [800, 800], [0, 800]], np.float32)


def _board():
    img = np.full((800, 800, 3), 128, np.uint8)
    H = g.plane_to_image_homography(g.orient_corners(TLBR, 0))
    return img, H


def _px(img, H, sq):
    x, y = g.square_center(H, sq).astype(int)
    return img[y, x]


def test_arrow_does_not_mutate_input():
    img, H = _board()
    before = img.copy()
    out = draw_move_arrow(img, H, "e2e4")
    np.testing.assert_array_equal(img, before)
    assert out.shape == img.shape and out is not img


def test_arrow_marks_both_squares():
    img, H = _board()
    out = draw_move_arrow(img, H, "e2e4")
    for sq in (12, 28):  # e2, e4
        assert not np.array_equal(_px(out, H, sq), _px(img, H, sq))
    np.testing.assert_array_equal(_px(out, H, 56), _px(img, H, 56))  # a8 untouched


def test_board_outline_changes_pixels_and_keeps_input():
    img, _ = _board()
    before = img.copy()
    out = draw_board_outline(img, g.orient_corners(TLBR, 0))
    np.testing.assert_array_equal(img, before)
    assert (out != img).any()
