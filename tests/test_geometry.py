import numpy as np
import pytest

from chess_solver import geometry as g

SQ_TLBR = np.array([[0, 0], [800, 0], [800, 800], [0, 800]], np.float32)


def test_order_corners_shuffled():
    # rotated ~20 deg, perspective-skewed quad
    expected = np.array([[120, 80], [700, 150], [760, 690], [60, 620]], np.float32)
    rng = np.random.default_rng(0)
    for _ in range(5):
        shuffled = expected[rng.permutation(4)]
        np.testing.assert_allclose(g.order_corners(shuffled), expected)


def test_orient_corners_k0():
    tlbr = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], np.float32)
    c = g.orient_corners(tlbr, 0)
    np.testing.assert_allclose(c, [[0, 100], [100, 100], [100, 0], [0, 0]])


def test_orient_corners_k1():
    tlbr = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], np.float32)
    c = g.orient_corners(tlbr, 1)
    np.testing.assert_allclose(c[0], [100, 100])
    np.testing.assert_allclose(c[1], [100, 0])


@pytest.mark.parametrize("k", range(4))
def test_homography_maps_corners(k):
    corners = g.orient_corners(np.array([[120, 80], [700, 150], [760, 690], [60, 620]], np.float32), k)
    H = g.plane_to_image_homography(corners)
    pts = g.project_points(H, np.array([[0, 0], [8, 0], [8, 8], [0, 8]], np.float32))
    np.testing.assert_allclose(pts, corners, atol=1e-3)


def test_square_center_e4():
    # White at the bottom: rank 4 is the 4th row from the bottom, centre y = 800 - 3.5*100
    H = g.plane_to_image_homography(g.orient_corners(SQ_TLBR, 0))
    np.testing.assert_allclose(g.square_center(H, 28), [450, 450], atol=1e-3)


def test_point_in_square():
    H = g.plane_to_image_homography(g.orient_corners(SQ_TLBR, 0))
    for s in range(64):
        c = g.square_center(H, s)
        assert g.point_in_square(H, s, c)
        neighbour = s + 1 if s % 8 < 7 else s - 1
        assert not g.point_in_square(H, neighbour, c)


@pytest.mark.parametrize("k", range(4))
def test_rotate_labels_matches_geometry(k):
    rng = np.random.default_rng(k)
    l0 = rng.integers(0, 13, 64)
    lk = g.rotate_labels(l0, k)
    H0 = g.plane_to_image_homography(g.orient_corners(SQ_TLBR, 0))
    Hk = g.plane_to_image_homography(g.orient_corners(SQ_TLBR, k))
    for sk in range(64):
        pixel = g.square_center(Hk, sk)
        s0 = next(s for s in range(64) if g.point_in_square(H0, s, pixel))
        assert lk[sk] == l0[s0]


def test_rectify_board_shape():
    img = np.zeros((600, 900, 3), np.uint8)
    corners = g.orient_corners(np.array([[120, 80], [700, 150], [760, 520], [60, 560]], np.float32), 0)
    out = g.rectify_board(img, corners, square_px=80, margin=0.5)
    assert out.shape == (720, 720, 3) and out.dtype == np.uint8


def test_rectify_board_white_at_bottom():
    # paint a1 red in an image where White is on the right (k=1); rectified a1 must be bottom-left
    img = np.zeros((800, 800, 3), np.uint8)
    corners = g.orient_corners(SQ_TLBR, 1)
    H = g.plane_to_image_homography(corners)
    x, y = g.square_center(H, 0).astype(int)
    img[y - 40 : y + 40, x - 40 : x + 40] = (255, 0, 0)
    out = g.rectify_board(img, corners, square_px=80, margin=0.5)
    assert tuple(out[720 - 80, 80]) == (255, 0, 0)  # centre of a1 cell: (0.5+0.5)*80 from left/bottom


def test_is_valid_quad():
    good = np.array([[120, 80], [700, 150], [760, 690], [60, 620]], np.float32)
    assert g.is_valid_quad(good)
    assert g.is_valid_quad(good[[2, 0, 3, 1]])  # tap order doesn't matter
    assert not g.is_valid_quad([[10, 10], [100, 100], [200, 200], [300, 300]])  # collinear
    assert not g.is_valid_quad([[10, 10], [10, 10], [200, 20], [100, 200]])  # duplicate tap
    assert not g.is_valid_quad([[0, 0], [100, 0], [100, 2], [0, 2]], min_area=500)  # sliver
