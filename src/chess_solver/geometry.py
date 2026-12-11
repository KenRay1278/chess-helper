"""Board geometry: corner ordering, orientation, homography, square lookup, rectification.

Conventions (see CLAUDE.md): points are (x, y) float32 pixels; `corners_tlbr` is (4, 2) TL, TR, BR, BL
in the image; oriented `corners` is (4, 2) a1, h1, h8, a8; the board plane has a1 at (0, 0) and h8 at
(8, 8) in square units; square s has file s % 8, rank s // 8.
"""
import cv2
import numpy as np

PLANE_CORNERS = np.array([[0, 0], [8, 0], [8, 8], [0, 8]], np.float32)


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Any 4 points of a convex quad -> (4, 2) float32 TL, TR, BR, BL."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    # y points down, so increasing angle runs clockwise on screen: TL -> TR -> BR -> BL
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def is_valid_quad(pts: np.ndarray, min_area: float = 100.0, min_side: float = 5.0) -> bool:
    """True if 4 points (any order) form a convex quad usable for a homography.

    Rejects collinear or duplicate taps and slivers smaller than `min_area` px².
    """
    q = order_corners(pts)
    sides = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
    if sides.min() < min_side:
        return False
    contour = q.reshape(-1, 1, 2)
    return bool(cv2.isContourConvex(contour)) and cv2.contourArea(contour) >= min_area


def orient_corners(corners_tlbr: np.ndarray, k: int) -> np.ndarray:
    """TL, TR, BR, BL + orientation k -> a1, h1, h8, a8.

    k=0: White at image bottom; k=1: White on the right; k=2: White at top; k=3: White on the left.
    """
    tlbr = np.asarray(corners_tlbr, np.float32).reshape(4, 2)
    return np.stack([tlbr[(3 - i - k) % 4] for i in range(4)])


def plane_to_image_homography(corners: np.ndarray) -> np.ndarray:
    """Oriented corners (a1, h1, h8, a8) -> 3x3 H mapping board plane (square units) to image pixels."""
    return cv2.getPerspectiveTransform(PLANE_CORNERS, np.asarray(corners, np.float32).reshape(4, 2))


def project_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply H to (N, 2) points -> (N, 2) float32."""
    pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.asarray(H, np.float64)).reshape(-1, 2)


def square_center(H: np.ndarray, square: int) -> np.ndarray:
    """Image position (2,) of the centre of square 0..63."""
    return project_points(H, [[square % 8 + 0.5, square // 8 + 0.5]])[0]


def square_polygon(H: np.ndarray, square: int) -> np.ndarray:
    """Image polygon (4, 2) of a square: its a1-side, h1-side, h8-side, a8-side corners."""
    f, r = square % 8, square // 8
    return project_points(H, [[f, r], [f + 1, r], [f + 1, r + 1], [f, r + 1]])


def point_in_square(H: np.ndarray, square: int, pt) -> bool:
    """True if the image point (x, y) lies inside (or on the edge of) the square."""
    poly = square_polygon(H, square).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), False) >= 0


def rotate_labels(labels_k0: np.ndarray, k: int) -> np.ndarray:
    """Labels (64,) read with orientation 0 -> labels for orientation k (same physical squares)."""
    grid = np.asarray(labels_k0).reshape(8, 8)  # grid[rank, file]
    return np.rot90(grid, k).reshape(64).copy()


def rectify_board(image: np.ndarray, corners: np.ndarray, square_px: int = 80, margin: float = 0.5) -> np.ndarray:
    """Top-down RGB view with White at the bottom and `margin` squares of border.

    Output shape ((8 + 2*margin) * square_px,) * 2 + (3,).
    """
    size = int(round((8 + 2 * margin) * square_px))
    # plane (x, y) -> output pixel: x right from the a-file, y flipped so rank 1 is at the bottom
    plane_to_out = np.array(
        [[square_px, 0, margin * square_px], [0, -square_px, (8 + margin) * square_px], [0, 0, 1]], np.float64
    )
    M = plane_to_out @ np.linalg.inv(plane_to_image_homography(corners))
    return cv2.warpPerspective(image, M, (size, size), flags=cv2.INTER_LINEAR)
