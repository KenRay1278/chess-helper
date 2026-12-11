"""Drawing on the photo: board outline with a1 marker, and the engine's move arrow.

All functions take an RGB uint8 image and return a new image (the input is not modified).
"""
import chess
import cv2
import numpy as np

from chess_solver import geometry as g

ARROW_RGB = (255, 225, 0)  # bright yellow, readable on light and dark squares
OUTLINE_RGB = (0, 0, 0)
GRID_RGB = (0, 200, 255)
A1_RGB = (255, 40, 40)


def _scale(image: np.ndarray) -> float:
    """Line-width unit: ~1 px per 300 px of the shorter image side (at least 1)."""
    return max(1.0, min(image.shape[:2]) / 300)


def draw_move_arrow(image: np.ndarray, H: np.ndarray, uci: str) -> np.ndarray:
    """Arrow from the centre of the move's source square to its destination square (H: plane -> image)."""
    move = chess.Move.from_uci(uci)
    p0 = tuple(int(round(v)) for v in g.square_center(H, move.from_square))
    p1 = tuple(int(round(v)) for v in g.square_center(H, move.to_square))
    s = _scale(image)
    thick = max(2, int(round(3 * s)))
    length = max(1.0, float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])))
    tip = min(0.5, 12 * s / length)  # head size in pixels, as a fraction of the arrow length
    out = image.copy()
    cv2.circle(out, p0, thick * 2, OUTLINE_RGB, -1, cv2.LINE_AA)
    cv2.arrowedLine(out, p0, p1, OUTLINE_RGB, thick + max(2, thick // 2), cv2.LINE_AA, tipLength=tip)
    cv2.circle(out, p0, int(thick * 1.4), ARROW_RGB, -1, cv2.LINE_AA)
    cv2.arrowedLine(out, p0, p1, ARROW_RGB, thick, cv2.LINE_AA, tipLength=tip)
    return out


def draw_board_outline(image: np.ndarray, corners: np.ndarray, label_a1: bool = True) -> np.ndarray:
    """Board polygon + 8x8 grid from oriented corners (a1, h1, h8, a8), plus an "a1" marker."""
    H = g.plane_to_image_homography(corners)
    s = _scale(image)
    thick = max(1, int(round(s)))
    out = image.copy()
    for i in range(1, 8):
        for a, b in (((i, 0), (i, 8)), ((0, i), (8, i))):
            q = g.project_points(H, [a, b]).round().astype(int)
            cv2.line(out, tuple(q[0]), tuple(q[1]), GRID_RGB, thick, cv2.LINE_AA)
    poly = np.asarray(corners, np.float32).round().astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(out, [poly], True, GRID_RGB, thick * 2, cv2.LINE_AA)
    if label_a1:
        c = tuple(int(round(v)) for v in g.square_center(H, chess.A1))
        r = max(4, int(round(8 * s)))
        cv2.circle(out, c, r, A1_RGB, -1, cv2.LINE_AA)
        cv2.putText(out, "a1", (c[0] + r, c[1] - r), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, OUTLINE_RGB,
                    thick * 3, cv2.LINE_AA)
        cv2.putText(out, "a1", (c[0] + r, c[1] - r), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, A1_RGB,
                    thick, cv2.LINE_AA)
    return out
