"""Synthetic chessboard photos for detection tests (no dataset needed)."""
import cv2
import numpy as np

from chess_solver import geometry

DARK, LIGHT, PAPER, WOOD = (95, 62, 40), (232, 222, 200), (245, 245, 240), (150, 98, 55)


def _plane_texture(px: int, frame: bool) -> tuple[np.ndarray, float]:
    """Top-down board texture; returns (RGB image, offset in squares of the playing area's a8 corner)."""
    border = 1.5 if frame else 0.5  # 0.5 sq white margin, then (frame) 1 sq of wood
    n = int(round((8 + 2 * border) * px))
    tex = np.empty((n, n, 3), np.uint8)
    tex[:] = WOOD if frame else PAPER
    o = int(round(border * px))
    if frame:
        m = int(round(1.0 * px))
        tex[m:n - m, m:n - m] = PAPER
        rng = np.random.default_rng(1)
        for y in rng.integers(0, n, 40):  # wood grain: thin dark streaks in the frame
            tex[y, :m] = tex[y, n - m:] = (120, 75, 40)
    for r in range(8):
        for f in range(8):
            tex[o + r * px:o + (r + 1) * px, o + f * px:o + (f + 1) * px] = LIGHT if (r + f) % 2 == 0 else DARK
    return tex, border


def make_board_image(size: tuple[int, int] = (1200, 900), H_noise: float = 0.05, frame: bool = True,
                     seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """size = (width, height). Board centred, playing area ~55% of the short side, each corner jittered by
    H_noise x board side (perspective). Returns (RGB uint8 image, true corners_tlbr (4, 2) float32)."""
    w, h = size
    rng = np.random.default_rng(seed)
    side = 0.55 * min(w, h)
    c = np.array([w / 2, h / 2])
    tlbr = c + side / 2 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
    tlbr = (tlbr + rng.uniform(-H_noise, H_noise, (4, 2)) * side).astype(np.float32)

    px = 64
    tex, border = _plane_texture(px, frame)
    # texture px -> image: playing-area corners (TL, TR, BR, BL) in texture coordinates
    a, b = border * px, (border + 8) * px
    H = cv2.getPerspectiveTransform(np.float32([[a, a], [b, a], [b, b], [a, b]]), tlbr)
    bg = rng.normal(90, 25, (h // 16 + 1, w // 16 + 1, 3)).clip(0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(cv2.resize(bg, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), 6)  # smooth blotchy table
    warped = cv2.warpPerspective(tex, H, (w, h), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full(tex.shape[:2], 255, np.uint8), H, (w, h))
    img[mask > 127] = warped[mask > 127]
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = np.clip(img.astype(np.int16) + rng.normal(0, 4, img.shape).round().astype(np.int16), 0, 255)
    return img.astype(np.uint8), geometry.order_corners(tlbr)
