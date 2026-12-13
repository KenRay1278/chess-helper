"""2-D board diagram drawn with PIL (no cairosvg): White at the bottom, the board fills the image.

Cell size = size_px / 8; square s is drawn at column s % 8 and row 7 - s // 8 (from the top).
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from chess_solver.position import CLASSES

LIGHT, DARK = (240, 217, 181), (181, 136, 99)
UNCERTAIN_LIGHT, UNCERTAIN_DARK = (255, 160, 150), (215, 95, 85)  # low-confidence squares: check these
# filled (black) glyphs for both colours; White is drawn as white fill with a dark outline
GLYPHS = {"p": "♟", "n": "♞", "b": "♝", "r": "♜", "q": "♛", "k": "♚"}
_FONT_FILES = ["seguisym.ttf", "DejaVuSans.ttf", "Arial Unicode.ttf"]


def _font(size: int) -> tuple[ImageFont.ImageFont, bool]:
    """(font, has_chess_glyphs). Falls back to PIL's default font with piece letters."""
    for name in _FONT_FILES:
        try:
            return ImageFont.truetype(name, size), True
        except OSError:
            continue
    return ImageFont.load_default(size), False


def square_at(x: int, y: int, size_px: int) -> int | None:
    """Pixel (x, y) in a diagram of size_px -> square 0..63, or None outside the board."""
    if not (0 <= x < size_px and 0 <= y < size_px):
        return None
    cell = size_px / 8
    return (7 - int(y // cell)) * 8 + int(x // cell)


def render(labels: np.ndarray, size_px: int, highlight: int | None = None,
           uncertain: set[int] | None = None) -> Image.Image:
    """labels (64,) -> RGB diagram of size_px x size_px; optional highlighted square; `uncertain` squares tinted."""
    img = Image.new("RGB", (size_px, size_px), LIGHT)
    draw = ImageDraw.Draw(img)
    cell = size_px / 8
    piece_font, glyphs = _font(int(cell * 0.8))
    coord_font, _ = _font(max(8, int(cell * 0.2)))
    for s in range(64):
        f, r = s % 8, s // 8
        x0, y0 = f * cell, (7 - r) * cell
        light = (f + r) % 2 == 1
        fill = LIGHT if light else DARK
        if uncertain and s in uncertain:
            fill = UNCERTAIN_LIGHT if light else UNCERTAIN_DARK
        draw.rectangle([x0, y0, x0 + cell, y0 + cell], fill=fill)
        if s == highlight:
            draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], outline=(30, 120, 255), width=max(2, int(cell / 15)))
        if r == 0:
            draw.text((x0 + cell - 2, y0 + cell - 1), "abcdefgh"[f], fill=DARK if light else LIGHT,
                      font=coord_font, anchor="rd")
        if f == 0:
            draw.text((x0 + 2, y0 + 1), str(r + 1), fill=DARK if light else LIGHT, font=coord_font, anchor="lt")
        name = CLASSES[int(labels[s])]
        if name == "empty":
            continue
        white = name.isupper()
        text = GLYPHS[name.lower()] if glyphs else name
        draw.text((x0 + cell / 2, y0 + cell / 2), text, anchor="mm", font=piece_font,
                  fill=(255, 255, 255) if white else (20, 20, 20),
                  stroke_width=max(1, int(cell / 30)), stroke_fill=(20, 20, 20) if white else (230, 230, 230))
    return img
