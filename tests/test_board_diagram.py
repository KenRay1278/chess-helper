import sys
from pathlib import Path

import chess

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import board_diagram as bd  # noqa: E402

from chess_solver.position import fen_to_labels  # noqa: E402


def test_square_at_e4_centre():
    assert bd.square_at(450, 450, 800) == chess.E4


def test_square_at_corners():
    assert bd.square_at(5, 795, 800) == chess.A1
    assert bd.square_at(795, 5, 800) == chess.H8


def test_square_at_outside():
    assert bd.square_at(-1, 10, 800) is None
    assert bd.square_at(10, 800, 800) is None


def test_render_size():
    img = bd.render(fen_to_labels(chess.STARTING_FEN), 400)
    assert img.size == (400, 400) and img.mode == "RGB"
