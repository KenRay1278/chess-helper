import chess
import pytest

from chess_solver.geometry import rotate_labels
from chess_solver.orientation import guess_orientation
from chess_solver.position import fen_to_labels

MIDGAME = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ - 0 9"
ENDGAME = "8/8/8/3r4/1P4k1/7p/2K5/R7"  # ChessReD val G047_IMG087: only the pawn rule decides it
# Some sparse endgames stay ambiguous (e.g. White on files c-d, Black on f-g, no pawn on a rank a rotation would make
# rank 1/8), so those are not asserted; the val accuracy is reported in P5 Results.


@pytest.mark.parametrize("fen", [chess.STARTING_FEN, MIDGAME, ENDGAME])
@pytest.mark.parametrize("k_true", range(4))
def test_guess_each_orientation(fen, k_true):
    labels_k0 = rotate_labels(fen_to_labels(fen), (4 - k_true) % 4)  # so that rotate_labels(labels_k0, k*) = fen
    assert (rotate_labels(labels_k0, k_true) == fen_to_labels(fen)).all()
    k, margin = guess_orientation(labels_k0)
    assert k == k_true and margin > 0


def test_empty_board_has_zero_margin():
    k, margin = guess_orientation(fen_to_labels("8/8/8/8/8/8/8/8 w - - 0 1"))
    assert margin == 0.0
