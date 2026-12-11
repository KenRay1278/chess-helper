"""Board labels <-> python-chess boards, castling defaults and validation.

A board is `labels`: np.ndarray (64,) int64 indexed by python-chess square (a1 = 0 ... h8 = 63),
values index into CLASSES (0 = empty, uppercase = White).
"""
import chess
import numpy as np

CLASSES: list[str] = ["empty", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]

# (flag name, message); getattr keeps this working if a python-chess version lacks a flag
_STATUS_MESSAGES = [
    ("STATUS_EMPTY", "The board is empty."),
    ("STATUS_NO_WHITE_KING", "There is no white king."),
    ("STATUS_NO_BLACK_KING", "There is no black king."),
    ("STATUS_TOO_MANY_KINGS", "There is more than one king of a colour."),
    ("STATUS_TOO_MANY_WHITE_PAWNS", "White has more than 8 pawns."),
    ("STATUS_TOO_MANY_BLACK_PAWNS", "Black has more than 8 pawns."),
    ("STATUS_PAWNS_ON_BACKRANK", "A pawn stands on rank 1 or rank 8."),
    ("STATUS_TOO_MANY_WHITE_PIECES", "White has more than 16 pieces."),
    ("STATUS_TOO_MANY_BLACK_PIECES", "Black has more than 16 pieces."),
    ("STATUS_BAD_CASTLING_RIGHTS", "Castling rights don't match the king and rook positions."),
    ("STATUS_INVALID_EP_SQUARE", "Invalid en passant square."),
    ("STATUS_OPPOSITE_CHECK", "The side not to move is in check."),
    ("STATUS_TOO_MANY_CHECKERS", "The king is attacked by too many pieces at once."),
    ("STATUS_IMPOSSIBLE_CHECK", "The check on the king is impossible in a real game."),
]

# castling right -> (king square, king symbol, rook square, rook symbol)
_CASTLING_HOME = {
    "K": (chess.E1, "K", chess.H1, "R"),
    "Q": (chess.E1, "K", chess.A1, "R"),
    "k": (chess.E8, "k", chess.H8, "r"),
    "q": (chess.E8, "k", chess.A8, "r"),
}


def board_to_labels(board: chess.Board) -> np.ndarray:
    """python-chess board -> labels (64,) int64."""
    labels = np.zeros(64, np.int64)
    for sq, piece in board.piece_map().items():
        labels[sq] = CLASSES.index(piece.symbol())
    return labels


def fen_to_labels(fen: str) -> np.ndarray:
    """FEN (full or placement only) -> labels (64,) int64. Raises ValueError for an empty or bad FEN."""
    parts = fen.split()
    if not parts:
        raise ValueError("empty FEN")
    return board_to_labels(chess.Board(parts[0] + " w - - 0 1"))


def default_castling(labels: np.ndarray) -> str:
    """Castling rights whose king and rook stand on their home squares, e.g. "KQkq", "kq" or "-"."""
    rights = "".join(
        r for r, (ks, k, rs, rk) in _CASTLING_HOME.items() if CLASSES[labels[ks]] == k and CLASSES[labels[rs]] == rk
    )
    return rights or "-"


def kept_castling(chosen: str, labels: np.ndarray) -> str:
    """The user's chosen rights ("KQkq"/"-") minus those whose king or rook left its home square; never adds one."""
    possible = default_castling(labels)
    return "".join(r for r in "KQkq" if r in chosen and r in possible) or "-"


def build_board(labels: np.ndarray, white_to_move: bool = True, castling: str | None = None) -> chess.Board:
    """labels (64,) + side to move + castling ("KQkq"/"-"; None -> default_castling) -> chess.Board."""
    board = chess.Board(None)
    for sq in range(64):
        if labels[sq]:
            board.set_piece_at(sq, chess.Piece.from_symbol(CLASSES[labels[sq]]))
    board.turn = chess.WHITE if white_to_move else chess.BLACK
    board.set_castling_fen(default_castling(labels) if castling is None else castling)
    return board


def validate(board: chess.Board) -> list[str]:
    """[] if the position is legal enough to analyse, else readable reasons."""
    status = board.status()
    msgs = [msg for flag, msg in _STATUS_MESSAGES if status & getattr(chess, flag, 0)]
    if status != chess.STATUS_VALID and not msgs:  # a flag we have no wording for must still block analysis
        msgs.append(f"The position is not legal (python-chess status {int(status)}).")
    return msgs


def game_over_reason(board: chess.Board) -> str | None:
    """"checkmate", "stalemate", "insufficient material" or None."""
    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "insufficient material"
    return None
