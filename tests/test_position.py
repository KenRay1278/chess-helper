import chess

from chess_solver import position as p


def test_classes():
    assert p.CLASSES == ["empty", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]


def test_start_roundtrip():
    assert p.build_board(p.fen_to_labels(chess.STARTING_FEN)).fen() == chess.STARTING_FEN


def test_fen_to_labels_indexing():
    labels = p.fen_to_labels(chess.STARTING_FEN)
    assert labels.shape == (64,) and labels.dtype.name == "int64"
    assert p.CLASSES[labels[chess.E1]] == "K" and p.CLASSES[labels[chess.D8]] == "q"
    assert labels[chess.E4] == 0


def test_default_castling_start():
    assert p.default_castling(p.fen_to_labels(chess.STARTING_FEN)) == "KQkq"


def test_default_castling_white_king_moved():
    labels = p.fen_to_labels("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQ1KNR w kq - 0 1")
    assert p.default_castling(labels) == "kq"


def test_default_castling_none():
    assert p.default_castling(p.fen_to_labels("4k3/8/8/8/8/8/8/4K3 w - - 0 1")) == "-"


def test_build_board_side_and_castling():
    b = p.build_board(p.fen_to_labels(chess.STARTING_FEN), white_to_move=False, castling="Kq")
    assert b.turn == chess.BLACK and b.castling_xfen() == "Kq"


def test_validate_start_ok():
    assert p.validate(chess.Board()) == []


def test_validate_missing_white_king():
    msgs = p.validate(chess.Board("4k3/8/8/8/8/8/8/8 w - - 0 1"))
    assert any("white king" in m.lower() for m in msgs)


def test_validate_pawn_on_back_rank():
    msgs = p.validate(chess.Board("P3k3/8/8/8/8/8/8/4K3 w - - 0 1"))
    assert any("pawn" in m.lower() for m in msgs)


def test_validate_opponent_in_check():
    # black king e8 attacked by the white rook on e1, but it is White to move
    msgs = p.validate(chess.Board("4k3/8/8/8/8/8/8/4RK2 w - - 0 1"))
    assert any("check" in m.lower() for m in msgs)


def test_game_over_checkmate():
    b = chess.Board()
    for m in ["f3", "e5", "g4", "Qh4#"]:
        b.push_san(m)
    assert p.game_over_reason(b) == "checkmate"


def test_game_over_none():
    assert p.game_over_reason(chess.Board()) is None


def test_fen_to_labels_empty_raises_value_error():
    import pytest

    with pytest.raises(ValueError):
        p.fen_to_labels("   ")


def test_validate_unknown_status_flag_still_reported():
    class OddBoard:
        def status(self):
            return 1 << 40  # a flag this code has no message for

    assert p.validate(OddBoard()) != []


def test_kept_castling_never_reticks_and_clears_impossible():
    start = p.fen_to_labels(chess.STARTING_FEN)
    assert p.kept_castling("Qkq", start) == "Qkq"  # user's untick of K survives, nothing re-ticked
    no_h1_rook = p.fen_to_labels("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1")
    assert p.kept_castling("KQkq", no_h1_rook) == "Qkq"  # rook left h1 -> K cleared
    assert p.kept_castling("Qkq", start) == "Qkq"  # rook back on h1: K stays cleared
    assert p.kept_castling("-", start) == "-"
