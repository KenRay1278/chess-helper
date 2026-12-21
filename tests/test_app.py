"""Headless tests of the Streamlit app flow (streamlit.testing AppTest); no browser, no network."""
from pathlib import Path

import chess
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from chess_solver import engine
from chess_solver.engine import EngineError, EngineResult
from chess_solver.position import fen_to_labels

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def _app_at(step: str, fen: str = chess.STARTING_FEN) -> AppTest:
    """App with a synthetic 400x400 photo, 4 corner taps (White at the bottom) and a position."""
    at = AppTest.from_file(APP, default_timeout=30)
    img = np.full((400, 400, 3), 128, np.uint8)
    labels = fen_to_labels(fen)
    at.session_state["step"] = step
    at.session_state["image"] = img
    at.session_state["preview"] = img
    at.session_state["scale"] = 1.0
    at.session_state["taps"] = [(20.0, 20.0), (380.0, 20.0), (380.0, 380.0), (20.0, 380.0)]
    at.session_state["k"] = 0
    at.session_state["labels"] = labels
    at.session_state["fen_text"] = fen.split()[0]
    for r in "KQkq":
        at.session_state[f"castle_{r}"] = r in fen.split()[2] if len(fen.split()) > 2 else False
    at.session_state["fen"] = fen
    return at


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def test_app_starts_on_scan_step():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value.endswith("AR Chess Assistant")
    assert "**1\\. Upload**" in at.caption[0].value


def test_review_valid_position_enables_analyse():
    at = _app_at("Review").run()
    assert not at.exception
    assert not at.error
    assert _button(at, "Analyse").disabled is False


def test_review_invalid_position_disables_analyse():
    at = _app_at("Review", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQ1BNR w kq - 0 1").run()
    assert not at.exception
    assert any("white king" in e.value.lower() for e in at.error)
    assert _button(at, "Analyse").disabled is True


def test_review_fen_edit_updates_position_and_castling():
    at = _app_at("Review").run()
    at.text_input(key="fen_text").set_value("4k3/8/8/8/8/8/8/R3K3").run()
    assert not at.exception
    assert list(at.session_state["labels"]) == list(fen_to_labels("4k3/8/8/8/8/8/8/R3K3"))
    assert at.checkbox(key="castle_Q").value is True and at.checkbox(key="castle_K").value is False


def test_review_bad_fen_shows_error_keeps_position():
    at = _app_at("Review").run()
    at.text_input(key="fen_text").set_value("not/a/fen").run()
    assert not at.exception
    assert any("not a valid fen" in e.value.lower() for e in at.error)
    assert list(at.session_state["labels"]) == list(fen_to_labels(chess.STARTING_FEN))


def test_result_shows_best_move(monkeypatch):
    calls = []

    def fake(fen, cfg):
        calls.append(fen)
        return EngineResult(uci="e2e4", san="e4", eval_cp=31, mate=None, source="local", seconds=0.5)

    monkeypatch.setattr(engine, "get_best_move", fake)
    at = _app_at("Result").run()
    assert not at.exception
    assert "White plays e4" in at.success[0].value
    at.run()  # a rerun must not call the engine again (API is rate-limited)
    assert len(calls) == 1


def test_result_engine_error_is_shown_not_raised(monkeypatch):
    def fail(fen, cfg):
        raise EngineError("Could not get a move: offline.")

    monkeypatch.setattr(engine, "get_best_move", fail)
    at = _app_at("Result").run()
    assert not at.exception
    assert "offline" in at.error[0].value
    assert _button(at, "Retry").disabled is False


@pytest.mark.parametrize("k", range(4))
def test_orientation_step_renders_each_k(k):
    at = _app_at("Orientation")
    at.session_state["k"] = k
    at.run()
    assert not at.exception


# ---- review fixes (P1 code review) ----
def test_review_empty_fen_shows_error_not_crash():
    at = _app_at("Review").run()
    at.text_input(key="fen_text").set_value("   ").run()
    assert not at.exception
    assert any("not a valid fen" in e.value.lower() for e in at.error)


def test_orientation_radio_keeps_every_change():
    at = _app_at("Orientation").run()
    for label, k in [("White on the right", 1), ("White at the top", 2), ("White on the left", 3),
                     ("White at the bottom", 0)]:
        at.radio(key="orient").set_value(label).run()
        assert not at.exception
        assert at.session_state["k"] == k


def test_side_and_castling_survive_result_round_trip(monkeypatch):
    fens = []
    monkeypatch.setattr(engine, "get_best_move", lambda fen, cfg: fens.append(fen) or EngineResult(
        uci="e7e5", san="e5", eval_cp=0, mate=None, source="local", seconds=0.1))
    at = _app_at("Review").run()
    at.radio(key="side").set_value("Black").run()
    at.checkbox(key="castle_K").uncheck().run()
    _button(at, "Analyse").click().run()
    assert fens and fens[-1].split()[1:3] == ["b", "Qkq"]
    _button(at, "Edit position").click().run()
    assert not at.exception
    assert at.radio(key="side").value == "Black"
    assert at.checkbox(key="castle_K").value is False and at.checkbox(key="castle_Q").value is True


def test_fen_error_cleared_when_position_changes_another_way():
    at = _app_at("Review").run()
    at.text_input(key="fen_text").set_value("not/a/fen").run()
    _button(at, "Starting position").click().run()
    assert not any("not a valid fen" in e.value.lower() for e in at.error)


def test_corners_next_disabled_for_collinear_taps():
    at = _app_at("Corners")
    at.session_state["taps"] = [(10.0, 10.0), (100.0, 100.0), (200.0, 200.0), (300.0, 300.0)]
    at.run()
    assert not at.exception
    assert _button(at, "Next").disabled is True


def test_corners_next_enabled_for_good_quad():
    at = _app_at("Corners").run()
    assert not at.exception
    assert _button(at, "Next").disabled is False


def test_castling_untick_survives_position_edit():
    # same set_labels path as a diagram tap: the user's untick must not be re-ticked
    at = _app_at("Review").run()
    at.checkbox(key="castle_K").uncheck().run()
    at.text_input(key="fen_text").set_value("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR").run()
    assert not at.exception
    assert [at.checkbox(key=f"castle_{r}").value for r in "KQkq"] == [False, True, True, True]


def test_castling_cleared_when_rook_leaves_and_not_reticked():
    at = _app_at("Review").run()
    at.text_input(key="fen_text").set_value("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1").run()
    assert at.checkbox(key="castle_K").value is False and at.checkbox(key="castle_Q").value is True
    at.text_input(key="fen_text").set_value("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR").run()
    assert at.checkbox(key="castle_K").value is False


def test_starting_position_button_resets_castling():
    at = _app_at("Review").run()
    for r in "KQkq":
        at.checkbox(key=f"castle_{r}").uncheck()
    at.run()
    _button(at, "Starting position").click().run()
    assert not at.exception
    assert all(at.checkbox(key=f"castle_{r}").value for r in "KQkq")


# ---- P4: classifier-driven review ----
from chess_solver import recognize as recognize_mod  # noqa: E402
from chess_solver.geometry import rotate_labels  # noqa: E402

RECOGNISED = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQK2R"  # White's h1 rook present, f1 bishop gone


class _FakeClf:
    """Returns a fixed position (as seen at k = 0); square a1 gets a low-confidence prediction."""

    def predict_proba(self, patches):
        p = np.eye(13)[fen_to_labels(RECOGNISED)]
        p[0] = 0.5 * p[0] + 0.5 / 13
        return p


@pytest.fixture
def fake_clf(monkeypatch):
    import streamlit as st
    st.cache_resource.clear()
    monkeypatch.setattr(recognize_mod, "load_classifier", lambda cfg, name=None: _FakeClf())
    yield
    st.cache_resource.clear()


def test_orientation_next_prefills_recognised_position_and_resets_castling(fake_clf):
    at = _app_at("Orientation", "8/8/8/8/8/8/8/K6k w - - 0 1").run()
    _button(at, "Next").click().run()
    assert not at.exception and at.session_state["step"] == "Review"
    assert np.array_equal(at.session_state["labels"], fen_to_labels(RECOGNISED))
    assert [at.checkbox(key=f"castle_{r}").value for r in "KQkq"] == [True, True, True, True]
    assert at.session_state["uncertain"] == {0}
    assert "uncertain" in at.caption[1].value


def test_recognition_uses_orientation(fake_clf):
    at = _app_at("Orientation")
    at.session_state["k"] = 2
    at.run()
    _button(at, "Next").click().run()
    assert np.array_equal(at.session_state["labels"], rotate_labels(fen_to_labels(RECOGNISED), 2))


def test_corrections_survive_back_and_next(fake_clf):
    at = _app_at("Orientation").run()
    _button(at, "Next").click().run()
    labels = at.session_state["labels"].copy()
    labels[chess.E4] = 0
    at.session_state["labels"] = labels
    _button(at, "Back").click().run()
    _button(at, "Next").click().run()
    assert at.session_state["labels"][chess.E4] == 0  # same corners, k and classifier: not re-recognised


def test_missing_model_falls_back_to_manual(monkeypatch):
    import streamlit as st
    st.cache_resource.clear()

    def missing(cfg, name=None):
        raise FileNotFoundError("models/resnet18_chessred.pt")

    monkeypatch.setattr(recognize_mod, "load_classifier", missing)
    at = _app_at("Orientation").run()
    _button(at, "Next").click().run()
    assert not at.exception and at.session_state["step"] == "Review"
    assert "Recognition unavailable" in at.caption[1].value
    assert np.array_equal(at.session_state["labels"], fen_to_labels(chess.STARTING_FEN))
    st.cache_resource.clear()


# ---- P5: automatic detection + orientation guess ----
def _auto_at(k: int = 2) -> AppTest:
    at = _app_at("Corners")
    at.session_state["auto"] = True
    at.session_state["det_conf"] = 0.9
    at.session_state["k"] = k
    at.session_state["k_guessed"] = True
    return at


def test_detected_board_preview_and_looks_right():
    at = _auto_at().run()
    assert not at.exception and "found automatically" in at.markdown[0].value
    _button(at, "Looks right").click().run()
    assert at.session_state["step"] == "Orientation"
    assert at.radio(key="orient").value == "White at the top"  # preselected from the guess (k = 2)
    assert any("Preselected" in c.value for c in at.caption)


def test_adjust_corners_switches_to_taps():
    at = _auto_at().run()
    _button(at, "Adjust corners").click().run()
    assert not at.exception and at.session_state["taps"] == [] and not at.session_state["auto"]
    assert any("Tap the" in m.value for m in at.markdown)


def test_detection_failure_message_on_tap_screen():
    at = _app_at("Corners")
    at.session_state["taps"] = []
    at.session_state["det_msg"] = "The board was not found automatically. Tap the 4 corners of the playing area."
    at.run()
    assert not at.exception and "not found automatically" in at.warning[0].value
