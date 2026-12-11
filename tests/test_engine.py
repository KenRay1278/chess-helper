import chess
import pytest
import requests

from chess_solver import engine
from chess_solver.engine import EngineError, EngineResult, get_best_move

CFG = {"api_url": "https://example.invalid/api", "depth": 13, "timeout_s": 10, "local_path": None, "local_time_s": 1.0}
FOOLS_MATE = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload, self.status_code = payload, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")

    def json(self):
        return self.payload


def _mock_get(monkeypatch, result):
    calls = []

    def fake_get(url, params=None, timeout=None):
        calls.append(params)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(engine.requests, "get", fake_get)
    return calls


def test_api_success(monkeypatch):
    calls = _mock_get(monkeypatch, FakeResponse(
        {"success": True, "evaluation": 0.3, "mate": None, "bestmove": "bestmove e2e4 ponder e7e5",
         "continuation": "e2e4 e7e5"}))
    r = get_best_move(chess.STARTING_FEN, CFG)
    assert (r.uci, r.san, r.eval_cp, r.mate, r.source) == ("e2e4", "e4", 30, None, "api")
    assert calls[0]["fen"] == chess.STARTING_FEN and calls[0]["depth"] == 13


def test_api_mate_as_string(monkeypatch):
    _mock_get(monkeypatch, FakeResponse(
        {"success": True, "evaluation": None, "mate": "1", "bestmove": "bestmove f1f8", "continuation": "f1f8"}))
    r = get_best_move("7k/8/6K1/8/8/8/8/5Q2 w - - 0 1", CFG)
    assert (r.uci, r.san, r.eval_cp, r.mate) == ("f1f8", "Qf8#", None, 1)


def test_api_failure_no_local_raises(monkeypatch):
    _mock_get(monkeypatch, requests.Timeout("slow"))
    with pytest.raises(EngineError):
        get_best_move(chess.STARTING_FEN, CFG)


def test_api_http_error_raises(monkeypatch):
    _mock_get(monkeypatch, FakeResponse({}, status=429))
    with pytest.raises(EngineError):
        get_best_move(chess.STARTING_FEN, CFG)


def test_api_success_false_raises(monkeypatch):
    _mock_get(monkeypatch, FakeResponse({"success": False, "data": "Invalid fen"}))
    with pytest.raises(EngineError):
        get_best_move(chess.STARTING_FEN, CFG)


def test_api_bad_json_raises(monkeypatch):
    class BadJson(FakeResponse):
        def json(self):
            raise ValueError("not json")

    _mock_get(monkeypatch, BadJson(None))
    with pytest.raises(EngineError):
        get_best_move(chess.STARTING_FEN, CFG)


def test_api_illegal_move_raises(monkeypatch):
    _mock_get(monkeypatch, FakeResponse({"success": True, "evaluation": 0, "mate": None, "bestmove": "bestmove e2e5"}))
    with pytest.raises(EngineError):
        get_best_move(chess.STARTING_FEN, CFG)


def test_game_over_no_network(monkeypatch):
    calls = _mock_get(monkeypatch, AssertionError("network must not be used"))
    with pytest.raises(EngineError, match="checkmate"):
        get_best_move(FOOLS_MATE, CFG)
    assert calls == []


def test_falls_back_to_local(monkeypatch):
    _mock_get(monkeypatch, requests.Timeout("slow"))
    fake = EngineResult(uci="e2e4", san="e4", eval_cp=20, mate=None, source="local", seconds=0.1)
    monkeypatch.setattr(engine, "_local_best_move", lambda board, cfg: fake)
    r = get_best_move(chess.STARTING_FEN, {**CFG, "local_path": "stockfish.exe"})
    assert r.source == "local" and r.uci == "e2e4"
