import chess
import chess.engine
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


def test_local_first_api_not_called(monkeypatch):
    calls = _mock_get(monkeypatch, AssertionError("API must not be used when local works"))
    fake = EngineResult(uci="e2e4", san="e4", eval_cp=20, mate=None, source="local", seconds=0.1)
    monkeypatch.setattr(engine, "_local_best_move", lambda board, cfg: fake)
    r = get_best_move(chess.STARTING_FEN, {**CFG, "local_path": "stockfish.exe"})
    assert r.source == "local" and r.uci == "e2e4"
    assert calls == []


def _local_fails(board, cfg):
    raise EngineError("local Stockfish failed (boom)")


def test_local_fails_falls_back_to_api(monkeypatch):
    _mock_get(monkeypatch, FakeResponse(
        {"success": True, "evaluation": 0.3, "mate": None, "bestmove": "bestmove e2e4", "continuation": "e2e4"}))
    monkeypatch.setattr(engine, "_local_best_move", _local_fails)
    r = get_best_move(chess.STARTING_FEN, {**CFG, "local_path": "stockfish.exe"})
    assert r.source == "api" and r.uci == "e2e4"


def test_both_fail_message_has_both_reasons(monkeypatch):
    _mock_get(monkeypatch, requests.Timeout("slow"))
    monkeypatch.setattr(engine, "_local_best_move", _local_fails)
    with pytest.raises(EngineError) as e:
        get_best_move(chess.STARTING_FEN, {**CFG, "local_path": "stockfish.exe"})
    assert "local Stockfish failed" in str(e.value) and "did not answer" in str(e.value)


def test_api_429_message_is_readable(monkeypatch):
    class TooMany(FakeResponse):
        def raise_for_status(self):
            raise requests.HTTPError("429 Client Error: ... for url: https://x?fen=...", response=self)

    _mock_get(monkeypatch, TooMany({}, status=429))
    with pytest.raises(EngineError) as e:
        get_best_move(chess.STARTING_FEN, CFG)
    assert "429" in str(e.value) and "too many requests" in str(e.value).lower()
    assert "fen=" not in str(e.value)  # no raw URL in the user-facing message


def test_local_path_relative_to_repo_root(monkeypatch):
    from chess_solver.config import REPO_ROOT

    seen = []

    class FakeEngine:
        def close(self):
            pass

        def analyse(self, board, limit):
            return {"pv": [chess.Move.from_uci("e2e4")], "score": chess.engine.PovScore(chess.engine.Cp(25), chess.WHITE)}

    def fake_popen(path):
        seen.append(path)
        return FakeEngine()

    monkeypatch.setattr(engine.chess.engine.SimpleEngine, "popen_uci", fake_popen)
    monkeypatch.setattr(engine, "_ENGINES", {})
    r = engine._local_best_move(chess.Board(), {**CFG, "local_path": "tools/sf.exe"})
    assert seen == [str(REPO_ROOT / "tools/sf.exe")]
    assert (r.uci, r.eval_cp, r.source) == ("e2e4", 25, "local")
    engine._local_best_move(chess.Board(), {**CFG, "local_path": "tools/sf.exe"})
    assert len(seen) == 1  # the process is kept alive between calls


def test_local_dead_engine_is_restarted(monkeypatch):
    opened = []

    class Dead:
        def close(self):
            pass

        def analyse(self, board, limit):
            raise chess.engine.EngineTerminatedError("gone")

    class Alive(Dead):
        def analyse(self, board, limit):
            return {"pv": [chess.Move.from_uci("e2e4")], "score": chess.engine.PovScore(chess.engine.Cp(5), chess.WHITE)}

    def fake_popen(path):
        opened.append(path)
        return Alive()

    monkeypatch.setattr(engine.chess.engine.SimpleEngine, "popen_uci", fake_popen)
    monkeypatch.setattr(engine, "_ENGINES", {"x.exe": Dead()})
    r = engine._local_best_move(chess.Board(), {**CFG, "local_path": "x.exe"})
    assert r.uci == "e2e4" and len(opened) == 1


def test_local_engine_missing_binary_raises():
    with pytest.raises(EngineError, match="local Stockfish failed"):
        engine._local_best_move(chess.Board(), {**CFG, "local_path": "does/not/exist.exe"})


def test_api_odd_mate_value_raises_engine_error(monkeypatch):
    _mock_get(monkeypatch, FakeResponse(
        {"success": True, "evaluation": None, "mate": "M3", "bestmove": "bestmove e2e4", "continuation": "e2e4"}))
    with pytest.raises(EngineError):
        get_best_move(chess.STARTING_FEN, CFG)
