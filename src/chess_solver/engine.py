"""Best-move lookup: local Stockfish first, StockfishOnline REST API as the fallback.

`cfg` is `load_config()["engine"]`: api_url, depth, timeout_s, local_path (None = API only), local_time_s.
Local evaluations are from White's point of view (centipawns); the API's sign convention is unconfirmed.
"""
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine
import requests

from chess_solver.config import REPO_ROOT
from chess_solver.position import game_over_reason


@dataclass
class EngineResult:
    uci: str
    san: str
    # local: White's view (+ = good for White). api: as sent; that sign convention is not yet confirmed.
    eval_cp: int | None  # centipawns; None when a mate is found
    mate: int | None  # moves to mate, None if no forced mate
    source: str  # "api" | "local"
    seconds: float


class EngineError(Exception):
    """No move could be produced; the message is shown to the user."""


def _checked_move(board: chess.Board, uci: str) -> chess.Move:
    try:
        move = chess.Move.from_uci(uci)
    except ValueError as e:
        raise EngineError(f"engine returned an unreadable move {uci!r}") from e
    if move not in board.legal_moves:
        raise EngineError(f"engine returned an illegal move {uci}")
    return move


def _api_best_move(board: chess.Board, cfg: dict) -> EngineResult:
    t0 = time.perf_counter()
    try:
        r = requests.get(cfg["api_url"], params={"fen": board.fen(), "depth": cfg["depth"]}, timeout=cfg["timeout_s"])
        r.raise_for_status()
        data = r.json()
    except requests.Timeout as e:
        raise EngineError(f"the online engine did not answer within {cfg['timeout_s']} s") from e
    except requests.HTTPError as e:
        code = getattr(e.response, "status_code", None) or str(e)
        hint = " (too many requests: wait a minute and retry)" if code == 429 else ""
        raise EngineError(f"the online engine answered HTTP {code}{hint}") from e
    except requests.RequestException as e:  # no connection, DNS, ...
        raise EngineError(f"could not reach the online engine ({type(e).__name__})") from e
    except ValueError as e:
        raise EngineError("the online engine sent an unreadable answer") from e
    if not isinstance(data, dict) or not data.get("success"):
        detail = data.get("data") if isinstance(data, dict) else None
        raise EngineError(f"the online engine refused the position ({detail or 'no reason given'})")
    try:
        uci = str(data["bestmove"]).split()[1]  # "bestmove e2e4 ponder e7e5"
    except (KeyError, IndexError) as e:
        raise EngineError("the online engine sent no best move") from e
    move = _checked_move(board, uci)
    ev, mate = data.get("evaluation"), data.get("mate")
    try:
        eval_cp = None if ev is None or mate is not None else int(round(float(ev) * 100))
        mate = None if mate is None else int(mate)
    except (TypeError, ValueError) as e:
        raise EngineError(f"the online engine sent an unreadable score ({ev!r}, mate {mate!r})") from e
    return EngineResult(
        uci=move.uci(),
        san=board.san(move),
        eval_cp=eval_cp,
        mate=mate,
        source="api",
        seconds=time.perf_counter() - t0,
    )


_ENGINES: dict[str, chess.engine.SimpleEngine] = {}  # one live Stockfish per path: startup cost 0.3-1.6 s per call


def _close_engines() -> None:
    for eng in _ENGINES.values():
        try:
            eng.quit()
        except Exception:  # already dead: nothing to clean up
            pass
    _ENGINES.clear()


# python-chess runs each engine on a non-daemon thread, which the interpreter joins before atexit handlers;
# this hook runs before that join, so exiting does not hang (same hook concurrent.futures uses).
threading._register_atexit(_close_engines)


def _analyse(path: str, board: chess.Board, limit: chess.engine.Limit) -> dict:
    """Analyse with the kept-alive engine; a dead cached engine is replaced once by a fresh process."""
    for attempt in range(2):
        cached = path in _ENGINES
        if not cached:
            _ENGINES[path] = chess.engine.SimpleEngine.popen_uci(path)
        try:
            return _ENGINES[path].analyse(board, limit)
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError):
            eng = _ENGINES.pop(path)
            try:
                eng.close()
            except Exception:  # already dead
                pass
            if not cached or attempt:
                raise
    raise AssertionError("unreachable")


def _local_best_move(board: chess.Board, cfg: dict) -> EngineResult:
    t0 = time.perf_counter()
    try:
        path = Path(cfg["local_path"])
        path = path if path.is_absolute() else REPO_ROOT / path  # config paths are relative to the repo root
        info = _analyse(str(path), board, chess.engine.Limit(time=cfg["local_time_s"]))
    except (OSError, chess.engine.EngineError, chess.engine.EngineTerminatedError) as e:
        raise EngineError(f"local Stockfish failed ({e})") from e
    if not info.get("pv"):
        raise EngineError("local Stockfish returned no move")
    move = _checked_move(board, info["pv"][0].uci())
    score = info["score"].white()
    return EngineResult(
        uci=move.uci(),
        san=board.san(move),
        eval_cp=score.score(),
        mate=score.mate(),
        source="local",
        seconds=time.perf_counter() - t0,
    )


def get_best_move(fen: str, cfg: dict) -> EngineResult:
    """FEN -> best move. Raises EngineError (readable message) if the game is over or no engine answers."""
    board = chess.Board(fen)
    reason = game_over_reason(board)
    if reason:
        raise EngineError(f"The game is already over ({reason}); there is no move to suggest.")
    problems = []
    if cfg.get("local_path"):  # local first (Ken, 2026-12-12): the API rate-limits hard
        try:
            return _local_best_move(board, cfg)
        except EngineError as e:
            problems.append(str(e))
    else:
        problems.append("no local Stockfish configured (engine.local_path)")
    try:
        return _api_best_move(board, cfg)
    except EngineError as e:
        problems.append(str(e))
    raise EngineError("Could not get a move: " + "; ".join(problems) + ".")
