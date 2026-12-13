"""Evaluation metrics shared by all experiments (square, board, corner, arrow) and metrics.json writing.

Labels are class indices 0..12 (position.CLASSES); boards are (B, 64) indexed by square. Corners follow CLAUDE.md:
`tlbr` is (4, 2) TL, TR, BR, BL pixels; H maps the board plane (square units) to the image.
"""
import datetime as dt
import json
import subprocess
from pathlib import Path

import chess
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from chess_solver.config import REPO_ROOT
from chess_solver.geometry import point_in_square, project_points
from chess_solver.position import CLASSES

LABELS = list(range(len(CLASSES)))


def square_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Per-square accuracy, macro-F1 over all 13 classes, per-class F1 and the 13x13 confusion (rows = true)."""
    y_true, y_pred = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    f1 = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    return {
        "per_square_acc": float(np.mean(y_true == y_pred)),
        "macro_f1": float(f1.mean()),
        "per_class_f1": {c: float(v) for c, v in zip(CLASSES, f1)},
        "confusion": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def board_metrics(true_boards: np.ndarray, pred_boards: np.ndarray, failed: np.ndarray | None = None) -> dict:
    """(B, 64) boards -> complete-board accuracy, rate of boards with <= 1 error, mean errors per board.

    `failed` (B,) bool marks boards whose detection failed: they count as all 64 squares wrong.
    """
    errors = (np.asarray(true_boards) != np.asarray(pred_boards)).sum(axis=1)
    if failed is not None:
        errors = np.where(np.asarray(failed, bool), 64, errors)
    return {
        "complete_board_acc": float(np.mean(errors == 0)),
        "le1_error_rate": float(np.mean(errors <= 1)),
        "mean_errors_per_board": float(errors.mean()),
        "n_boards": int(len(errors)),
    }


def corner_metrics(true_tlbr: np.ndarray, pred_tlbr: list[np.ndarray | None], threshold_frac: float = 0.02) -> dict:
    """(B, 4, 2) true corners vs predicted (4, 2) or None (failure).

    Error per board = mean corner distance (px) minimised over the 4 cyclic shifts, so orientation does not matter;
    normalised by the true board diagonal. Success = all 4 corners within threshold_frac x diagonal.
    mean_err_px and median_err_norm are over non-failed boards (NaN if none).
    """
    errs_px, errs_norm, ok = [], [], []
    for true, pred in zip(np.asarray(true_tlbr, np.float64), pred_tlbr):
        if pred is None:
            ok.append(False)
            continue
        diag = float(np.linalg.norm(true[2] - true[0]))
        dists = min((np.linalg.norm(np.roll(np.asarray(pred, np.float64), s, axis=0) - true, axis=1)
                     for s in range(4)), key=np.mean)
        errs_px.append(dists.mean())
        errs_norm.append(dists.mean() / diag)
        ok.append(bool(dists.max() <= threshold_frac * diag))
    return {
        "success_rate": float(np.mean(ok)),
        "mean_err_px": float(np.mean(errs_px)) if errs_px else float("nan"),
        "median_err_norm": float(np.median(errs_norm)) if errs_norm else float("nan"),
        "n": len(ok),
    }


def arrow_hit(H_pred: np.ndarray, H_true: np.ndarray, uci: str) -> bool:
    """True if both arrow endpoints (square centres under H_pred) fall inside the true squares under H_true."""
    move = chess.Move.from_uci(uci)
    for sq in (move.from_square, move.to_square):
        pt = project_points(H_pred, [[sq % 8 + 0.5, sq // 8 + 0.5]])[0]
        if not point_in_square(H_true, sq, pt):
            return False
    return True


def git_commit() -> str:
    """Current HEAD hash, or "unknown" outside a git checkout."""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def save_metrics(metrics: dict, experiment: str, cfg: dict) -> Path:
    """Write results/<experiment>/metrics.json with the metrics, config snapshot, git commit and date."""
    out = REPO_ROOT / cfg["paths"]["results"] / experiment / "metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = {"experiment": experiment, "metrics": metrics, "config": cfg, "git_commit": git_commit(),
           "date": dt.datetime.now().isoformat(timespec="seconds")}
    out.write_text(json.dumps(doc, indent=2, default=_jsonable), encoding="utf-8")
    return out
