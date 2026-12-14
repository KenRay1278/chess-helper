"""Orientation guess from recognised pieces: which k puts White at the bottom (ranks 1-2) and Black at the top.

Input: labels (64,) read with orientation k = 0 (CLAUDE.md conventions; classes 1-6 White, 7-12 Black).
"""
import numpy as np

from chess_solver.geometry import rotate_labels

_RANK_OFFSET = np.arange(64) // 8 - 3.5  # -3.5 on rank 1 ... +3.5 on rank 8
_PAWN_WEIGHT = 2.0  # pawns are the most reliable cue
_BACK_RANK = np.isin(np.arange(64) // 8, [0, 7])
_PAWN_ON_BACK_RANK = 50.0  # a pawn can never stand on rank 1 or 8: rules an orientation out (val: 0.80 -> 0.86)


def _score(labels: np.ndarray) -> float:
    labels = np.asarray(labels)
    white, black = (labels >= 1) & (labels <= 6), labels >= 7
    pawn = (labels == 1) | (labels == 7)
    w = np.where(pawn, _PAWN_WEIGHT, 1.0)
    return float((w * (black * _RANK_OFFSET - white * _RANK_OFFSET)).sum() - _PAWN_ON_BACK_RANK * (pawn & _BACK_RANK).sum())


def guess_orientation(labels_k0: np.ndarray) -> tuple[int, float]:
    """-> (k whose relabelling rotate_labels(labels_k0, k) puts White lowest and Black highest,
    margin = best score - second best, in weighted rank units; 0 means no preference)."""
    scores = np.array([_score(rotate_labels(labels_k0, k)) for k in range(4)])
    order = np.argsort(-scores, kind="stable")
    return int(order[0]), float(scores[order[0]] - scores[order[1]])
