"""scripts/evaluate.py core on tiny synthetic data: fake classifiers, fake detector, fake engine (no dataset)."""
import importlib.util
from pathlib import Path

import cv2
import numpy as np

from chess_solver import geometry
from chess_solver.config import load_config
from chess_solver.datasets import Sample
from chess_solver.engine import EngineError, EngineResult
from chess_solver.position import fen_to_labels

from synthetic import make_board_image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("evaluate", ROOT / "scripts" / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
MATED = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"


class Truth:
    """Fake classifier that answers with fixed labels (one board per call, k = 0 reading)."""

    def __init__(self, labels):
        self.labels = labels

    def predict_proba(self, patches):
        return np.eye(13)[self.labels[:len(patches)]]


def _samples(tmp_path, n, prefix, fen):
    out = []
    for i in range(n):
        img, tlbr = make_board_image((400, 300), seed=i)
        p = tmp_path / f"{prefix}{i}.png"
        cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        out.append(Sample(p, geometry.orient_corners(tlbr, 0), fen_to_labels(fen), prefix, f"{prefix}/{i}"))
    return out


def fake_engine(fen):
    if fen == MATED:
        raise EngineError("game over")
    return EngineResult("e2e4", "e4", 20, None, "local", 0.1)


def test_evaluate_tiny(tmp_path):
    cfg = load_config()
    cr, own = _samples(tmp_path, 3, "cr", START), _samples(tmp_path, 3, "own", START)
    truth = {s.image_path: geometry.order_corners(s.corners) for s in cr + own}
    paths = iter([s.image_path for s in cr + own])

    def detect(image):  # images are loaded in sample order: first ChessReD photo fails
        p = next(paths)
        return None if p == cr[0].image_path else truth[p]

    fens = {s.image_id: START for s in own}
    fens[own[2].image_id] = MATED
    models = {"perfect": Truth(fen_to_labels(START)), "empty": Truth(np.zeros(64, np.int64))}
    mask = np.array([True, True, False])
    metrics, runs = ev.evaluate({"chessred2k_test": cr, "own_test": own}, models, detect, fake_engine, cfg, fens,
                                {"own_test_unseen": ("own_test", mask)}, cache={}, log_every=0)

    for ts in ("chessred2k_test", "own_test", "own_test_unseen"):
        for m in models:
            for s in ev.SETTINGS:
                assert set(metrics[ts][m][s]) == {"square", "board"}
    p = metrics["chessred2k_test"]["perfect"]
    assert p["gt_corners"]["board"]["complete_board_acc"] == 1.0
    assert np.isclose(p["detected_aligned"]["board"]["complete_board_acc"], 2 / 3)  # failure counts as wrong
    assert metrics["own_test"]["perfect"]["strict"]["board"]["complete_board_acc"] == 1.0
    assert metrics["own_test"]["empty"]["gt_corners"]["board"]["complete_board_acc"] == 0.0
    assert np.isclose(metrics["detection"]["chessred2k_test"]["detected_rate"], 2 / 3)
    assert metrics["orientation"]["own_test"]["perfect"] == {"acc": 1.0, "n": 3}
    assert metrics["unseen_info"]["own_test_unseen"] == {"parent": "own_test", "n": 2, "dropped": 1}
    assert metrics["own_test_unseen"]["perfect"]["gt_corners"]["board"]["n_boards"] == 2
    a = metrics["arrow"]["own_test"]
    assert a["n_valid"] == 2 and a["hit_rate"] == 1.0  # mated position skipped
    assert "chessred2k_test" not in metrics["arrow"]  # no FENs there


def test_aligned_k_and_unseen_mask():
    tlbr = np.array([[0, 0], [8, 0], [8, 8], [0, 8]], np.float32)
    for k in range(4):
        assert ev.aligned_k(tlbr, geometry.orient_corners(tlbr, k)) == k
    a = Sample(Path("a"), tlbr, fen_to_labels(START), "g", "a")
    b = Sample(Path("b"), tlbr, np.zeros(64, np.int64), "g", "b")
    assert ev.unseen_mask([a, b], [a]).tolist() == [False, True]
