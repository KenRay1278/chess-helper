import json

import numpy as np

from chess_solver import metrics
from chess_solver.geometry import orient_corners, plane_to_image_homography


def test_square_metrics_perfect():
    y = np.arange(13).repeat(3)
    m = metrics.square_metrics(y, y)
    assert m["per_square_acc"] == 1.0 and m["macro_f1"] == 1.0
    assert m["per_class_f1"]["K"] == 1.0 and len(m["confusion"]) == 13


def test_board_metrics_one_error():
    true = np.zeros((2, 64), np.int64)
    pred = true.copy()
    pred[1, 5] = 3
    m = metrics.board_metrics(true, pred)
    assert m["complete_board_acc"] == 0.5 and m["le1_error_rate"] == 1.0
    assert m["mean_errors_per_board"] == 0.5 and m["n_boards"] == 2


def test_board_metrics_failed_counts_wrong():
    true = np.zeros((2, 64), np.int64)
    m = metrics.board_metrics(true, true.copy(), failed=np.array([True, False]))
    assert m["complete_board_acc"] == 0.5 and m["le1_error_rate"] == 0.5


def test_corner_metrics_shift_invariant():
    tlbr = np.array([[[100, 100], [500, 120], [520, 480], [90, 500]]], np.float32)
    m = metrics.corner_metrics(tlbr, [np.roll(tlbr[0], 1, axis=0)])
    assert m["mean_err_px"] < 1e-6 and m["success_rate"] == 1.0 and m["n"] == 1
    m = metrics.corner_metrics(np.concatenate([tlbr, tlbr]), [tlbr[0] + 1, None])
    assert m["success_rate"] == 0.5


def test_arrow_hit():
    tlbr = np.array([[0, 0], [800, 0], [800, 800], [0, 800]], np.float32)
    H = plane_to_image_homography(orient_corners(tlbr, 0))
    assert metrics.arrow_hit(H, H, "e2e4")
    shifted = H @ np.array([[1, 0, 1], [0, 1, 0], [0, 0, 1]], np.float64)  # one file over
    assert not metrics.arrow_hit(shifted, H, "e2e4")


def test_save_metrics(tmp_path):
    cfg = {"paths": {"results": str(tmp_path)}}
    p = metrics.save_metrics({"a": np.float32(0.5)}, "exp1", cfg)
    d = json.loads(p.read_text(encoding="utf-8"))
    assert p == tmp_path / "exp1" / "metrics.json"
    assert d["metrics"]["a"] == 0.5 and "git_commit" in d and "date" in d and d["config"] == cfg
