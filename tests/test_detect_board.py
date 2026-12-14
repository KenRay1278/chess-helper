import cv2
import numpy as np

from chess_solver.detect_board import detect_board
from chess_solver.metrics import corner_metrics
from synthetic import make_board_image


def _check(img, true_tlbr, **kw):
    det = detect_board(img, **kw)
    assert det.corners_tlbr is not None, f"no board found (confidence {det.confidence:.2f})"
    m = corner_metrics(true_tlbr[None], [det.corners_tlbr])
    assert m["success_rate"] == 1.0, m
    return det


def test_synthetic_board_detected():
    for seed in range(3):
        img, true = make_board_image(H_noise=0.06, frame=False, seed=seed)
        det = _check(img, true)
        assert det.confidence > 0.8


def test_frame_not_confused():
    img, true = make_board_image(H_noise=0.04, frame=True, seed=4)
    _check(img, true)


def test_large_image_coordinates():
    img, true = make_board_image(size=(4000, 3000), H_noise=0.05, frame=True, seed=5)
    _check(img, true)


def test_blank_image_returns_none():
    det = detect_board(np.full((800, 1000, 3), 128, np.uint8))
    assert det.corners_tlbr is None and det.confidence == 0.0


def test_board_half_outside_frame():
    img, true = make_board_image(H_noise=0.03, frame=False, seed=6)
    dx = float(np.ptp(true[:, 0])) / 2 + float(img.shape[1] - true[:, 0].max())  # push half the board out
    shifted = cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, 0]]), (img.shape[1], img.shape[0]))
    det = detect_board(shifted)
    assert det.corners_tlbr is None


def test_debug_images():
    img, _ = make_board_image(seed=7)
    det = detect_board(img, debug=True)
    assert {"edges", "lines"} <= set(det.debug)
