import cv2
import numpy as np

from chess_solver import geometry as g
from chess_solver.config import load_config
from chess_solver.position import CLASSES, fen_to_labels
from chess_solver.recognize import recognize

TLBR = np.array([[0, 0], [800, 0], [800, 800], [0, 800]], np.float32)
FEN = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R"


def _painted_board(labels: np.ndarray) -> np.ndarray:
    """Top-down 800x800 image, White at the bottom; each square filled with grey 10 + 15 * label."""
    img = np.zeros((800, 800, 3), np.uint8)
    H = g.plane_to_image_homography(g.orient_corners(TLBR, 0))
    for s in range(64):
        cv2.fillPoly(img, [g.square_polygon(H, s).round().astype(np.int32)], (10 + 15 * int(labels[s]),) * 3)
    return img


class FakeClassifier:
    """Reads the label back from the grey level in the lower part of each patch (the square itself)."""

    def predict_proba(self, patches):
        pix = patches[:, int(patches.shape[1] * 0.85), patches.shape[2] // 2, 0].astype(int)
        return np.eye(len(CLASSES))[np.clip(np.round((pix - 10) / 15).astype(int), 0, 12)]

    def predict(self, patches):
        return self.predict_proba(patches).argmax(1)


def test_recognize_k0_labels():
    labels = fen_to_labels(FEN)
    rec = recognize(_painted_board(labels), FakeClassifier(), load_config(), corners_tlbr=TLBR)
    assert rec.k == 0 and np.array_equal(rec.labels, labels)


def test_recognize_k2_rotated():
    labels = fen_to_labels(FEN)
    rec = recognize(_painted_board(labels), FakeClassifier(), load_config(), corners_tlbr=TLBR, k=2)
    assert np.array_equal(rec.labels, g.rotate_labels(labels, 2))
    assert np.array_equal(rec.proba.argmax(1), rec.labels)
    assert np.allclose(rec.corners, g.orient_corners(TLBR, 2))


def test_recognition_fields():
    rec = recognize(_painted_board(fen_to_labels(FEN)), FakeClassifier(), load_config(), corners_tlbr=TLBR)
    assert rec.proba.shape == (64, 13) and rec.labels.shape == (64,) and rec.labels.dtype == np.int64
    assert {"patches", "classify", "total"} <= set(rec.timings) and rec.H.shape == (3, 3)


def test_recognize_detection_failure_returns_none():
    assert recognize(np.full((800, 1000, 3), 128, np.uint8), FakeClassifier(), load_config()) is None


def test_recognize_uses_detected_corners(monkeypatch):
    from chess_solver import recognize as rec_mod
    from chess_solver.detect_board import Detection

    seen = []
    monkeypatch.setattr(rec_mod, "detect_board", lambda img, *a: seen.append(a) or Detection(TLBR, 0.9))
    labels = fen_to_labels(FEN)
    rec = recognize(_painted_board(labels), FakeClassifier(), load_config(), k=0)
    cfg = load_config()["detection"]
    assert seen == [(cfg["max_side"], cfg["min_confidence"])]
    assert np.array_equal(rec.labels, labels) and rec.detection_confidence == 0.9 and "detect" in rec.timings


def test_recognize_guesses_orientation():
    labels = fen_to_labels(FEN)  # White at the bottom when read with k = 1
    rec = recognize(_painted_board(g.rotate_labels(labels, 3)), FakeClassifier(), load_config(), corners_tlbr=TLBR)
    assert rec.k == 1 and np.array_equal(rec.labels, labels)


def test_recognize_large_photo_full_resolution():
    """Review Focus 2: a 12 MP-class photo with full-resolution corners gives the same labels."""
    labels = fen_to_labels(FEN)
    big = cv2.resize(_painted_board(labels), (3200, 3200), interpolation=cv2.INTER_NEAREST)
    rec = recognize(big, FakeClassifier(), load_config(), corners_tlbr=TLBR * 4)
    assert np.array_equal(rec.labels, labels)
