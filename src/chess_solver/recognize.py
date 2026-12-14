"""Recognition pipeline: photo + corners -> 64 patches -> classifier -> labels and probabilities per square.

Corners follow CLAUDE.md: `corners_tlbr` (4, 2) TL, TR, BR, BL in full-resolution px; `k` is the orientation.
Patches are cut from the full-resolution photo. Missing corners are detected (detect_board), a missing k is guessed
from the recognised pieces (guess_orientation).
"""
import time
from dataclasses import dataclass, field

import numpy as np

from chess_solver import geometry
from chess_solver.config import REPO_ROOT
from chess_solver.detect_board import detect_board
from chess_solver.orientation import guess_orientation
from chess_solver.patches import extract_patches


@dataclass(eq=False)
class Recognition:
    corners_tlbr: np.ndarray  # (4, 2) TL, TR, BR, BL
    k: int
    corners: np.ndarray  # (4, 2) a1, h1, h8, a8
    H: np.ndarray  # board plane -> image
    labels: np.ndarray  # (64,) int64
    proba: np.ndarray  # (64, 13)
    timings: dict[str, float] = field(default_factory=dict)  # detect, patches, classify, total (seconds)
    detection_confidence: float | None = None


def load_classifier(cfg: dict, name: str | None = None):
    """name in {"cnn", "hog_svm"} (default cfg["classifier"]["default"]) -> loaded classifier from its cfg path."""
    name = name or cfg["classifier"]["default"]
    if name == "cnn":
        from chess_solver.cnn import CnnClassifier  # torch import only when needed
        return CnnClassifier.load(REPO_ROOT / cfg["classifier"]["cnn_path"])
    if name == "hog_svm":
        from chess_solver.hog_svm import HogSvmClassifier
        return HogSvmClassifier.load(REPO_ROOT / cfg["classifier"]["hog_svm_path"])
    raise ValueError(f"unknown classifier {name!r}")


def recognize(image: np.ndarray, classifier, cfg: dict, corners_tlbr: np.ndarray | None = None,
              k: int | None = None) -> Recognition | None:
    """RGB image (H, W, 3) -> Recognition, or None when corners_tlbr is None and detection finds no board.

    Patches are cut and classified once at k = 0; labels and probabilities are then permuted for k
    (patches at k equal the k = 0 patches permuted by rotate_labels, see test_patches). k = None -> guessed.
    """
    t_det = time.perf_counter()
    confidence = None
    if corners_tlbr is None:
        d = cfg["detection"]
        det = detect_board(image, d["max_side"], d["min_confidence"])
        if det.corners_tlbr is None:
            return None
        corners_tlbr, confidence = det.corners_tlbr, det.confidence
    t0 = time.perf_counter()
    corners_tlbr = np.asarray(corners_tlbr, np.float32)
    p = cfg["patches"]
    patches = extract_patches(image, geometry.orient_corners(corners_tlbr, 0), p["width"], p["height"],
                              p["height_factor"])
    t1 = time.perf_counter()
    proba0 = np.asarray(classifier.predict_proba(patches))
    t2 = time.perf_counter()
    k = guess_orientation(proba0.argmax(axis=1))[0] if k is None else int(k)
    perm = geometry.rotate_labels(np.arange(64), k)
    proba = proba0[perm]
    corners = geometry.orient_corners(corners_tlbr, k)
    return Recognition(corners_tlbr=corners_tlbr, k=k, corners=corners,
                       H=geometry.plane_to_image_homography(corners),
                       labels=proba.argmax(axis=1).astype(np.int64), proba=proba,
                       timings={"detect": t0 - t_det, "patches": t1 - t0, "classify": t2 - t1, "total": t2 - t_det},
                       detection_confidence=confidence)
