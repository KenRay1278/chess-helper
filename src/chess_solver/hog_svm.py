"""HOG + linear SVM (hinge loss, trained with SGD) square classifier: the classical baseline.

Input patches: (N, H, W, 3) uint8 RGB (see patches.extract_patches). Output labels are class indices 0..12.
"""
from pathlib import Path

import cv2
import joblib
import numpy as np
from skimage.feature import hog
from sklearn.linear_model import SGDClassifier

from chess_solver.position import CLASSES

DEFAULT_HOG = {"pixels_per_cell": 8, "cells_per_block": 2, "orientations": 9}


def hog_features(patches: np.ndarray, pixels_per_cell: int = 8, cells_per_block: int = 2,
                 orientations: int = 9) -> np.ndarray:
    """(N, H, W, 3) uint8 RGB -> (N, D) float32 HOG descriptors of the grayscale patches."""
    return np.stack([
        hog(cv2.cvtColor(np.asarray(p), cv2.COLOR_RGB2GRAY), orientations=orientations,
            pixels_per_cell=(pixels_per_cell,) * 2, cells_per_block=(cells_per_block,) * 2,
            block_norm="L2-Hys", feature_vector=True)
        for p in patches
    ]).astype(np.float32)


class HogSvmClassifier:
    """Linear SVM on HOG features: SGDClassifier(loss="hinge", class_weight="balanced", average=True).

    No feature scaler: HOG is already L2-Hys normalised, and scaling slowed convergence and lowered val macro-F1
    (decision 2026-12-13). `alpha` is the L2 regularisation strength (larger = stronger, roughly 1 / (C * n)).

    predict_proba is a softmax over the SVM decision values (not calibrated probabilities): it keeps the argmax
    equal to predict and gives the 13 columns the app expects; classes absent from training get probability 0.
    """

    def __init__(self, alpha: float = 1e-4, hog_params: dict | None = None):
        self.alpha = alpha
        self.hog_params = {**DEFAULT_HOG, **(hog_params or {})}
        self.model = SGDClassifier(loss="hinge", alpha=alpha, class_weight="balanced", n_jobs=-1, random_state=42,
                                   average=True)

    def features(self, patches: np.ndarray) -> np.ndarray:
        return hog_features(patches, **self.hog_params)

    def fit(self, patches: np.ndarray, labels: np.ndarray, features: np.ndarray | None = None) -> "HogSvmClassifier":
        """Train on patches (N, H, W, 3) and labels (N,); pass precomputed `features` to skip HOG."""
        self.model.fit(self.features(patches) if features is None else features, np.asarray(labels))
        return self

    def predict(self, patches: np.ndarray, features: np.ndarray | None = None) -> np.ndarray:
        """(N, H, W, 3) -> labels (N,) int64."""
        return self.model.predict(self.features(patches) if features is None else features).astype(np.int64)

    def predict_proba(self, patches: np.ndarray, features: np.ndarray | None = None) -> np.ndarray:
        """(N, H, W, 3) -> (N, 13) softmax of decision values; untrained classes are 0."""
        scores = self.model.decision_function(self.features(patches) if features is None else features)
        if scores.ndim == 1:  # binary problem: one score, positive = classes_[1]
            scores = np.stack([-scores, scores], axis=1)
        e = np.exp(scores - scores.max(axis=1, keepdims=True))
        proba = np.zeros((len(scores), len(CLASSES)))
        proba[:, self.model.classes_] = e / e.sum(axis=1, keepdims=True)
        return proba

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "HogSvmClassifier":
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"{path} does not hold a {cls.__name__}")
        return obj
