"""scripts/train_hog_svm.py row selection (no dataset needed)."""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "train_hog_svm", Path(__file__).resolve().parents[1] / "scripts" / "train_hog_svm.py")
th = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(th)


def test_train_rows_keeps_pieces_thins_empties_subset():
    labels = np.zeros(64 * 10, np.int64)
    labels[::4] = 3  # a quarter are pieces
    all_rows = th.train_rows(labels, 5, 1.0, 42)
    thin = th.train_rows(labels, 5, 0.3, 42)
    assert len(all_rows) == 5 * 64 and np.all(np.diff(all_rows) > 0)
    assert np.all(np.isin(thin, all_rows))  # same images, so precomputed features can be indexed
    assert np.sum(labels[thin] != 0) == np.sum(labels[all_rows] != 0)  # every piece kept
    n_empty = np.sum(labels[thin] == 0)
    assert 0.15 * 240 < n_empty < 0.45 * 240
