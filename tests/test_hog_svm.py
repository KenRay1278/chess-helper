import numpy as np

from chess_solver.hog_svm import HogSvmClassifier, hog_features


def _synthetic(n=40, seed=0):
    """Class 0: horizontal stripes; class 5: vertical stripes; 64x32 RGB with noise."""
    rng = np.random.default_rng(seed)
    stripes = (np.arange(32) // 4 % 2 * 200).astype(np.uint8)
    horiz = np.repeat(np.repeat(stripes[:, None], 32, axis=1), 2, axis=0)[:64]
    vert = np.repeat(stripes[None, :], 64, axis=0)
    x, y = [], []
    for i in range(n):
        base = horiz if i % 2 == 0 else vert
        img = np.clip(base.astype(int) + rng.integers(0, 40, base.shape), 0, 255).astype(np.uint8)
        x.append(np.stack([img] * 3, axis=-1))
        y.append(0 if i % 2 == 0 else 5)
    return np.stack(x), np.array(y)


def test_hog_features_shape():
    x, _ = _synthetic(4)
    f = hog_features(x)
    assert f.shape[0] == 4 and f.dtype == np.float32


def test_fit_predict_synthetic():
    x, y = _synthetic()
    clf = HogSvmClassifier().fit(x, y)
    pred = clf.predict(x)
    assert pred.shape == (len(x),) and np.mean(pred == y) >= 0.95


def test_proba_shape_13():
    x, y = _synthetic()
    p = HogSvmClassifier().fit(x, y).predict_proba(x)
    assert p.shape == (len(x), 13)
    assert np.allclose(p.sum(axis=1), 1) and np.all(p[:, [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12]] == 0)
    assert np.array_equal(p.argmax(axis=1), HogSvmClassifier().fit(x, y).predict(x))


def test_save_load_roundtrip(tmp_path):
    x, y = _synthetic()
    clf = HogSvmClassifier(alpha=1e-3).fit(x, y)
    clf.save(tmp_path / "m.joblib")
    loaded = HogSvmClassifier.load(tmp_path / "m.joblib")
    assert np.array_equal(loaded.predict(x), clf.predict(x)) and loaded.alpha == 1e-3
