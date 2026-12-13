import numpy as np
import torch

from chess_solver.cnn import CnnClassifier, PatchDataset, build_model


def _patches(n=4, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, 128, 64, 3), dtype=np.uint8)


def test_model_output_shape():
    model = build_model(pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.zeros(2, 3, 224, 112)).shape == (2, 13)


def test_dataset_item():
    ds = PatchDataset(_patches(), np.array([0, 1, 2, 3]), train=True)
    x, y = ds[2]
    assert x.shape == (3, 224, 112) and x.dtype == torch.float32
    assert isinstance(y, int) and y == 2


def test_eval_transform_deterministic():
    ds = PatchDataset(_patches(), np.zeros(4, np.int64), train=False)
    assert torch.equal(ds[1][0], ds[1][0])


def test_proba_rows_sum_to_one():
    clf = CnnClassifier(build_model(pretrained=False), device="cpu")
    p = clf.predict_proba(_patches(5))
    assert p.shape == (5, 13) and np.allclose(p.sum(axis=1), 1, atol=1e-5)
    assert np.array_equal(clf.predict(_patches(5)), p.argmax(axis=1))


def test_save_load_roundtrip(tmp_path):
    clf = CnnClassifier(build_model(pretrained=False), device="cpu")
    clf.save(tmp_path / "m.pt")
    again = CnnClassifier.load(tmp_path / "m.pt", device="cpu")
    x = _patches(3)
    assert np.allclose(clf.predict_proba(x), again.predict_proba(x), atol=1e-6)


def test_predict_uses_eval_mode_after_training_mode():
    model = build_model(pretrained=False)
    clf = CnnClassifier(model, device="cpu")
    model.train()  # train_model flips the shared model back to train mode each epoch
    x = _patches(3)
    p = clf.predict_proba(x)
    assert not model.training and np.allclose(p, clf.predict_proba(x), atol=1e-6)


def test_dataset_pickles_memmap_by_reference(tmp_path):
    import pickle
    arr = np.random.default_rng(0).integers(0, 255, (4, 128, 64, 3), dtype=np.uint8)
    np.save(tmp_path / "p.npy", arr)
    ds = PatchDataset(np.load(tmp_path / "p.npy", mmap_mode="r"), np.arange(4), train=False)
    blob = pickle.dumps(ds)
    assert len(blob) < arr.nbytes / 4
    ds2 = pickle.loads(blob)
    assert torch.equal(ds[2][0], ds2[2][0])
