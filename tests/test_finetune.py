"""scripts/finetune.py on tiny synthetic patch caches (CPU, no dataset needed)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("finetune", ROOT / "scripts" / "finetune.py")
ft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ft)


def test_repeats_for_fraction():
    assert ft.repeats_for_fraction(92288, 7744, 0.5) == 12  # 12 x 7744 ~ 92,928 ~ half of each batch
    assert ft.repeats_for_fraction(92288, 7744, 0.25) == 4
    assert ft.repeats_for_fraction(100, 1000, 0.25) == 1  # never fewer than one copy


def _cache(d: Path, splits: dict[str, int], rng) -> None:
    d.mkdir(parents=True)
    for split, boards in splits.items():
        np.save(d / f"{split}_patches.npy", rng.integers(0, 256, (64 * boards, 128, 64, 3), dtype=np.uint8))
        np.save(d / f"{split}_labels.npy", rng.integers(0, 13, 64 * boards).astype(np.int64))


@pytest.mark.parametrize("model", ["cnn", "hog_svm"])
def test_finetune_runs_and_picks_best(tmp_path, monkeypatch, model):
    from chess_solver.cnn import CnnClassifier, build_model

    rng = np.random.default_rng(0)
    _cache(tmp_path / "cr", {"train": 2, "val": 1}, rng)
    _cache(tmp_path / "own", {"finetune": 1, "val": 1}, rng)
    init = tmp_path / "init.pt"
    CnnClassifier(build_model(13, pretrained=False), "cpu").save(init)
    cfg = ft.load_config()
    cfg["paths"] = {**cfg["paths"], "results": str(tmp_path / "results")}
    monkeypatch.setattr(ft, "load_config", lambda: cfg)
    monkeypatch.setattr(ft, "REPO_ROOT", tmp_path)
    monkeypatch.setattr("chess_solver.metrics.REPO_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["finetune.py", "--model", model, "--chessred-patches", "cr", "--own-patches", "own",
                                      "--init", str(init), "--epochs", "1", "--batch-size", "32", "--own-fraction", "0.25",
                                      "0.5", "--out", "m/out" + (".pt" if model == "cnn" else ".joblib"),
                                      "--experiment", "exp"])
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    ft.main()
    m = json.loads((tmp_path / "results" / "exp" / "metrics.json").read_text())["metrics"]
    assert [r["own_fraction"] for r in m["runs"]] == [0.25, 0.5]
    best = max(m["runs"], key=lambda r: r["own_val"]["square"]["macro_f1"])
    assert m["chosen"]["own_fraction"] == best["own_fraction"]
    assert m["own_val"]["board"]["n_boards"] == 1 and m["chessred_val"]["board"]["n_boards"] == 1
    assert (tmp_path / "m" / ("out.pt" if model == "cnn" else "out.joblib")).exists()


def test_finetune_rejects_three_fractions(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["finetune.py", "--model", "cnn", "--own-fraction", "0.1", "0.2", "0.3",
                                      "--experiment", "x"])
    with pytest.raises(SystemExit):
        ft.main()
