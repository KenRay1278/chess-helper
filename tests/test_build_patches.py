"""scripts/build_patches.py on a tiny synthetic dataset (no ChessReD needed)."""
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from chess_solver.datasets import Sample
from chess_solver.patches import extract_patches

_spec = importlib.util.spec_from_file_location(
    "build_patches", Path(__file__).resolve().parents[1] / "scripts" / "build_patches.py")
bp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bp)

W, H, HF = 16, 24, 0.5
CORNERS = np.array([[20, 180], [180, 180], [180, 20], [20, 20]], np.float32)  # a1, h1, h8, a8


def _samples(tmp_path: Path, n: int) -> list[Sample]:
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        img = rng.integers(0, 256, (200, 200, 3), dtype=np.uint8)
        path = tmp_path / f"img{i}.png"
        cv2.imwrite(str(path), img)
        labels = rng.integers(0, 13, 64).astype(np.int64)
        out.append(Sample(path, CORNERS.copy(), labels, game_id="g", image_id=str(100 + i)))
    return out


@pytest.mark.parametrize("workers", [0, 2])
def test_build_split_writes_cache(tmp_path, workers):
    samples = _samples(tmp_path, 3)
    n = bp.build_split(samples, tmp_path / "cache", "val", W, H, HF, workers=workers)
    assert n == 192
    p = np.load(tmp_path / "cache" / "val_patches.npy", mmap_mode="r")
    y = np.load(tmp_path / "cache" / "val_labels.npy")
    idx = json.loads((tmp_path / "cache" / "val_index.json").read_text())
    assert p.shape == (192, H, W, 3) and p.dtype == np.uint8
    assert y.dtype == np.int64 and list(y) == [int(v) for s in samples for v in s.labels]
    assert idx[0] == ["100", 0] and idx[64 + 5] == ["101", 5] and len(idx) == 192
    rgb = cv2.cvtColor(cv2.imread(str(samples[1].image_path)), cv2.COLOR_BGR2RGB)
    assert np.array_equal(p[64:128], extract_patches(rgb, CORNERS, W, H, HF))
    assert not list((tmp_path / "cache").glob("*.partial*"))


def test_select_samples_seeded_subset(tmp_path):
    samples = _samples(tmp_path, 6)
    a = bp.select_samples(samples, 3, seed=42)
    assert len(a) == 3 and [s.image_id for s in a] == [s.image_id for s in bp.select_samples(samples, 3, seed=42)]
    assert bp.select_samples(samples, None, seed=42) == samples
    assert len(bp.select_samples(samples, 99, seed=42)) == 6


def test_contact_sheet_shape():
    patches = np.zeros((64, H, W, 3), np.uint8)
    sheet = bp.contact_sheet(patches, np.arange(64) % 13)
    assert sheet.ndim == 3 and sheet.shape[2] == 3
    assert sheet.shape[0] >= 8 * H and sheet.shape[1] >= 8 * W


def test_build_split_own_set(tmp_path):
    from chess_solver.datasets import load_own_set
    from chess_solver.position import fen_to_labels

    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    game = tmp_path / "raw" / "g01"
    game.mkdir(parents=True)
    cv2.imwrite(str(game / "a.png"), np.random.default_rng(1).integers(0, 256, (200, 200, 3), dtype=np.uint8))
    labels = [{"file": "a.png", "ply": 0, "fen": start, "corners": CORNERS.tolist(), "skip": False}]
    (game / "labels.json").write_text(json.dumps(labels))
    (tmp_path / "splits.json").write_text(json.dumps({"finetune": ["g01"], "val": [], "test": []}))

    samples = load_own_set(tmp_path)["finetune"]
    assert bp.build_split(samples, tmp_path / "cache", "finetune", W, H, HF) == 64
    y = np.load(tmp_path / "cache" / "finetune_labels.npy")
    assert np.array_equal(y, fen_to_labels(start))
    assert json.loads((tmp_path / "cache" / "finetune_index.json").read_text())[3] == ["g01/a.png", 3]
    rgb = cv2.cvtColor(cv2.imread(str(game / "a.png")), cv2.COLOR_BGR2RGB)
    assert np.array_equal(np.load(tmp_path / "cache" / "finetune_patches.npy"), extract_patches(rgb, CORNERS, W, H, HF))
