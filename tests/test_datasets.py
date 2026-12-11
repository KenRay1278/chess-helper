import numpy as np
import pytest

from chess_solver.config import REPO_ROOT, load_config
from chess_solver.position import CLASSES

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def splits():
    from chess_solver.datasets import load_chessred2k

    return load_chessred2k(REPO_ROOT / load_config()["paths"]["chessred"])


def test_split_counts(splits):
    assert {k: len(v) for k, v in splits.items()} == {"train": 1442, "val": 330, "test": 306}


def test_labels_valid(splits):
    K, k = CLASSES.index("K"), CLASSES.index("k")
    for s in (s for split in splits.values() for s in split):
        assert s.labels.shape == (64,) and s.labels.dtype == np.int64
        assert s.labels.min() >= 0 and s.labels.max() <= 12
        assert (s.labels == K).sum() == 1 and (s.labels == k).sum() == 1, s.image_id
        assert (s.labels > 0).sum() <= 32


def test_games_disjoint(splits):
    games = {name: {s.game_id for s in split} for name, split in splits.items()}
    assert not games["train"] & games["val"]
    assert not games["train"] & games["test"]
    assert not games["val"] & games["test"]


def test_corners_inside_image(splits):
    import json

    root = REPO_ROOT / load_config()["paths"]["chessred"]
    with open(root / "annotations.json", encoding="utf-8") as f:
        size = {str(i["id"]): (i["width"], i["height"]) for i in json.load(f)["images"]}
    for s in (s for split in splits.values() for s in split):
        assert s.corners.shape == (4, 2) and s.corners.dtype == np.float32
        assert s.image_path.exists(), s.image_path
        w, h = size[s.image_id]
        assert (s.corners >= -5).all(), s.image_id
        assert (s.corners[:, 0] <= w + 5).all() and (s.corners[:, 1] <= h + 5).all(), s.image_id


def test_sample_patches_shape(splits):
    from chess_solver.datasets import sample_patches

    p = sample_patches(splits["val"][0], 64, 128, 1.0)
    assert p.shape == (64, 128, 64, 3) and p.dtype == np.uint8


def test_first_image_of_each_game_is_start_position(splits):
    # pins the name->class mapping (dataset orders rook before knight) and square parsing
    import chess

    from chess_solver.position import fen_to_labels

    start = fen_to_labels(chess.STARTING_FEN)
    firsts = [s for split in splits.values() for s in split if s.image_path.stem.endswith("_IMG000")]
    assert len(firsts) >= 10
    bad = [s.image_id for s in firsts if not np.array_equal(s.labels, start)]
    assert not bad, bad
