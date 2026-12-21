"""ChessReD2K loader (format in docs/data.md).

Categories are mapped by **name** (the dataset orders rook before knight). Corners are named relative to
White's view: bottom_left = a1, bottom_right = h1, top_right = h8, top_left = a8 (verified visually in P2 Task 2.2).
Squares without a piece record are empty.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import chess
import numpy as np

from chess_solver.imageio import load_image
from chess_solver.patches import extract_patches
from chess_solver.position import CLASSES

_NAME_TO_CLASS = {
    f"{colour}-{piece}": sym.upper() if colour == "white" else sym
    for colour in ("white", "black")
    for piece, sym in [("pawn", "p"), ("knight", "n"), ("bishop", "b"), ("rook", "r"), ("queen", "q"), ("king", "k")]
}
_CORNER_KEYS = ("bottom_left", "bottom_right", "top_right", "top_left")  # -> a1, h1, h8, a8


@dataclass(eq=False)  # holds arrays: compare by identity (field-wise == on arrays raises)
class Sample:
    image_path: Path
    corners: np.ndarray  # (4, 2) float32, a1, h1, h8, a8 in full-res px
    labels: np.ndarray  # (64,) int64, python-chess square order
    game_id: str
    image_id: str


def load_chessred2k(root: Path) -> dict[str, list[Sample]]:
    """root = data/chessred -> {"train", "val", "test"}: official ChessReD2K split, images with corners only."""
    root = Path(root)
    with open(root / "annotations.json", encoding="utf-8") as f:
        d = json.load(f)
    cat_to_class = {c["id"]: CLASSES.index(_NAME_TO_CLASS[c["name"]]) for c in d["categories"] if c["name"] != "empty"}
    corners = {
        c["image_id"]: np.array([c["corners"][k] for k in _CORNER_KEYS], np.float32) for c in d["annotations"]["corners"]
    }
    labels: dict[int, np.ndarray] = {}
    for p in d["annotations"]["pieces"]:
        if p["image_id"] in corners:
            lab = labels.setdefault(p["image_id"], np.zeros(64, np.int64))
            lab[chess.parse_square(p["chessboard_position"])] = cat_to_class[p["category_id"]]
    images = {i["id"]: i for i in d["images"]}
    out = {}
    for split in ("train", "val", "test"):
        out[split] = [
            Sample(
                image_path=root / images[i]["path"],
                corners=corners[i],
                labels=labels.get(i, np.zeros(64, np.int64)),
                game_id=str(images[i]["game_id"]),
                image_id=str(i),
            )
            for i in d["splits"]["chessred2k"][split]["image_ids"]
            if i in corners
        ]
    return out


def sample_patches(sample: Sample, width: int, height: int, height_factor: float) -> np.ndarray:
    """Load the sample's photo and cut its 64 patches -> (64, height, width, 3) uint8."""
    return extract_patches(load_image(sample.image_path), sample.corners, width, height, height_factor)


def load_own_set(root: Path, splits: tuple[str, ...] = ("finetune", "val", "test")) -> dict[str, list[Sample]]:
    """root = data/own_set -> {split: samples} for the requested splits (finetune, val, test), from splits.json and
    raw/<game>/labels.json. Splits not requested are not read at all.

    Photos marked skip are left out; a non-skipped photo without corners raises ValueError (label it first).
    Corners in labels.json are already a1, h1, h8, a8 in full-res px.
    """
    from chess_solver.position import fen_to_labels  # local: keeps the module's top imports unchanged

    root = Path(root)
    games = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    out = {}
    for split in splits:
        out[split] = []
        for game in games.get(split, []):
            game_dir = root / "raw" / game
            for e in json.loads((game_dir / "labels.json").read_text(encoding="utf-8")):
                if e.get("skip"):
                    continue
                if e.get("corners") is None:
                    raise ValueError(f"{game}/{e['file']}: no corners (not skipped)")
                out[split].append(Sample(
                    image_path=game_dir / e["file"],
                    corners=np.array(e["corners"], np.float32),
                    labels=fen_to_labels(e["fen"]),
                    game_id=game,
                    image_id=f"{game}/{e['file']}",
                ))
    return out
