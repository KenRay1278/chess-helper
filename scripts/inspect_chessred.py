"""Print the structure of the ChessReD annotation JSON (see docs/data.md).

Usage: python scripts/inspect_chessred.py [--annotations PATH]
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from chess_solver.config import REPO_ROOT, load_config


def main() -> None:
    cfg = load_config()
    default = REPO_ROOT / cfg["paths"]["chessred"] / "annotations.json"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", type=Path, default=default)
    args = ap.parse_args()

    with open(args.annotations, encoding="utf-8") as f:
        d = json.load(f)

    print("Top-level keys:", list(d))
    print("info:", d["info"])

    print("\nCategories (id -> name):")
    for c in d["categories"]:
        print(f"  {c['id']:2d} -> {c['name']}")

    images = d["images"]
    print(f"\nimages: {len(images)} records, keys {list(images[0])}")
    print("  resolutions:", dict(Counter((i["width"], i["height"]) for i in images)))
    print("  cameras:", dict(Counter(i["camera"] for i in images)))

    pieces, corners = d["annotations"]["pieces"], d["annotations"]["corners"]
    print(f"\nannotations.pieces: {len(pieces)} records, keys {list(pieces[0])}")
    print("  position stored as 'chessboard_position' (algebraic, e.g. 'a8'); bbox = [x, y, w, h]")
    print(f"annotations.corners: {len(corners)} records, keys {list(corners[0])}")
    print("  corner names:", sorted(corners[0]["corners"]), "(named relative to White's view)")

    print("\nSplits:")
    for name, s in d["splits"].items():
        if name == "chessred2k":
            continue
        print(f"  {name}: {s['n_samples']} images")
    c2k = d["splits"]["chessred2k"]
    counts = [c2k[k]["n_samples"] for k in ("train", "val", "test")]
    print("  ChessReD2K train/val/test:", " / ".join(map(str, counts)))
    print("  matches official 1442 / 330 / 306:", counts == [1442, 330, 306])

    ex_id = c2k["train"]["image_ids"][0]
    example = {
        "image": next(i for i in images if i["id"] == ex_id),
        "corners": next(c for c in corners if c["image_id"] == ex_id),
        "pieces": [p for p in pieces if p["image_id"] == ex_id],
    }
    print(f"\nExample record (ChessReD2K train image id {ex_id}):")
    print(json.dumps(example, indent=1))


if __name__ == "__main__":
    main()
