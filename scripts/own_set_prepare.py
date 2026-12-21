"""Prepare one own-set game folder: write labels.json (one entry per photo, FEN from game.pgn), or print its move sheet.

Folder: data/own_set/raw/<game_id>/ with game.pgn, the photos, optional notes.txt (missed ply numbers, one per line).
labels.json = [{"file", "ply", "fen", "corners": null | [[x, y] x 4 as a1, h1, h8, a8], "skip": false[, "corner_source": "manual" | "prefill_confirmed"]}, ...]
in shooting order (EXIF time). Rerunning keeps the corners, skip flags and corner_source already set for each file.

Usage: python scripts/own_set_prepare.py --game data/own_set/raw/g01 [--print-moves] [--plies 30]
"""
import argparse
import json
from pathlib import Path

from chess_solver.own_set import list_photos, move_sheet, photo_plies, read_skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--game", type=Path, required=True)
    ap.add_argument("--print-moves", action="store_true", help="print the printable move sheet and exit")
    ap.add_argument("--plies", type=int, default=30, help="plies on the move sheet")
    args = ap.parse_args()
    pgn = (args.game / "game.pgn").read_text(encoding="utf-8")
    if args.print_moves:
        print(move_sheet(pgn, args.plies, title=f"Game {args.game.name}"), end="")
        return

    photos = list_photos(args.game)
    if not photos:
        raise SystemExit(f"no photos (.jpg/.jpeg/.png) in {args.game}")
    notes = args.game / "notes.txt"
    skip = read_skip(notes.read_text(encoding="utf-8")) if notes.exists() else []
    out = args.game / "labels.json"
    old = {e["file"]: e for e in json.loads(out.read_text(encoding="utf-8"))} if out.exists() else {}
    labels = [
        {"file": p.name, "ply": ply, "fen": fen, "corners": old.get(p.name, {}).get("corners"),
         "skip": old.get(p.name, {}).get("skip", False),
         **{k: v for k, v in old.get(p.name, {}).items() if k == "corner_source"}}
        for p, (ply, fen) in zip(photos, photo_plies(pgn, len(photos), skip))
    ]
    out.write_text(json.dumps(labels, indent=1), encoding="utf-8")
    done = sum(e["corners"] is not None or e["skip"] for e in labels)
    print(f"{args.game.name}: {len(labels)} photos (plies {labels[0]['ply']}-{labels[-1]['ply']}, "
          f"skipped plies {skip or 'none'}), {done} already labelled -> {out}")


if __name__ == "__main__":
    main()
