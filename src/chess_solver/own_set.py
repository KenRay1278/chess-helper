"""Own chess set: photo order and the FEN of each photo, from the game's PGN (protocol: docs/own_set_protocol.md).

Photo i is the position after the i-th kept ply: ply 0 = starting position, and plies listed in `skip`
(missed photos, from the game's notes.txt) are left out.
"""
import io
import re
from pathlib import Path

import chess.pgn
from PIL import Image

PHOTO_EXTS = {".jpg", ".jpeg", ".png"}


def _game(pgn_text: str) -> chess.pgn.Game:
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None or game.errors:
        raise ValueError(f"unreadable PGN: {game.errors if game else 'no game'}")
    return game


def photo_plies(pgn_text: str, n_photos: int, skip=()) -> list[tuple[int, str]]:
    """(ply, full FEN) for photos 0..n_photos-1. Raises ValueError if there are more photos than positions."""
    board = _game(pgn_text).board()
    positions = [board.fen()]
    for move in _game(pgn_text).mainline_moves():
        board.push(move)
        positions.append(board.fen())
    kept = [(ply, fen) for ply, fen in enumerate(positions) if ply not in set(skip)]
    if n_photos > len(kept):
        raise ValueError(f"{n_photos} photos but only {len(kept)} positions (PGN plies minus skipped)")
    return kept[:n_photos]


def photo_fens(pgn_text: str, n_photos: int, skip=()) -> list[str]:
    """Full FEN of each photo (photo 0 = starting position)."""
    return [fen for _, fen in photo_plies(pgn_text, n_photos, skip)]


def _photo_date(path: Path) -> str | None:
    """EXIF DateTimeOriginal (or DateTime) as 'YYYY:MM:DD HH:MM:SS', None if absent."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            return exif.get_ifd(0x8769).get(36867) or exif.get(306)
    except OSError:
        return None


def sort_photos(paths: list[Path]) -> list[Path]:
    """By EXIF capture time, then filename; photos without a date go last (by filename)."""
    keyed = [(_photo_date(Path(p)), Path(p).name, Path(p)) for p in paths]
    return [p for d, n, p in sorted(keyed, key=lambda t: (t[0] is None, t[0] or "", t[1]))]


def read_skip(notes_text: str) -> list[int]:
    """notes.txt -> missed ply numbers: the integers on each line, ignoring anything after '#'."""
    return [int(n) for line in notes_text.splitlines() for n in re.findall(r"\d+", line.split("#")[0])]


def move_sheet(pgn_text: str, n_plies: int = 30, title: str = "") -> str:
    """Printable move list: one numbered ply per line with the photo to take after it (photo number = ply).

    `title` (e.g. the game id) is put before the players' names on the first line.
    """
    game = _game(pgn_text)
    h = game.headers
    players = f"{h.get('White', '?')} - {h.get('Black', '?')}, {h.get('Site', '?')} {h.get('Date', '?')[:4]}"
    lines = [(f"{title}: " if title else "") + players,
             f"{h.get('Event', '')}".strip(), "",
             "Set up the starting position, then tick each line as you go.", "",
             "[ ] start position             -> photo 0"]
    board = game.board()
    for ply, move in enumerate(game.mainline_moves(), start=1):
        if ply > n_plies:
            break
        san = board.san(move)
        text = f"{board.fullmove_number}. {san}" if board.turn == chess.WHITE else f"{board.fullmove_number}. ...{san}"
        board.push(move)
        lines.append(f"[ ] {text:<26} -> photo {ply}")
    lines += ["", f"Stop here: {n_plies + 1} photos (photo 0 to photo {n_plies})."]
    return "\n".join(lines) + "\n"


def list_photos(game_dir: Path) -> list[Path]:
    """Photos in a game folder, in shooting order."""
    return sort_photos([p for p in Path(game_dir).iterdir() if p.suffix.lower() in PHOTO_EXTS])
