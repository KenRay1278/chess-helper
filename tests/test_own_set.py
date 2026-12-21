"""Own-set label preparation: photo order, FEN per photo, move sheets (synthetic data, no dataset needed)."""
import json
import subprocess
import sys
from pathlib import Path

import chess
import numpy as np
import pytest
from PIL import Image

from chess_solver.own_set import move_sheet, photo_fens, read_skip, sort_photos

ROOT = Path(__file__).resolve().parents[1]
PGN = '[White "A"]\n[Black "B"]\n\n1.e4 e5 2.Nf3 Nc6 3.Bb5 a6 *\n'  # 6 plies -> 7 positions


def test_photo_fens_start_and_after_e4():
    fens = photo_fens(PGN, 2)
    assert fens[0].split()[0] == chess.Board().board_fen()
    assert chess.Board(fens[1]).piece_at(chess.E4) == chess.Piece(chess.PAWN, chess.WHITE)
    assert chess.Board(fens[1]).turn == chess.BLACK


def test_photo_fens_too_many_photos_raises():
    assert len(photo_fens(PGN, 7)) == 7
    with pytest.raises(ValueError):
        photo_fens(PGN, 8)


def test_photo_fens_skip():
    full = photo_fens(PGN, 7)
    skipped = photo_fens(PGN, 6, skip=[2])  # no photo after ply 2 (1...e5)
    assert skipped[:2] == full[:2]
    assert skipped[2:] == full[3:]


def _jpeg(path: Path, date: str) -> Path:
    exif = Image.Exif()
    exif.get_ifd(0x8769)[36867] = date  # DateTimeOriginal
    Image.new("RGB", (8, 8)).save(path, exif=exif)
    return path


def test_sort_photos_by_exif(tmp_path):
    a = _jpeg(tmp_path / "IMG_0003.jpg", "2026:12:13 10:00:01")
    b = _jpeg(tmp_path / "IMG_0001.jpg", "2026:12:13 10:00:03")
    c = _jpeg(tmp_path / "IMG_0002.jpg", "2026:12:13 10:00:02")
    d = tmp_path / "IMG_0000.png"  # no EXIF date: goes last
    Image.new("RGB", (8, 8)).save(d)
    assert sort_photos([b, d, c, a]) == [a, c, b, d]


def test_read_skip_ignores_comments():
    assert read_skip("12\n# forgot one\n 17  # blurry, missed\n\n") == [12, 17]


def test_move_sheet_lines():
    sheet = move_sheet(PGN, n_plies=4)
    assert "photo 0" in sheet  # starting position
    assert "1. e4" in sheet and "1. ...e5" in sheet and "2. Nf3" in sheet and "2. ...Nc6" in sheet
    assert "3. Bb5" not in sheet  # only the first n_plies
    assert [ln for ln in sheet.splitlines() if ln.startswith("[ ]")][-1].endswith("photo 4")


def test_prepare_script_keeps_corners(tmp_path):
    game = tmp_path / "g01"
    game.mkdir()
    (game / "game.pgn").write_text(PGN)
    for i in range(3):
        _jpeg(game / f"IMG_{i}.jpg", f"2026:12:13 10:00:0{i}")
    run = [sys.executable, str(ROOT / "scripts" / "own_set_prepare.py"), "--game", str(game)]
    subprocess.run(run, check=True, capture_output=True)
    labels = json.loads((game / "labels.json").read_text())
    assert [e["file"] for e in labels] == ["IMG_0.jpg", "IMG_1.jpg", "IMG_2.jpg"]
    assert [e["ply"] for e in labels] == [0, 1, 2]
    assert all(e["corners"] is None and e["skip"] is False for e in labels)
    labels[1]["corners"] = np.arange(8.0).reshape(4, 2).tolist()
    labels[2]["skip"] = True
    (game / "labels.json").write_text(json.dumps(labels))
    (game / "notes.txt").write_text("1\n")  # ply 1 was missed: photos 1, 2 are after plies 2, 3
    subprocess.run(run, check=True, capture_output=True)
    again = json.loads((game / "labels.json").read_text())
    assert [e["ply"] for e in again] == [0, 2, 3]
    assert again[1]["corners"] == labels[1]["corners"] and again[2]["skip"] is True


def test_label_tool_saves_corners(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    game = tmp_path / "g01"
    game.mkdir()
    Image.new("RGB", (400, 300), (120, 120, 120)).save(game / "a.jpg")
    Image.new("RGB", (400, 300), (90, 90, 90)).save(game / "b.jpg")
    fens = photo_fens(PGN, 2)
    (game / "labels.json").write_text(json.dumps(
        [{"file": f, "ply": i, "fen": fens[i], "corners": None, "skip": False} for i, f in enumerate(["a.jpg", "b.jpg"])]))
    monkeypatch.setattr(sys, "argv", ["label_own_set.py", "--game", str(game)])
    at = AppTest.from_file(str(ROOT / "scripts" / "label_own_set.py"), default_timeout=30).run()
    assert not at.exception
    at.session_state["taps"] = [(50.0, 250.0), (350.0, 250.0), (350.0, 50.0), (50.0, 50.0)]
    at.run()
    next(b for b in at.button if b.label == "Save").click().run()
    assert not at.exception
    saved = json.loads((game / "labels.json").read_text())
    assert saved[0]["corners"] == [[50.0, 250.0], [350.0, 250.0], [350.0, 50.0], [50.0, 50.0]]
    assert saved[0]["corner_source"] == "manual"
    assert saved[1]["corners"] is None
    assert at.session_state["idx"] == 1  # moved on to the next unlabelled photo
    next(b for b in at.button if b.label == "Mark skip").click().run()
    assert json.loads((game / "labels.json").read_text())[1]["skip"] is True


def test_load_own_set_tmp(tmp_path):
    import json

    import numpy as np
    from chess_solver.datasets import load_own_set
    from chess_solver.position import fen_to_labels

    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    e4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    c = [[0, 100], [100, 100], [100, 0], [0, 0]]
    games = {
        "g01": [{"file": "a.jpg", "ply": 0, "fen": start, "corners": c, "skip": False},
                {"file": "b.jpg", "ply": 1, "fen": e4, "corners": None, "skip": True},
                {"file": "c.jpg", "ply": 2, "fen": e4, "corners": c, "skip": False}],
        "g06": [{"file": "d.jpg", "ply": 0, "fen": start, "corners": c, "skip": False}],
    }
    for g, labels in games.items():
        (tmp_path / "raw" / g).mkdir(parents=True)
        (tmp_path / "raw" / g / "labels.json").write_text(json.dumps(labels))
    (tmp_path / "splits.json").write_text(json.dumps({"finetune": ["g01"], "val": [], "test": ["g06"]}))

    d = load_own_set(tmp_path)
    assert {k: len(v) for k, v in d.items()} == {"finetune": 2, "val": 0, "test": 1}
    s = d["finetune"][1]
    assert s.image_id == "g01/c.jpg" and s.image_path == tmp_path / "raw" / "g01" / "c.jpg"
    assert np.array_equal(s.labels, fen_to_labels(e4)) and s.corners.dtype == np.float32
    assert s.corners.shape == (4, 2)

    assert list(load_own_set(tmp_path, ("test",))) == ["test"]
    games["g01"][1]["skip"] = False  # unlabelled, not skipped -> error
    (tmp_path / "raw" / "g01" / "labels.json").write_text(json.dumps(games["g01"]))
    with pytest.raises(ValueError, match="b.jpg"):
        load_own_set(tmp_path)
    assert len(load_own_set(tmp_path, ("test",))["test"]) == 1  # unrequested splits are not read


TLBR = np.array([[60, 40], [340, 40], [340, 260], [60, 260]], np.float32)


def _tool(tmp_path, monkeypatch, game_name, calls):
    """Labelling tool on a 2-photo fake game with a fake detector that records its calls."""
    from streamlit.testing.v1 import AppTest

    import chess_solver.detect_board as db

    def fake_detect(image, *a, **k):
        calls.append(image.shape)
        return db.Detection(TLBR.copy(), 1.0)

    monkeypatch.setattr(db, "detect_board", fake_detect)
    game = tmp_path / game_name
    game.mkdir()
    for f in ("a.jpg", "b.jpg"):
        Image.new("RGB", (400, 300), (120, 120, 120)).save(game / f)
    fens = photo_fens(PGN, 2)
    (game / "labels.json").write_text(json.dumps(
        [{"file": f, "ply": i, "fen": fens[i], "corners": None, "skip": False} for i, f in enumerate(["a.jpg", "b.jpg"])]))
    monkeypatch.setattr(sys, "argv", ["label_own_set.py", "--game", str(game)])
    return game, AppTest.from_file(str(ROOT / "scripts" / "label_own_set.py"), default_timeout=30).run()


def test_label_tool_prefill_needs_save_and_records_source(tmp_path, monkeypatch):
    from chess_solver.geometry import orient_corners

    calls = []
    game, at = _tool(tmp_path, monkeypatch, "g01", calls)
    next(b for b in at.button if b.label == "Pre-fill (detector)").click().run()
    assert not at.exception and len(calls) == 1
    assert json.loads((game / "labels.json").read_text())[0]["corners"] is None  # suggestion only, not saved
    next(b for b in at.button if b.label == "Save").click().run()
    saved = json.loads((game / "labels.json").read_text())[0]
    assert saved["corner_source"] == "prefill_confirmed"
    assert np.allclose(saved["corners"], orient_corners(TLBR, 0), atol=0.05)


def test_label_tool_refuses_prefill_for_test_game(tmp_path, monkeypatch):
    from chess_solver.config import load_config

    test_game = load_config()["own_set"]["test_games"][0]
    calls = []
    _, at = _tool(tmp_path, monkeypatch, test_game, calls)
    btn = next(b for b in at.button if b.label == "Pre-fill (detector)")
    assert btn.disabled
    with pytest.raises(Exception, match="disabled"):  # a user cannot press it
        btn.click()
    assert not at.exception and calls == [] and not at.session_state["taps"]
