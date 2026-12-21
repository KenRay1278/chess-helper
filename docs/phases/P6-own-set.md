# P6 — Own chess set: collection, labelling, fine-tuning

**Goal:** a labelled photo set of Ken's own chess set, split by game into fine-tune / val / test (test ≥ 50 configurations, separate sessions, frozen first), and both models fine-tuned on ChessReD2K train + own fine-tune data.
Tasks 6.1–6.2 can be done right after P2 so Ken can start photographing while P4–P5 continue.

---

### Task 6.1: Collection protocol and label preparation

**Files:** Create `docs/own_set_protocol.md`, `scripts/own_set_prepare.py`, `src/chess_solver/own_set.py`, `tests/test_own_set.py`, `data/own_set/pgn/` (8 PGN files, gitignored with the rest of `data/` — also copy them to `docs/own_set_pgn/` so they're versioned)

**Interfaces — Produces:**
- `own_set.sort_photos(paths: list[Path]) -> list[Path]` — by EXIF `DateTimeOriginal`, then filename.
- `own_set.photo_fens(pgn_text: str, n_photos: int, skip: list[int] = ()) -> list[str]` — photo 0 = starting position, photo i = position after i plies, skipping ply indices in `skip`; raises `ValueError` if there are more photos than positions.
- Folder layout per game: `data/own_set/raw/<game_id>/` with `game.pgn`, photos, and `labels.json` = list of `{"file", "ply", "fen", "corners": null | [[x,y]×4 as a1,h1,h8,a8], "skip": false}`.
- `data/own_set/splits.json` = `{"finetune": [game_ids], "val": [game_ids], "test": [game_ids]}`.

`docs/own_set_protocol.md` (written for Ken, plain steps):
- 8 games (PGNs chosen by the builder: well-known historical games, 30+ plies each); photograph the starting position, then after **every** ply, ~30 plies per game. Print-friendly move list per game (`own_set_prepare.py --print-moves`).
- One game per session; vary between games: camera height/angle (near top-down to ~40° oblique), side (White's side, Black's side, left, right), lighting (daylight, lamp, evening). Whole board in frame, phone upright, no hands in frame.
- Planned split: games 1–5 → finetune (game 5 → val), games 6–8 → test (≈ 90 photos ≥ 50 required), test games shot on different days/lighting from the others.
- If a photo is bad, retake immediately; if a ply was missed, write the ply number in `notes.txt` in the game folder (becomes `skip`).
- Copy photos to `data/own_set/raw/<game_id>/` (e.g. `g01`…`g08`) and run the prepare script.

- [x] **Step 1: Write failing tests**: `test_photo_fens_start_and_after_e4` (photo 0 = start FEN placement, photo 1 has a pawn on e4 for a game starting 1.e4); `test_photo_fens_too_many_photos_raises`; `test_photo_fens_skip` (skipping ply 2 shifts later photos by one); `test_sort_photos_by_exif` (synthetic JPEGs with EXIF dates out of filename order).
- [x] **Step 2:** FAIL → **Step 3:** implement `own_set.py` and `scripts/own_set_prepare.py --game data/own_set/raw/g01 [--print-moves]` (writes `labels.json`, keeps existing corners if rerun) → **Step 4:** PASS.
- [x] **Step 5:** Write the protocol and the 8 PGNs. Commit `feat: own-set protocol and label preparation`.

### Task 6.2: Corner labelling tool

**Files:** Create `scripts/label_own_set.py` (Streamlit)

Run: `streamlit run scripts/label_own_set.py -- --game data/own_set/raw/g01`. For each photo: show the photo (tappable via `streamlit_image_coordinates`) next to the expected board diagram for its FEN; Ken taps **a1, h1, h8, a8 in that order**; "Copy corners from previous photo" (camera unchanged); "Mark skip"; after 4 taps, show a check view with `draw_board_outline` and every square's expected piece letter drawn at its centre so misalignment or a desynced FEN is visible; Save writes `labels.json`; progress counter and "next unlabelled" navigation.

- [x] **Step 1:** Implement. **Step 2:** Test with 3 ChessReD images placed in a fake game folder with a matching PGN-free `labels.json` (FENs filled from the ChessReD labels). **Step 3:** Commit `feat: own-set corner labelling tool`; tell Ken the tool is ready.

### Task 6.3 (Ken): Collect and label photos — then freeze the test split

- [x] **Step 1 (Ken):** Photograph the 8 games following `docs/own_set_protocol.md`; copy into `data/own_set/raw/g01…g08`.
- [x] **Step 2:** Run `own_set_prepare.py` for each game; Ken labels corners with the tool.
- [x] **Step 3:** Write `data/own_set/splits.json`. Validate: every non-skipped photo has corners; test split ≥ 50 photos; no game in two splits.
- [x] **Step 4: Freeze test.** Compute SHA-256 of each test game's `labels.json` and of the sorted list of test photo file hashes; record them, the split and the photo counts in `docs/decisions.md`. From now on test labels are never edited (P7 checks the hashes).
- [x] **Step 5:** Commit `docs: own-set split frozen`.

### Task 6.4: Own-set loading and fine-tuning

**Files:** Modify `src/chess_solver/datasets.py`, `tests/test_datasets.py`, `scripts/build_patches.py`; Create `scripts/finetune.py`

**Interfaces — Produces:**
- `datasets.load_own_set(root: Path) -> dict[str, list[Sample]]` — keys `"finetune"`, `"val"`, `"test"`; skips `skip: true` photos; `Sample.corners` from labels, `labels` from the FEN.
- `build_patches.py --dataset own` → `data/patches/own_hf{hf}/{split}_*.npy` (same format as ChessReD2K).
- Models: `models/resnet18_finetuned.pt`, `models/hog_svm_finetuned.joblib`.

- [x] **Step 1: Tests:** `test_load_own_set_tmp` (tiny synthetic own-set folder in `tmp_path` with 2 games → correct split sizes, labels from FEN, skipped photos excluded).
- [ ] **Step 2:** Implement loader + patch building ✅ (2026-12-21); own **val** patches built 2026-12-21 (`data/patches/own_hf0.5/`, 31 boards, 1,984 patches); finetune patches wait for g01–g04 labels.
- [x] **Step 3: "Before" numbers (val only):** P4 CNN and P3 HOG+SVM on own **val** → experiment `p6_before_val`.
- [x] **Step 4:** (run 2026-12-22, after the test freeze) `scripts/finetune.py --model cnn|hog_svm`: training data = ChessReD2K train + own finetune split. CNN starts from `models/resnet18_chessred.pt` with a lower learning rate (start 1e-4, ~5 epochs) and own-set patches oversampled (fraction per batch chosen on own val, try at most 2 values). Checkpoint selected by **own val** macro-F1. HOG+SVM retrained on the same mixture with P3's hyperparameters (C may be re-checked on own val). Both report own val and ChessReD2K val. Experiments `p6_finetune_cnn_val`, `p6_finetune_hog_val`.
- [ ] **Step 5:** (config done 2026-12-22; phone check with the real board: Ken, during P7, not a blocker) Set `classifier.cnn_path` / `hog_svm_path` in `config.yaml` to the fine-tuned models; check the app on the phone with the real board (Ken). Commit `exp: own-set fine-tuning`; push.

## Results
- Tasks 6.1–6.2 done 2026-12-13, before P4 (Ken's decision, see decisions). `tests/test_own_set.py`: 8 tests (the 4 planned + `read_skip`, move sheet, prepare-script rerun keeps corners/skip, labelling tool saves corners and skip via AppTest); full suite 115 passed.
- 8 PGNs in `docs/own_set_pgn/` (+ printable `gNN_moves.txt`), all legal in python-chess, 37–87 plies; both queens on the board for all of plies 1–30 in every game; castling O-O in 6 games, O-O-O in g03 (both sides).
- Labelling tool on 3 ChessReD2K **train** images (fake game folder, FENs from the ChessReD labels), photos 1 and 3 on a 1024 px laptop viewport, photo 2 at 375×812 (phone): saved corners vs ChessReD corners, max error 0.21% / 0.40% / 0.23% of the board diagonal (≤ 10 px), mostly from click rounding.
- Photos per game / split counts: g01 31, g02–g04 30 each, g05 31, g06–g08 31 each → finetune 121 · val 31 · test 93 (none skipped). 171 corners tapped by hand, 74 detector pre-fill confirmed.
- Test freeze hashes recorded: **yes** (2026-12-22, `docs/decisions.md`)
- Own val before → after fine-tuning (CNN, HOG+SVM): macro-F1 · complete-board acc: **before** (2026-12-21, g05 = 31 boards, `results/p6_before_val`, `scripts/eval_patches.py`): CNN square acc 0.612, macro-F1 0.258, complete boards 0/31, 24.8 errors/board; HOG+SVM acc 0.534, macro-F1 0.148, 0/31, 29.8 errors/board. CNN finds occupied squares (98.6% of pieces found, 100% of empties kept) and colour (97.8%) but not the piece type: it predicts K/k for most pieces (285 K, 363 k predicted vs 31 each true). → **after** (`results/p6_finetune_cnn_val`, `p6_finetune_hog_val`): CNN square acc 0.991, macro-F1 **0.981**, complete boards **17/31 (0.548)**, ≤1 error 0.903, 0.55 errors/board; HOG+SVM acc 0.659, macro-F1 0.276, 0/31, 21.8 errors/board. CNN runs (own share of each batch): 0.25 → best own-val macro-F1 0.954 (epoch 1), **0.5 → 0.981 (epoch 3, chosen)**, 5 epochs, lr 1e-4, 18.5 min. HOG+SVM (alpha 1e-5, empty-keep 0.3): 0.25 → 0.264, **0.5 → 0.276 (chosen)**. CNN's 17 own-val errors are all on Black pieces (r→b 6, p→empty 6, b→k 3, k→q 2), no colour errors.
- ChessReD2K val after fine-tuning (forgetting check): CNN macro-F1 0.9983 → 0.9989, complete boards 0.985 → 0.979 (325 → 323/330): no forgetting. HOG+SVM 0.771 → 0.721, complete 0.085 → 0.055: it trades ChessReD accuracy for a small own-set gain.
- Labelling tool pre-fill (2026-12-21, Ken's request): "Pre-fill (detector)" suggests P5 detector corners for an unlabelled photo (oriented like the previous labelled photo, "Rotate 90°" to fix), saved only on Save; `corner_source` = `manual` | `prefill_confirmed` per photo; refused for `config.yaml` `own_set.test_games`. Own-board detection check: `results/p6_own_detection_check/` (g01 27/31 correct, detector accepted as is).
- Task 6.4 Steps 1-2 code (2026-12-21): `datasets.load_own_set` (non-skipped photo without corners raises), `build_patches.py --dataset own` → `data/patches/own_hf{hf}/`. Tests on synthetic tmp_path data: `test_load_own_set_tmp` (in `tests/test_own_set.py`, since `test_datasets.py` is all `@data`), `test_build_split_own_set`; full suite 159 passed. Not yet run on real own photos.
