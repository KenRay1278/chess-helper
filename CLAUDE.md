# CLAUDE.md — AR Chess Assistant

Computer Vision final project (BINUS COMP7116001, AOL). A phone photo of a physical chessboard → recognised position → user correction → best move from a chess engine → arrow drawn on the real board in the photo.

## Read first, every session
1. `ROADMAP.md`: find the first phase/task not ticked. That is the work.
2. The phase file in `docs/phases/` for that phase. Follow its tasks in order and tick each `- [ ]` step as you finish it.
3. `docs/specs/2026-12-11-ar-chess-assistant-design.md` (the design) and `docs/decisions.md` (decisions log) when a task refers to them or something is unclear.

## Hard rules
- **Stop and ask Ken** before making any decision that changes behaviour or results and isn't written in the docs. Don't invent one. Record the answer in `docs/decisions.md`.
- **Never tune, select or debug on test splits.** Test splits are ChessReD2K `test` and the own-set `test`. They are used only in Phase 7 (`scripts/evaluate.py`). Use `val` for all choices.
- Recognition metrics are always measured **before** manual correction.
- Never commit `data/`, `models/`, raw photos, or anything larger than ~5 MB. `results/` figures, JSON and markdown are committed.
- A task is done only when its verification command has actually been run and shows the expected output. Paste the key numbers into the phase file's "Results" section.
- When a phase finishes: tick it in `ROADMAP.md`, append any decisions to `docs/decisions.md`, commit.
- **Experiment story (for Ken's slides):** whenever a run produces a number (metrics, counts, timings, a before/after), append it to `docs/experiment_story.md` in the same commit: a new or extended chapter in chronological order, with what was tried, the numbers (a table when comparing), what they mean in one "Slide line", and the `results/` source. Never rewrite earlier numbers; if one was wrong, correct it there and say so.

## Environment (Windows laptop, RTX 5050)
- Conda env `chess-solver`, Python 3.11: `conda activate chess-solver`.
- PyTorch must be a CUDA 12.8+ build (RTX 50-series / Blackwell):
  `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`
  Error "no kernel image is available for execution on the device" = wrong build.
- Package installed editable: `pip install -e .` (code in `src/chess_solver/`).
- Tests: `python -m pytest -q`. Run the app: `streamlit run app/streamlit_app.py --server.address 0.0.0.0`.
- Paths contain spaces (`C:\Kenneth\BINUS\Semester 5\...`): always quote paths; use `pathlib` in code.

## Repo layout
```
CLAUDE.md  ROADMAP.md  README.md  config.yaml  pyproject.toml  requirements.txt
src/chess_solver/   config.py geometry.py imageio.py position.py engine.py overlay.py
                    patches.py datasets.py metrics.py hog_svm.py cnn.py
                    recognize.py detect_board.py orientation.py
app/streamlit_app.py
scripts/            inspect_chessred.py build_patches.py train_hog_svm.py train_cnn.py
                    eval_detection.py own_set_prepare.py label_own_set.py finetune.py
                    evaluate.py make_figures.py
tests/              test_<module>.py
data/   (gitignored) chessred/  patches/  own_set/
models/ (gitignored)
results/            <experiment>/metrics.json, figures, summary.md
docs/               decisions.md data.md own_set_protocol.md specs/ phases/
```

## Conventions (all modules must agree)
- **Images** in memory are RGB `np.uint8` arrays (H, W, 3). Load with `chess_solver.imageio.load_image` (applies EXIF rotation). OpenCV calls convert BGR↔RGB explicitly.
- **Points** are `(x, y)` pixel coordinates as `np.float32`. NumPy indexing is `img[y, x]`.
- **Unoriented corners** (from detection or taps): shape (4, 2), order **top-left, top-right, bottom-right, bottom-left** in the image (`corners_tlbr`).
- **Oriented corners**: shape (4, 2), order **a1, h1, h8, a8** (`corners`). Produced by `geometry.orient_corners(corners_tlbr, k)`.
- **Orientation `k`** ∈ {0, 1, 2, 3}: k = 0 means White's side is at the image bottom (a1 = bottom-left). Each +1 rotates the board labelling 90° (defined once in `geometry.orient_corners`; everything else calls it).
- **Board plane** coordinates in square units: a1 corner (0, 0), h1 (8, 0), h8 (8, 8), a8 (0, 8). Square `s` (python-chess index, a1 = 0 … h8 = 63) has file `s % 8`, rank `s // 8`, centre `(file + 0.5, rank + 0.5)`.
- **Homography `H`** maps board plane → image: `H = geometry.plane_to_image_homography(corners)`.
- **Classes**: `position.CLASSES = ["empty","P","N","B","R","Q","K","p","n","b","r","q","k"]` (index 0–12; uppercase = White). A board is `labels: np.ndarray` shape (64,), int64, indexed by square.
- **Patches**: `(64, PATCH_H, PATCH_W, 3)` uint8 RGB, row `s` = square `s`. Sizes and `height_factor` come from `config.yaml`.
- **Classifiers** expose `predict(patches: np.ndarray) -> np.ndarray` (labels, shape (N,)) and `predict_proba(patches) -> np.ndarray` (N, 13).
- Config is read with `chess_solver.config.load_config()` (returns a dict from `config.yaml`); no hard-coded paths in modules.

## Style
- Type hints on public functions; short docstrings stating input/output shapes and coordinate conventions.
- Pure functions in `src/`; scripts in `scripts/` handle argparse, file I/O and logging.
- Tests use small synthetic data (no dataset needed) unless marked `@pytest.mark.data` (skipped when `data/` is missing).
- Seeds fixed (`seed: 42` in config) for training and sampling.
- Every script that produces numbers writes `results/<experiment>/metrics.json` (with config snapshot, git commit hash, date) and prints a one-line summary.

## Git
- Commit at the end of every task with a clear message (`feat:`, `fix:`, `exp:` for experiments, `docs:`).
- Push to GitHub at the end of each phase.
- Do not add Co-Authored-By or Generated-with lines to commit messages.