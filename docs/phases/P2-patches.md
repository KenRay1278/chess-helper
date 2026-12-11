# P2 — Square patches and the ChessReD2K loader

**Goal:** turn any photo + oriented corners into 64 labelled square patches, load ChessReD2K with correct orientation, and cache patch datasets for training.

---

### Task 2.1: Patch extraction

**Files:** Create `src/chess_solver/patches.py`, `tests/test_patches.py`

**Interfaces:**
- Consumes: `geometry.plane_to_image_homography`, `geometry.square_polygon`, `geometry.orient_corners`, `geometry.rotate_labels`.
- Produces: `extract_patches(image: np.ndarray, corners: np.ndarray, width: int = 64, height: int = 128, height_factor: float = 1.0) -> np.ndarray` — shape `(64, height, width, 3)` uint8, row `s` = square `s`.

Crop rule (pins the algorithm; Wölflein & Arandjelović 2021 idea that pieces extend **upward in the image**): for each square, take its image polygon; x-range = polygon x-range padded by 10% of its width each side; bottom = polygon max y; top = polygon min y − `height_factor` × (polygon width). Pad with black where the box leaves the image, then resize to (`width`, `height`) with `cv2.INTER_AREA`.

- [x] **Step 1: Write failing tests**
  - `test_shape_dtype`: synthetic 800×800 board, k=0 → `(64, 128, 64, 3)`, `uint8`.
  - `test_square_content_at_bottom`: paint only e4's polygon red; in patch 28 the lower half has far more red pixels than the upper half, and patch 0 (a1) has no red.
  - `test_orientation_permutation`: `extract_patches(img, orient_corners(c, k))` equals `extract_patches(img, orient_corners(c, 0))[rotate_labels(np.arange(64), k)]` for k = 1, 2, 3.
  - `test_board_at_image_edge`: board touching the top edge with `height_factor=2.0` → still `(64, 128, 64, 3)`, no exception.
- [x] **Step 2:** FAIL → **Step 3:** implement → **Step 4:** PASS.
- [x] **Step 5:** Commit `feat: square patch extraction with upward context`.

### Task 2.2: ChessReD2K loader (orientation verified visually)

**Files:** Create `src/chess_solver/datasets.py`, `tests/test_datasets.py`, `scripts/check_chessred_orientation.py`

**Interfaces — Produces:**
- `@dataclass Sample: image_path: Path; corners: np.ndarray  # (4,2) a1,h1,h8,a8 in full-res px; labels: np.ndarray  # (64,) int64; game_id: str; image_id: str`
- `load_chessred2k(root: Path) -> dict[str, list[Sample]]` — keys `"train"`, `"val"`, `"test"`; official ChessReD2K split; only images with corner annotations. Parsing follows `docs/data.md`.
- `sample_patches(sample: Sample, width: int, height: int, height_factor: float) -> np.ndarray` — loads the image with `load_image` and calls `extract_patches`.

- [x] **Step 1: Write failing tests** (all `@pytest.mark.data`)
  - `test_split_counts`: 1442 / 330 / 306.
  - `test_labels_valid`: every sample has 64 labels in 0–12, exactly one `K` and one `k`, ≤ 32 non-empty.
  - `test_games_disjoint`: no `game_id` appears in two splits.
  - `test_corners_inside_image`: all corners lie within image bounds (± 5 px).
- [x] **Step 2:** FAIL → **Step 3:** implement → **Step 4:** PASS.
- [x] **Step 5: Orientation check.** `scripts/check_chessred_orientation.py` saves 12 train images (mixed viewpoints) to `results/debug/orientation_check/` with `draw_board_outline` and each square's label letter drawn at its centre. Open the PNGs and confirm the letters sit on the real pieces and a1 is a dark square at White's left. If they don't match, fix the corner-name mapping in `datasets.py` and `docs/data.md`, rerun. Note the outcome in Results.
- [x] **Step 6:** Commit `feat: ChessReD2K loader with verified orientation`.

### Task 2.3: Cached patch datasets

**Files:** Create `scripts/build_patches.py`

**Interfaces — Produces:** for a given height factor `hf`, folder `data/patches/chessred2k_hf{hf}/` containing per split: `{split}_patches.npy` (uint8, `(N, 128, 64, 3)`, written as a memmap), `{split}_labels.npy` (int64, `(N,)`), `{split}_index.json` (list of `[image_id, square]` per row). Loaded later with `np.load(..., mmap_mode="r")`.

CLI: `python scripts/build_patches.py --height-factor 1.0 --splits train val test [--max-images N]` (`--max-images` takes the first N images per split in a fixed seeded order, for quick tuning in P3). Uses a process pool; shows a progress bar.

- [x] **Step 1:** Implement.
- [x] **Step 2:** Run with `--max-images 20 --splits val` → prints `val: 1280 patches`; spot-check a saved contact sheet `results/debug/patch_sheet_val.png` (first 64 patches of one image in a grid with labels).
- [x] **Step 3:** Commit `feat: cached patch dataset builder`. (Full builds happen in P3 after the height factor is chosen.)

## Results
- Task 2.1: 7 patch tests pass (incl. orientation permutation for k=1,2,3 and image-edge padding).
- Task 2.2: loader tests pass: splits 1442/330/306, labels valid (one K, one k each), games disjoint, corners inside images.
- Orientation check: 12 train images, one per game (seed 42), in `results/debug/orientation_check/`. Claude checked all 12 (White at the bottom/top/left/right): letters on the pieces, a1 the corner square at the printed a/1 (White's queenside rook there in the opening images). Mapping `bottom_left`=a1 confirmed; no change to `datasets.py` or `docs/data.md`. Ken confirmed the images (2026-12-12).
- Patch sheet looks right: `--max-images 20 --splits val` → `val: 1280 patches` (~2 s with 14 workers, 31 MB). `results/debug/patch_sheet_val.png`: labelled pieces stand at the bottom of their own patch (b6 P, d6 K, a2 R, g2 k, h2 p, f1 r). Expected side effect: some empty squares show a neighbouring piece leaning in from below (c6, e6), the trade-off P3's height-factor choice measures.
