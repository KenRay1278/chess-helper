# P1 — App skeleton (no machine learning)

**Goal:** the full user flow works on a phone with manual input: upload photo → tap 4 corners → choose orientation → enter/correct pieces → confirm side to move and castling → engine → arrow on the photo.
Conventions (corner order, orientation `k`, square indexing, classes) are defined in `CLAUDE.md`; every module must follow them.

---

### Task 1.1: Geometry

**Files:** Create `src/chess_solver/geometry.py`, `tests/test_geometry.py`

**Interfaces — Produces:**
- `order_corners(pts: np.ndarray) -> np.ndarray` — any 4 points → `corners_tlbr` (TL, TR, BR, BL).
- `orient_corners(corners_tlbr: np.ndarray, k: int) -> np.ndarray` — returns `[a1, h1, h8, a8]` with `corners[i] = corners_tlbr[(3 - i - k) % 4]`. So k=0: White at image bottom; k=1: White on the right; k=2: White at top; k=3: White on the left.
- `plane_to_image_homography(corners: np.ndarray) -> np.ndarray` (3×3, plane square units → image px).
- `project_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray` (N,2) → (N,2).
- `square_center(H, square: int) -> np.ndarray` (2,); `square_polygon(H, square: int) -> np.ndarray` (4,2); `point_in_square(H, square: int, pt) -> bool`.
- `rotate_labels(labels_k0: np.ndarray, k: int) -> np.ndarray` — labels read with orientation 0 → labels for orientation k (same physical squares).
- `rectify_board(image, corners, square_px: int = 80, margin: float = 0.5) -> np.ndarray` — top-down RGB image, White at bottom, `margin` squares of border.

- [x] **Step 1: Write failing tests**
  - `test_order_corners_shuffled`: points of a rotated, perspective-skewed quad given in random order → TL/TR/BR/BL as expected.
  - `test_orient_corners_k0`: tlbr `[[0,0],[100,0],[100,100],[0,100]]`, k=0 → a1 `(0,100)`, h1 `(100,100)`, h8 `(100,0)`, a8 `(0,0)`.
  - `test_orient_corners_k1`: same, k=1 → a1 `(100,100)` (bottom-right), h1 `(100,0)`.
  - `test_homography_maps_corners`: `project_points(H, [[0,0],[8,0],[8,8],[0,8]])` ≈ the oriented corners (atol 1e-3).
  - `test_square_center_e4`: square-aligned board 800×800 px with k=0 → centre of e4 (square 28) ≈ `(450, 350)`.
  - `test_point_in_square`: centre of every square is inside its own polygon and not in its neighbour's.
  - `test_rotate_labels_matches_geometry`: for random labels and each k, the square whose centre (under `H_k`) is at a given pixel has, in `rotate_labels(l0, k)`, the label that `l0` has for the square whose centre (under `H_0`) is at that same pixel.
  - `test_rectify_board_shape`: `square_px=80, margin=0.5` → shape `(720, 720, 3)`.
- [x] **Step 2:** `python -m pytest tests/test_geometry.py -q` → FAIL (import error).
- [x] **Step 3:** Implement with `cv2.getPerspectiveTransform` / `cv2.perspectiveTransform` / `cv2.warpPerspective`; `point_in_square` via `cv2.pointPolygonTest`.
- [x] **Step 4:** Tests pass.
- [x] **Step 5:** Commit `feat: board geometry and orientation conventions`.

### Task 1.2: Position, FEN, validation

**Files:** Create `src/chess_solver/position.py`, `tests/test_position.py`

**Interfaces — Produces:**
- `CLASSES: list[str] = ["empty","P","N","B","R","Q","K","p","n","b","r","q","k"]`
- `fen_to_labels(fen: str) -> np.ndarray` (64,) int64; `board_to_labels(board: chess.Board) -> np.ndarray`
- `default_castling(labels: np.ndarray) -> str` — rights whose king and rook stand on their home squares (e.g. `"KQkq"`, `"kq"`, `"-"`).
- `build_board(labels: np.ndarray, white_to_move: bool = True, castling: str | None = None) -> chess.Board` (castling `None` → `default_castling`).
- `validate(board: chess.Board) -> list[str]` — empty if valid, else readable reasons (from `board.status()` flags).
- `game_over_reason(board: chess.Board) -> str | None` — `"checkmate"`, `"stalemate"`, `"insufficient material"` or `None`.

- [x] **Step 1: Write failing tests**
  - `test_start_roundtrip`: `build_board(fen_to_labels(chess.STARTING_FEN)).fen() == chess.STARTING_FEN`.
  - `test_default_castling_start` → `"KQkq"`; `test_default_castling_white_king_moved` (king on f1) → `"kq"`.
  - `test_validate_start_ok` → `[]`.
  - `test_validate_missing_white_king` → a message containing `"white king"` (case-insensitive).
  - `test_validate_pawn_on_back_rank` → a message containing `"pawn"`.
  - `test_validate_opponent_in_check`: Black king in check with White to move → message mentions `"check"`.
  - `test_game_over_checkmate`: Fool's mate final position → `"checkmate"`.
- [x] **Step 2:** Run → FAIL. **Step 3:** Implement with python-chess. **Step 4:** Tests pass.
- [x] **Step 5:** Commit `feat: position/FEN building and validation`.

### Task 1.3: Engine wrapper

**Files:** Create `src/chess_solver/engine.py`, `tests/test_engine.py`

**Interfaces — Produces:**
- `@dataclass EngineResult: uci: str; san: str; eval_cp: int | None; mate: int | None; source: str  # "api" | "local"; seconds: float`
- `class EngineError(Exception)`
- `get_best_move(fen: str, cfg: dict) -> EngineResult` — `cfg` is `load_config()["engine"]`. Order: game-over check (raise `EngineError` with the reason, no network call) → API → local Stockfish if `local_path` set → `EngineError` with a readable message.

- [x] **Step 1:** Check the real API format: read https://stockfish.online/docs.php and make one real call for the starting position; note the response JSON (fields such as `success`, `bestmove`, `evaluation`, `mate`, `continuation`, and evaluation units) in `docs/decisions.md`.
- [x] **Step 2: Write failing tests** (mock `requests.get` with `monkeypatch`; no network in tests)
  - `test_api_success`: response `{"success": true, "bestmove": "bestmove e2e4 ponder e7e5", "evaluation": 0.3, "mate": null}` (adjust to the real format from Step 1) → `uci == "e2e4"`, `san == "e4"`, `eval_cp == 30`, `source == "api"`.
  - `test_api_failure_no_local_raises`: `requests.Timeout` and `local_path: None` → `EngineError`.
  - `test_api_success_false_raises`: `{"success": false, "data": "..."}` → `EngineError`.
  - `test_game_over_no_network`: Fool's mate FEN → `EngineError` mentioning `"checkmate"`, and the mocked `requests.get` was never called.
  - `test_falls_back_to_local`: API timeout + a fake local engine (monkeypatch the local call) → `source == "local"`.
- [x] **Step 3:** Run → FAIL. **Step 4:** Implement (`requests.get(url, params={"fen":..., "depth":...}, timeout=...)`; local via `chess.engine.SimpleEngine.popen_uci(path)` with `chess.engine.Limit(time=local_time_s)`). **Step 5:** Tests pass.
- [x] **Step 6:** Commit `feat: engine wrapper with API + local fallback`.

### Task 1.4: Image loading and overlay

**Files:** Create `src/chess_solver/imageio.py`, `src/chess_solver/overlay.py`, `tests/test_imageio.py`, `tests/test_overlay.py`

**Interfaces — Produces:**
- `imageio.load_image(src: str | Path | bytes | BinaryIO) -> np.ndarray` — RGB uint8, EXIF orientation applied (`PIL.ImageOps.exif_transpose`).
- `overlay.draw_move_arrow(image: np.ndarray, H: np.ndarray, uci: str) -> np.ndarray` — new image; arrow from source to destination square centre; thickness and head size scale with image size; high-contrast colour with dark outline.
- `overlay.draw_board_outline(image, corners: np.ndarray, label_a1: bool = True) -> np.ndarray` — polygon + grid lines + an "a1" marker (used to confirm orientation).

- [x] **Step 1: Write failing tests**
  - `test_load_image_applies_exif`: a 40×20 (W×H) JPEG saved in memory with EXIF orientation 6 → loaded shape `(40, 20, 3)`.
  - `test_load_image_rgb_order`: pure red PNG → pixel `(255, 0, 0)`.
  - `test_arrow_does_not_mutate_input` and `test_arrow_marks_both_squares`: on a synthetic 800×800 board (k=0), `"e2e4"` changes pixels at the centres of e2 and e4 and leaves a far square (a8) unchanged.
- [x] **Step 2:** FAIL → **Step 3:** implement → **Step 4:** PASS.
- [x] **Step 5:** Commit `feat: EXIF-aware loading and move arrow overlay`.

### Task 1.5: Streamlit app (manual flow)

**Files:** Create `app/streamlit_app.py`, `app/board_diagram.py`

**Interfaces:**
- Consumes: everything from Tasks 1.1–1.4.
- Produces: `board_diagram.render(labels: np.ndarray, size_px: int) -> PIL.Image` (White at bottom, coordinates a–h/1–8, piece letters or glyphs drawn with PIL; avoid cairosvg on Windows) and `board_diagram.square_at(x: int, y: int, size_px: int) -> int | None`.

App behaviour (single page, steps kept in `st.session_state`, mobile-friendly `layout="centered"`):
1. **Scan:** `st.file_uploader` (jpg/jpeg/png/heic if Pillow supports it; otherwise jpg/png) → `load_image`.
2. **Corners:** photo shown scaled to the display width with `streamlit_image_coordinates`; user taps 4 corners in any order (show tapped points, "Undo", "Reset"); taps scaled back to full-resolution coordinates → `order_corners`.
3. **Orientation:** radio "White at bottom / right / top / left" (k = 0/1/2/3) with `draw_board_outline` preview showing where a1 is.
4. **Review:** tappable board diagram + piece picker (13 options) to set the tapped square; buttons "Empty board", "Starting position"; editable FEN placement field kept in sync; side-to-move radio (default White); castling checkboxes defaulted from `default_castling`; `validate` errors shown and the Analyse button disabled while invalid.
5. **Result:** `get_best_move` with a spinner → photo with `draw_move_arrow`, SAN, evaluation (or mate), engine source and time; "Scan again" resets state. `EngineError` → `st.error` with the message, no crash.

- [x] **Step 1:** Implement `board_diagram.py` with tests in `tests/test_board_diagram.py`: `square_at` of the centre of e4's cell (size 800) → 28; outside the board → `None`.
- [x] **Step 2:** Implement the app.
- [x] **Step 3:** Run locally: `streamlit run app/streamlit_app.py --server.address 0.0.0.0`; test the flow on the laptop with a ChessReD image (tap corners, starting position → arrow appears on a plausible square pair).
- [x] **Step 4 (Ken):** Open `http://<laptop-IP>:8501` on the phone (same Wi-Fi). If it doesn't load, Ken runs in an admin PowerShell: `New-NetFirewallRule -DisplayName "Streamlit 8501" -Direction Inbound -Protocol TCP -LocalPort 8501 -Action Allow`. Ken takes a photo of a board (or of a ChessReD image on the laptop screen) through the uploader and completes the flow. Ask Ken to confirm it worked; note issues in Results.
- [x] **Step 5:** `python -m pytest -q` all pass. Commit `feat: manual end-to-end Streamlit app`; push.

## Results
- Engine API response format: `{"success": true, "evaluation": 0.35, "mate": null, "bestmove": "bestmove e2e4 ponder e7e5", "continuation": "..."}`; evaluation in pawns, `mate` a string when set (details and rate-limit notes in `docs/decisions.md`). The docs page itself returned HTTP 429 and could not be read.
- Engine availability: stockfish.online rate-limits hard (429s minutes apart). A local Stockfish sf_19 (`tools/stockfish/`, gitignored, path in `config.yaml`) works as the fallback: start position → e2e4, +31 cp, 1.6 s.
- Laptop test (ChessReD2K image G019_IMG000, start position, White at the top): 4 corner taps land on the annotated corners; the a1 marker and top-down view match the dataset's a1; tapping the diagram and editing the FEN stay in sync; "no white king" disables Analyse; a 429 shows an error with no crash; Analyse → "White plays e4" with the arrow drawn e2 → e4 on the photo (API answered in 9.4 s).
- Finding: the ChessReD2K corner points are the corners of the 8×8 playing area (not the outer frame).
- Tests: `python -m pytest -q` → 73 passed (after the P1 code review; see below).
- Code review (2026-12-12, reviewer subagent, c736641..6b6d6f7): no Critical issues. 3 Important bugs, each reproduced as a failing test and then fixed: empty FEN field crashed the app; orientation radio dropped every second change; side to move and castling were lost after Result → Edit position. Also fixed: degenerate corner taps (collinear/duplicate) now block Next, stale FEN error cleared, odd API scores → EngineError, unknown python-chess status flags still block analysis, evaluation labelled "White's view" only for the local engine. TDD gaps (engine 429 message, repo-relative local_path, board diagram, app flow) covered with tests that were mutation-checked (each fails on deliberately broken code). Orientation fix also confirmed in the browser.
- Open: castling boxes re-default on every diagram tap (review item 5, needs Ken's call); API evaluation sign convention unconfirmed.
- Phone test (Ken, 2026-12-12): passed — app loaded at http://192.168.100.201:8501 on the phone over Wi-Fi and the full flow worked.
