# P5 — Classical board detection and orientation guess

**Goal:** find the 4 playing-area corners automatically with classical CV (no learned detector), guess the orientation from the classifier output, and make both the app's default path, keeping manual taps as the fallback.
Tune on ChessReD2K **val** only.

---

### Task 5.1: Board detector

**Files:** Create `src/chess_solver/detect_board.py`, `tests/test_detect_board.py`, `tests/synthetic.py` (shared synthetic-board helpers)

**Interfaces — Produces:**
- `@dataclass Detection: corners_tlbr: np.ndarray | None; confidence: float; debug: dict[str, np.ndarray]`
- `detect_board(image: np.ndarray, max_side: int = 1000, min_confidence: float = 0.5, debug: bool = False) -> Detection` — corners are of the **8×8 playing area** (not the wooden frame), in full-resolution pixel coordinates. `confidence` ∈ [0, 1] = fraction of the 81 grid points supported by detected line intersections. Below `min_confidence` → `corners_tlbr = None`. Never raises on valid images.
- `tests/synthetic.py`: `make_board_image(size=(1200, 900), H_noise: float, frame: bool = True, seed: int = 0) -> tuple[np.ndarray, np.ndarray]` returning the image and its true `corners_tlbr`.

Approach (internals and thresholds are the builder's choice, tuned on val): downscale to `max_side` → grayscale, contrast normalisation, blur → Canny → Hough lines → split into two line families by angle → intersections → fit the 9×9 lattice (e.g. RANSAC over pairs of lines from each family, scoring how many intersections land near integer lattice points after warping, then extending to the full 9 lines) → outer corners → scale back to full resolution → `order_corners`. Add `detection.min_confidence` to `config.yaml`.

- [ ] **Step 1: Write failing tests**
  - `test_synthetic_board_detected`: `make_board_image` with mild perspective → corners within 2% of the board diagonal (use `metrics.corner_metrics`, `success_rate == 1.0`).
  - `test_frame_not_confused`: board with a thick wooden-looking frame → corners are the playing-area corners, not the frame.
  - `test_large_image_coordinates`: same board rendered at 4000×3000 → corners correct in full-res coordinates.
  - `test_blank_image_returns_none`: uniform grey 1000×800 → `corners_tlbr is None`, no exception.
  - `test_board_half_outside_frame`: board shifted so half is out of the image → `None` (or confidence below threshold).
- [ ] **Step 2:** FAIL → **Step 3:** implement → **Step 4:** PASS. **Step 5:** Commit `feat: classical chessboard corner detection`.

### Task 5.2: Detection on ChessReD2K val

**Files:** Create `scripts/eval_detection.py`

CLI: `python scripts/eval_detection.py --split val --experiment p5_detection_val [--gallery 30]` → `corner_metrics` vs ground-truth corners, plus classification with detected corners (GT-aligned orientation: choose the cyclic shift closest to GT, as in the metrics) using the P4 CNN: square + board metrics with detection failures counted wrong; median detection time. Saves a gallery of failures and successes to `results/<experiment>/gallery/`.

- [ ] **Step 1:** Implement. **Step 2:** Run on val; inspect the failure gallery; improve the detector; rerun. Keep a short log of what changed and the val success rate after each change (in Results).
- [ ] **Step 3:** Expected output: success rate, mean/median corner error, complete-board accuracy with detected corners. If val success rate is below 50% after reasonable effort, stop and report to Ken with the gallery before continuing (the manual fallback keeps the app usable either way).
- [ ] **Step 4:** Commit `exp: board detection on ChessReD2K val`; push.

### Task 5.3: Orientation guess and app integration

**Files:** Create `src/chess_solver/orientation.py`, `tests/test_orientation.py`; Modify `src/chess_solver/recognize.py`, `tests/test_recognize.py`, `app/streamlit_app.py`

**Interfaces — Produces:**
- `guess_orientation(labels_k0: np.ndarray) -> tuple[int, float]` — returns the k whose relabelling (`rotate_labels(labels_k0, k)`) best puts White's pieces on ranks 1–2 and Black's on ranks 7–8, plus a margin (best score − second best) as confidence.
- `recognize(...)` now: `corners_tlbr is None` → `detect_board` (returns `None` from `recognize` on failure, with the detection attached elsewhere for the UI); `k is None` → `guess_orientation`.

- [ ] **Step 1: Write failing tests**
  - `test_guess_each_orientation`: for each true k*, build `labels_k0` such that `rotate_labels(labels_k0, k*)` is the starting position → guess returns k*.
  - `test_guess_midgame`: a middlegame FEN, same check for all 4 k*.
  - `test_recognize_detection_failure_returns_none`: blank image, `corners_tlbr=None` → `None`.
- [ ] **Step 2:** FAIL → **Step 3:** implement → **Step 4:** PASS.
- [ ] **Step 5:** App: Scan → automatic detection → preview with outline, grid and a1 marker → "Looks right" or "Adjust corners" (manual taps). Detection failure → message + manual taps. Orientation radio preselected from the guess.
- [ ] **Step 6:** Manual check on laptop and phone (Ken) with ChessReD val images and, if available, the own board. Commit `feat: automatic detection + orientation in app`; push.

## Results
- Detector iterations (change → val success rate):
- Val: success rate · mean corner error (px / normalised) · complete-board acc (detected corners):
- Median detection time:
