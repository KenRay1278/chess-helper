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

- [x] **Step 1: Write failing tests**
  - `test_synthetic_board_detected`: `make_board_image` with mild perspective → corners within 2% of the board diagonal (use `metrics.corner_metrics`, `success_rate == 1.0`).
  - `test_frame_not_confused`: board with a thick wooden-looking frame → corners are the playing-area corners, not the frame.
  - `test_large_image_coordinates`: same board rendered at 4000×3000 → corners correct in full-res coordinates.
  - `test_blank_image_returns_none`: uniform grey 1000×800 → `corners_tlbr is None`, no exception.
  - `test_board_half_outside_frame`: board shifted so half is out of the image → `None` (or confidence below threshold).
- [x] **Step 2:** FAIL → **Step 3:** implement → **Step 4:** PASS. **Step 5:** Commit `feat: classical chessboard corner detection`.

### Task 5.2: Detection on ChessReD2K val

**Files:** Create `scripts/eval_detection.py`

CLI: `python scripts/eval_detection.py --split val --experiment p5_detection_val [--gallery 30]` → `corner_metrics` vs ground-truth corners, plus classification with detected corners (GT-aligned orientation: choose the cyclic shift closest to GT, as in the metrics) using the P4 CNN: square + board metrics with detection failures counted wrong; median detection time. Saves a gallery of failures and successes to `results/<experiment>/gallery/`.

- [x] **Step 1:** Implement. **Step 2:** Run on val; inspect the failure gallery; improve the detector; rerun. Keep a short log of what changed and the val success rate after each change (in Results).
- [x] **Step 3:** Expected output: success rate, mean/median corner error, complete-board accuracy with detected corners. If val success rate is below 50% after reasonable effort, stop and report to Ken with the gallery before continuing (the manual fallback keeps the app usable either way).
- [x] **Step 4:** Commit `exp: board detection on ChessReD2K val`; push.

### Task 5.3: Orientation guess and app integration

**Files:** Create `src/chess_solver/orientation.py`, `tests/test_orientation.py`; Modify `src/chess_solver/recognize.py`, `tests/test_recognize.py`, `app/streamlit_app.py`

**Interfaces — Produces:**
- `guess_orientation(labels_k0: np.ndarray) -> tuple[int, float]` — returns the k whose relabelling (`rotate_labels(labels_k0, k)`) best puts White's pieces on ranks 1–2 and Black's on ranks 7–8, plus a margin (best score − second best) as confidence.
- `recognize(...)` now: `corners_tlbr is None` → `detect_board` (returns `None` from `recognize` on failure, with the detection attached elsewhere for the UI); `k is None` → `guess_orientation`.

- [x] **Step 1: Write failing tests**
  - `test_guess_each_orientation`: for each true k*, build `labels_k0` such that `rotate_labels(labels_k0, k*)` is the starting position → guess returns k*.
  - `test_guess_midgame`: a middlegame FEN, same check for all 4 k*.
  - `test_recognize_detection_failure_returns_none`: blank image, `corners_tlbr=None` → `None`.
- [x] **Step 2:** FAIL → **Step 3:** implement → **Step 4:** PASS.
- [x] **Step 5:** App: Scan → automatic detection → preview with outline, grid and a1 marker → "Looks right" or "Adjust corners" (manual taps). Detection failure → message + manual taps. Orientation radio preselected from the guess.
- [x] **Step 6:** Manual check on laptop and phone (Ken) with ChessReD val images and, if available, the own board. Commit `feat: automatic detection + orientation in app`; push.
  - Laptop (browser pane) on ChessReD val: done (Results). Phone check and own board: **deferred** (Ken, 2026-12-20: tick P5 without them); detection on the own board is checked when the own-set photos exist (P6 Step 5 phone check, P7 evaluation).

## Results
Detector tuned on a seeded 60-image val subset (`--limit 60`, `results/p5_dev/`), then run on the full val split. Test splits untouched.

- Detector iterations (change → val-subset success rate, 60 images):
  1. Hough lines + RANSAC lattice; window by line support + light/dark sign agreement; sub-pixel inner corners → **0.617** (first run had an eval bug: annotated a1,h1,h8,a8 compared without `order_corners`; fixed).
  2. Window by checker contrast (mean light − mean dark cells) instead of sign counts: the paper margin one square outside the board no longer wins → **0.850**.
  3. Hypothesis score = hits inside the best 9×9 block (was: anywhere within ±12 cells, which rewarded fine fake lattices over wood grain) → **0.900**.
  4. Reject windows whose weakest row/column has < 0.15 of the window's contrast (half-board / off-board windows; synthetic test) → 0.900.
  5. Per-corner local homographies → 0.850 (reverted). Full-res iterative `cornerSubPix` with a saddle check → did not fix the skewed fits (it slides along edges; reverted).
  6. Refine the 9 + 9 grid lines on Canny pixels with matching gradient direction (Huber fit, 3 rounds) → **0.933**, corner errors on the traced failures 100+ px → < 15 px.
  7. Hypotheses ordered by line strength; keep 4 candidate lattices and choose by checker contrast (the checkered carpet had beaten the board); confidence recounted after refinement → **0.983**.
  8. After the full run: per-direction line cap and larger hypothesis budgets for frontal low-angle views → no gain, not kept.
- **Val (330 images): success rate 0.924 (305/330) · mean corner error 8.7 px (successes) · median 0.0040 of the board diagonal · complete-board accuracy with detected corners 0.915 (302/330; failures count as 64 wrong squares) · per-square acc 0.924.** All 25 failures are rejections (`corners_tlbr = None` → manual taps); no wrong board was accepted. 3 detected boards have 1 wrong square each (classifier). `results/p5_detection_val/` (metrics.json + gallery of 25 failures and 30 successes).
- Failure types (gallery): frontal low-angle shots where the receding file lines are weak next to table/carpet lines; heavy occlusion (starting positions) with confidence just under 0.5.
- **Median detection time 1.15 s** per photo (laptop CPU, 3024×3024 input, incl. nothing else).
- Orientation guess on the 305 detected boards (CNN labels at k = 0): **0.849**. On val ground-truth labels, all 4 rotations: 0.804 → 0.857 with the pawn-on-rank-1/8 rule.
- Manual app check (browser pane, laptop): G006_IMG019 — detected (100 %), grid on the squares, orientation guessed right, FEN = ground truth (64/64), Rc1 arrow drawn, engine 2.1 s (cold). G047_IMG087 (carpet case) — detected (89 %), FEN correct after the orientation was set; the guess there was wrong ("White on the left"; this run was before the pawn-on-rank-1/8 rule, which now gets it right, see `test_orientation` ENDGAME), the app flagged "pawn on rank 1 or 8" and kept Analyse disabled; after correction Kc3, engine 1.0 s.
- Deferred (Ken, 2026-12-20): phone check and own-board detection (hinge gap, printed logos) move to P6/P7.
