# P3 — Metrics and the HOG+SVM baseline

**Goal:** shared metric functions; choose the patch `height_factor` on val; train and validate the HOG+SVM baseline.
Test splits are not touched in this phase.

---

### Task 3.1: Metrics

**Files:** Create `src/chess_solver/metrics.py`, `tests/test_metrics.py`

**Interfaces — Produces:**
- `square_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict` — keys `per_square_acc`, `macro_f1` (over the 13 classes, `labels=range(13)`, `zero_division=0`), `per_class_f1` (dict class name → f1), `confusion` (13×13 list, rows = true).
- `board_metrics(true_boards: np.ndarray, pred_boards: np.ndarray, failed: np.ndarray | None = None) -> dict` — inputs `(B, 64)`; `failed` is a bool mask of boards where detection failed (counted as wrong). Keys `complete_board_acc`, `le1_error_rate`, `mean_errors_per_board`, `n_boards`.
- `corner_metrics(true_tlbr: np.ndarray, pred_tlbr: list[np.ndarray | None], threshold_frac: float = 0.02) -> dict` — `(B,4,2)` vs predictions (None = failure). Error per board = mean corner distance in px, minimised over the 4 cyclic shifts (orientation-free), also normalised by the true board diagonal. Success = all 4 corners within `threshold_frac` × diagonal. Keys `success_rate`, `mean_err_px`, `median_err_norm`, `n`.
- `arrow_hit(H_pred: np.ndarray, H_true: np.ndarray, uci: str) -> bool` — both endpoints projected with `H_pred` fall inside the true squares under `H_true`.
- `save_metrics(metrics: dict, experiment: str, cfg: dict) -> Path` — writes `results/<experiment>/metrics.json` with config snapshot, git commit hash and timestamp.

- [x] **Step 1: Write failing tests**
  - `test_square_metrics_perfect`: identical arrays → acc 1.0, macro-F1 1.0.
  - `test_board_metrics_one_error`: 2 boards, one with exactly one wrong square → `complete_board_acc == 0.5`, `le1_error_rate == 1.0`.
  - `test_board_metrics_failed_counts_wrong`: a perfect board flagged `failed` → not counted as complete.
  - `test_corner_metrics_shift_invariant`: prediction = true corners cyclically shifted by 1 → error 0, success 1.0; `None` prediction → counted as failure.
  - `test_arrow_hit`: identical H → True; H shifted by one square → False.
- [x] **Step 2:** FAIL → **Step 3:** implement with scikit-learn → **Step 4:** PASS. **Step 5:** Commit `feat: evaluation metrics`.

### Task 3.2: HOG+SVM classifier

**Files:** Create `src/chess_solver/hog_svm.py`, `tests/test_hog_svm.py`

**Interfaces — Produces:**
- `hog_features(patches: np.ndarray, pixels_per_cell: int = 8, cells_per_block: int = 2, orientations: int = 9) -> np.ndarray` — grayscale → `skimage.feature.hog` per patch → `(N, D)` float32.
- `class HogSvmClassifier`: `__init__(self, C: float = 1.0, hog_params: dict | None = None)`; `fit(patches, labels) -> self`; `predict(patches) -> np.ndarray`; `predict_proba(patches) -> np.ndarray` (N, 13; use `CalibratedClassifierCV` or a softmax over `decision_function`, documented); `save(path)`; `@classmethod load(path) -> HogSvmClassifier`. Pipeline: `StandardScaler` + `LinearSVC(class_weight="balanced")`.

- [x] **Step 1: Write failing tests**: `test_fit_predict_synthetic` (two visually distinct synthetic classes, ≥ 95% train accuracy, output shape `(N,)`); `test_proba_shape_13` (columns = 13 even if only some classes were in training — fill missing classes with 0); `test_save_load_roundtrip` (same predictions after reload).
- [x] **Step 2:** FAIL → **Step 3:** implement → **Step 4:** PASS. **Step 5:** Commit `feat: HOG+SVM classifier`.

### Task 3.3: Choose height factor, train and validate the baseline

**Files:** Create `scripts/train_hog_svm.py`; Modify `config.yaml`, `docs/decisions.md`

CLI: `python scripts/train_hog_svm.py --patches data/patches/chessred2k_hf{hf} [--max-train-images N] [--C 0.1 1 10] [--empty-keep 0.3] --out models/hog_svm.joblib --experiment <name>` — trains on train, evaluates on **val**, saves model and `results/<name>/metrics.json` (square + board metrics on val, train time, inference ms per board).

- [x] **Step 1:** Implement the script (`--empty-keep` randomly keeps that fraction of empty squares in training only; seeded).
- [x] **Step 2: Height factor sweep (val only).** For hf ∈ {0.5, 1.0, 1.5, 2.0}: build patches with `--max-images 300` for train and full val; train HOG+SVM (C=1); record val macro-F1 in a table in Results. Pick the best hf; write it into `config.yaml` (`patches.height_factor`) and `docs/decisions.md`.
- [ ] **Step 3:** Build full patches for all splits at the chosen hf (`build_patches.py --splits train val test`). (Test patches are built but not used until P7.)
- [ ] **Step 4:** Full baseline: tune C ∈ {0.1, 1, 10} and `--empty-keep` ∈ {0.3, 1.0} on val; train the best on the full train split; save `models/hog_svm.joblib`; experiment `p3_hog_svm_val`.
- [ ] **Step 5:** Expected: script prints val per-square accuracy, macro-F1 and complete-board accuracy. Copy them into Results. Commit `exp: HOG+SVM baseline on ChessReD2K val`; push.

## Results
| height_factor | val macro-F1 (HOG+SVM, 300 train imgs) | val per-square acc | val complete-board acc |
|---|---|---|---|
| 0.5 | **0.6330** | 0.9060 | 0.0242 |
| 1.0 | 0.6238 | 0.9054 | 0.0242 |
| 1.5 | 0.5935 | 0.8977 | 0.0303 |
| 2.0 | 0.5960 | 0.8953 | 0.0152 |

C = 1, empty-keep = 1.0, 19,200 train patches (300 images, seed 42), full val (330 images, 21,120 patches). HOG 64 s for all patches; LinearSVC fit ≈ 100 min per run (single-threaded liblinear, 4 runs in parallel); ≈ 100 ms/board inference. `results/p3_hf_sweep/hf*/metrics.json`.

- Chosen height factor: **0.5** (best val macro-F1)
- Best C / empty-keep:
- Val: per-square acc · macro-F1 · complete-board acc:
