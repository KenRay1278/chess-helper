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
- `class HogSvmClassifier`: `__init__(self, alpha: float = 1e-4, hog_params: dict | None = None)`; `fit(patches, labels) -> self`; `predict(patches) -> np.ndarray`; `predict_proba(patches) -> np.ndarray` (N, 13; use `CalibratedClassifierCV` or a softmax over `decision_function`, documented); `save(path)`; `@classmethod load(path) -> HogSvmClassifier`. Model: linear SVM (hinge loss) trained with SGD: `SGDClassifier(loss="hinge", alpha, class_weight="balanced", n_jobs=-1, random_state=42, average=True)`, no scaler (was `StandardScaler` + `LinearSVC`; changed 2026-12-13, see decisions).

- [x] **Step 1: Write failing tests**: `test_fit_predict_synthetic` (two visually distinct synthetic classes, ≥ 95% train accuracy, output shape `(N,)`); `test_proba_shape_13` (columns = 13 even if only some classes were in training — fill missing classes with 0); `test_save_load_roundtrip` (same predictions after reload).
- [x] **Step 2:** FAIL → **Step 3:** implement → **Step 4:** PASS. **Step 5:** Commit `feat: HOG+SVM classifier`.

### Task 3.3: Choose height factor, train and validate the baseline

**Files:** Create `scripts/train_hog_svm.py`; Modify `config.yaml`, `docs/decisions.md`

CLI: `python scripts/train_hog_svm.py --patches data/patches/chessred2k_hf{hf} [--max-train-images N] [--alpha 1e-5 1e-4 1e-3] [--empty-keep 0.3 1.0] --out models/hog_svm.joblib --experiment <name>` — trains on train, evaluates on **val**, saves model and `results/<name>/metrics.json` (square + board metrics on val, train time, inference ms per board).

- [x] **Step 1:** Implement the script (`--empty-keep` randomly keeps that fraction of empty squares in training only; seeded).
- [x] **Step 2: Height factor sweep (val only).** For hf ∈ {0.25, 0.5, 1.0, 1.5} (redone after the SGD switch; extend one step if the best is at an edge): build patches with `--max-images 300` for train and full val; train HOG+SVM (alpha=1e-4); record val macro-F1 in a table in Results. Pick the best hf; write it into `config.yaml` (`patches.height_factor`) and `docs/decisions.md`.
- [x] **Step 3:** Build full patches for all splits at the chosen hf (`build_patches.py --splits train val test`), then delete the other hf caches. (Test patches are built but not used until P7.)
- [x] **Step 4:** Full baseline: tune alpha ∈ {1e-5, 1e-4, 1e-3} and `--empty-keep` ∈ {0.3, 1.0} on val, every pair trained on the full train split (record fit times); save `models/hog_svm.joblib`; experiment `p3_hog_svm_val`.
- [x] **Step 5:** Expected: script prints val per-square accuracy, macro-F1 and complete-board accuracy. Copy them into Results. Commit `exp: HOG+SVM baseline on ChessReD2K val`; push.

## Results
**Height-factor sweep (final, SGD linear SVM):** alpha = 1e-4, empty-keep = 1.0, 19,200 train patches (300 images, seed 42), full val (330 images, 21,120 patches). HOG ≈ 65 s per run, SGD fit ≈ 36 s (4 runs in parallel), ≈ 103 ms/board inference. `results/p3_hf_sweep_sgd/hf*/metrics.json`.

| height_factor | val macro-F1 | val per-square acc | val complete-board acc |
|---|---|---|---|
| 0.25 | 0.6767 | 0.9184 | 0.0485 |
| 0.5 | **0.6940** | 0.9205 | 0.0394 |
| 1.0 | 0.6865 | 0.9198 | 0.0606 |
| 1.5 | 0.6665 | 0.9136 | 0.0455 |

The best (0.5) is inside the grid, so no extension was needed.

Superseded first sweep (StandardScaler + LinearSVC, C = 1, same patches; kept for the record):

| height_factor | val macro-F1 (HOG+SVM, 300 train imgs) | val per-square acc | val complete-board acc |
|---|---|---|---|
| 0.5 | **0.6330** | 0.9060 | 0.0242 |
| 1.0 | 0.6238 | 0.9054 | 0.0242 |
| 1.5 | 0.5935 | 0.8977 | 0.0303 |
| 2.0 | 0.5960 | 0.8953 | 0.0152 |

LinearSVC sweep: C = 1, empty-keep = 1.0, same 300 train images and full val. HOG 64 s for all patches; LinearSVC fit ≈ 100 min per run (single-threaded liblinear, 4 runs in parallel); ≈ 100 ms/board inference. `results/p3_hf_sweep/hf*/metrics.json`.

- Chosen height factor: **0.5** (best val macro-F1 in both sweeps)
- Full cache at hf 0.5: train 92,288 · val 21,120 · test 19,584 patches (3.1 GB); the other hf caches were deleted.
- Full grid (full train split, 1,442 images; HOG for 92,288 train + 21,120 val patches 175 s), `results/p3_hog_svm_val/metrics.json`:

| alpha | empty-keep | train patches | fit time | val macro-F1 | val per-square acc |
|---|---|---|---|---|---|
| 1e-6 | 0.3 | 49,176 | 144 s* | 0.7686 | 0.9399 |
| 1e-5 | 0.3 | 49,176 | 41 s | **0.7706** | 0.9396 |
| 1e-4 | 0.3 | 49,176 | 18 s | 0.7689 | 0.9393 |
| 1e-3 | 0.3 | 49,176 | 9 s | 0.7624 | 0.9362 |
| 1e-6 | 1.0 | 92,288 | 224 s* | 0.7634 | 0.9386 |
| 1e-5 | 1.0 | 92,288 | 71 s | 0.7674 | 0.9402 |
| 1e-4 | 1.0 | 92,288 | 31 s | 0.7677 | 0.9388 |
| 1e-3 | 1.0 | 92,288 | 14 s | 0.7570 | 0.9354 |

\* 1e-6 was added afterwards (Ken: extend one step, since 1e-5 was at the grid edge) by rerunning the whole 8-point grid. The rerun reproduced every earlier macro-F1 exactly, but the machine was busier, so all fit times were ≈ 2× those above (and inference 175 ms/board instead of 91). `metrics.json` holds the rerun's times.

- Best alpha / empty-keep: **1e-5 / 0.3** → `models/hog_svm.joblib`. 1e-6 is lower on both empty-keep values, so 1e-5 is an interior optimum.
- Val: per-square acc **0.9396** · macro-F1 **0.7706** · complete-board acc **0.0848** (≤ 1 error: 0.197; mean 3.86 errors/board; 330 boards). Inference ≈ 91 ms/board (HOG + SVM, CPU).
- Val per-class F1: empty 0.997 · P 0.835 · N 0.804 · B 0.684 · R 0.839 · Q 0.653 · K 0.772 · p 0.839 · n 0.668 · b 0.745 · r 0.830 · q 0.590 · k 0.763. Queens and bishops are the weakest.
