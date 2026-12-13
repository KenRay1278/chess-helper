# P7 — Final evaluation on the test splits

**Goal:** one reproducible script that evaluates everything on ChessReD2K **test** and the own-set **test** (the only place test splits are used), plus slide-ready figures, a summary table and an example gallery.
No model or threshold changes are allowed in this phase. If a bug is found, fix it, note it in `docs/decisions.md`, and rerun the whole evaluation.

---

### Task 7.1: Evaluation script

**Files:** Create `scripts/evaluate.py`, `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `load_chessred2k`, `load_own_set`, `sample_patches`, `load_classifier`, `detect_board`, `guess_orientation`, `rotate_labels`, all of `metrics.py`, `get_best_move`.
- Produces: `results/final/metrics.json` keyed `[test_set][model][setting]`, `results/final/predictions/*.npz` (true labels, predicted labels, probabilities, image ids, corners) for figures, `results/final/engine_cache.json`.

Grid:
- **Test sets:** `chessred2k_test`, `own_test`.
- **Models:** `hog_svm`, `cnn` (ChessReD-only, from P3/P4) and `hog_svm_finetuned`, `cnn_finetuned` (from P6).
- **Settings:** `gt_corners` (classifier only) · `detected_aligned` (detected corners, orientation aligned to ground truth; detection failures count as wrong boards) · `strict` (detected corners + guessed orientation, no correction).
- **Per cell:** `square_metrics`, `board_metrics`. **Per test set:** `corner_metrics`, orientation accuracy (guess vs ground truth on successful detections).
- **Arrow placement (own test):** for each photo with a successful detection, best move for the ground-truth FEN (side to move from the game record) via `get_best_move` with results cached; `arrow_hit(H_detected_aligned, H_true, uci)`; report hit rate.
- **Timing (own test):** median `recognize` total time per scan with the shipped model on GPU and on CPU; median engine time reported separately.
- **Unseen configurations (own test, decision 2026-12-13):** some own-test photos repeat training positions (photo 0 is the starting position in every game; test games share opening moves such as 1.e4 / 1.d4 with finetune games). Also report every own-test cell on the subset `own_test_unseen`: drop test photos whose piece placement (FEN board part) appears in any finetune or val game photo. Report how many photos were dropped; the remaining count must be ≥ 50 (if not, stop and ask Ken).
- **Freeze check:** recompute the own-set test hashes and abort if they differ from `docs/decisions.md`.

- [ ] **Step 1: Test:** `test_evaluate_tiny` runs the evaluation core on a tiny synthetic dataset with fake classifiers and a fake engine and checks the output JSON has every `[test_set][model][setting]` key.
- [ ] **Step 2:** FAIL → **Step 3:** implement → **Step 4:** PASS.
- [ ] **Step 5:** Run `python scripts/evaluate.py --out results/final` (full). Expected: prints a compact table (test set × model × setting: per-square acc, macro-F1, complete-board acc) plus detection, orientation, arrow and timing lines.
- [ ] **Step 6:** Commit `exp: final evaluation on test splits`; push.

### Task 7.2: Figures, summary and gallery

**Files:** Create `scripts/make_figures.py`

Outputs in `results/final/figures/` (PNG, 200 dpi, readable at slide size, consistent colours: one colour per model across all charts) and `results/summary.md`:
1. Confusion matrices (normalised) — CNN fine-tuned and HOG+SVM fine-tuned on own test; CNN on ChessReD2K test.
2. Model comparison bars — macro-F1 and complete-board accuracy, per test set, `gt_corners` setting.
3. Domain shift — own test, CNN and HOG+SVM, before vs after fine-tuning.
4. Per-class F1 — CNN vs HOG+SVM (own test, fine-tuned).
5. Error compounding — curve of p⁶⁴ (complete-board accuracy if squares were independent) for p ∈ [0.95, 1.0] with each model's measured (per-square acc, complete-board acc) as points.
6. Detection — corner error distribution per test set; settings comparison (gt vs detected_aligned vs strict).
7. Gallery `results/final/gallery/` — 6 correct and 6 failed own-test boards: photo with outline, predicted letters (wrong ones in red), and the true FEN.

`results/summary.md`: tables of all numbers, plus the proposal's success criteria with target / measured / met:
- CNN macro-F1 > HOG+SVM macro-F1 (same test set)
- Own test (≥ 50 configs): CNN macro-F1 ≥ 0.85 and complete-board ≥ 60%
- Arrow endpoints correct ≥ 95% of valid cases
- Median processing time ≤ 5 s per scan
and one paragraph explaining why macro-F1 0.85 and 60% complete-board can't both describe the same model (p⁶⁴ argument, with the measured numbers).

- [ ] **Step 1:** Implement. **Step 2:** Run; open every figure and check labels, legends and readability. **Step 3:** Commit `docs: final figures and summary`; push.

## Results
- Headline (own test, CNN fine-tuned, gt corners): per-square acc · macro-F1 · complete-board acc:
- Headline (own test, strict):
- Detection success (ChessReD2K test / own test):
- Arrow hit rate · median scan time (GPU / CPU):
