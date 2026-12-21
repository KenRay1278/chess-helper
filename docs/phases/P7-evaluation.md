# P7 — Final evaluation on the test splits

**Goal:** one reproducible script that evaluates everything on ChessReD2K **test** and the own-set **test** (the only place test splits are used), plus slide-ready figures, a summary table and an example gallery.
No model or threshold changes are allowed in this phase. **Ken, 2026-12-22: no tuning or reruns after the test numbers are seen; anything that looks wrong is reported, not fixed** (replaces the earlier "fix and rerun").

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

- [x] **Step 1: Test:** `test_evaluate_tiny` runs the evaluation core on a tiny synthetic dataset with fake classifiers and a fake engine and checks the output JSON has every `[test_set][model][setting]` key.
- [x] **Step 2:** FAIL → **Step 3:** implement → **Step 4:** PASS.
- [x] **Step 5:** Run `python scripts/evaluate.py --out results/final` (full). Expected: prints a compact table (test set × model × setting: per-square acc, macro-F1, complete-board acc) plus detection, orientation, arrow and timing lines.
- [x] **Step 6:** Commit `exp: final evaluation on test splits`; push.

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

- [x] **Step 1:** Implement. **Step 2:** Run; open every figure and check labels, legends and readability. **Step 3:** Commit `docs: final figures and summary`; push.

### Task 7.3: README and model weights (moved from P8 Task 8.2, 2026-12-22)

**Files:** Create `README.md`, `.streamlit/config.toml` (theme, `maxUploadSize` large enough for phone photos)

- [x] **Step 1:** README sections: what it does (one screenshot of the result screen + pipeline diagram as an image or Mermaid); results highlights (link `results/summary.md`); setup (conda env, PyTorch cu128 command, `pip install -e .`); data (ChessReD download + licence, own-set note); engine (local Stockfish is the primary engine and is not in the repo: where to download it and how to set `engine.local_path`; StockfishOnline API is the fallback); reproduce (commands per phase: build patches, train HOG+SVM, train CNN, fine-tune, evaluate, make figures); run the app (command, phone access, firewall rule); project structure; credits and citations (ChessReD dataset and paper, Wölflein & Arandjelović, Dalal & Triggs, He et al., Stockfish, local and via StockfishOnline API — engine not bundled); team members.
  - **ChessReD licence (Ken, 2026-12-12):** ChessReD is **CC BY-NC-SA 4.0** and is used for coursework only. The README and the presentation slides credit it (dataset + paper, licence named). ChessReD images are never redistributed (not in the repo, `samples/` or a release). Any released model weights trained on it carry the same CC BY-NC-SA 4.0 licence, stated in the README and in the release notes.
- [x] **Step 2:** Model weights: `models/` is gitignored. Ask Ken whether to attach `resnet18_finetuned.pt` and `hog_svm_finetuned.joblib` to a GitHub Release (recommended); document the download step in the README. If released, the weights are licensed CC BY-NC-SA 4.0 (trained on ChessReD); say so in the release notes and the README.
- [x] **Step 3:** Commit `docs: README`; push.

---

## Results
Run 2026-12-22, once (17 min), `results/final/metrics.json`; tables in `results/summary.md`. Freeze check passed (g06–g08 labels and photos hashes match). Step 2 note: the test was written with the script, then run (no separate FAIL run recorded).
- Headline (own test, CNN fine-tuned, gt corners): per-square acc **0.9325** · macro-F1 **0.802** · complete-board acc **2.2% (2/93)** (own val was 0.991 · 0.981 · 54.8%). Unseen configurations (87 photos, 6 dropped): 0.932 · 0.801 · 2.3%. CNN before fine-tuning: 0.613 · 0.250 · 0%. HOG+SVM fine-tuned: 0.620 · 0.218 · 0%.
- ChessReD2K test, gt corners: CNN (ChessReD only) macro-F1 0.999, complete 98.0%; CNN fine-tuned 0.998, 96.7%; HOG+SVM 0.802, 8.8%; HOG+SVM fine-tuned 0.756, 4.9%.
- Headline (own test, strict): CNN fine-tuned complete boards 1.1% (1/93), per-square 0.501 (detection misses count as 64 wrong). ChessReD2K test strict: 88.6%.
- Detection success (ChessReD2K test / own test): **92.5% / 52.7%** (returned 285/306 and 51/93; 2 wrong boards accepted on each). Orientation guess on correct detections (CNN fine-tuned): 97.9% / 100%.
- Arrow hit rate · median scan time (GPU / CPU): **49/51 = 96.1%** · **2.04 s / 2.04 s** (detection dominates); engine 1.00 s.
- Error analysis: logos not the cause (K/Q wrong 24% on logo squares vs 45% elsewhere); hinge ranks no worse; pieces of both colours ~2× more errors on dark squares.
- Gallery: only 2 own-test boards are fully right, so it has 2 correct + 6 failed boards (gitignored, built from own photos).
- UI polish (from P8, Ken 2026-12-22): two-column desktop layout capped at 1150 px, photo ≤ 470 px tall, step headers Upload → Board → Review → Best move, light theme + hidden toolbar (`.streamlit/config.toml`), FEN/debug details in expanders. Phone flow checked at 375 px (diagram tap places a piece). 167 tests pass. Commit 417ede4.
- README written; weights (resnet18_finetuned.pt, hog_svm_finetuned.joblib) attached to GitHub Release v1.0, CC BY-NC-SA 4.0 (Ken chose the Release, 2026-12-22). README has no app screenshot (Mermaid pipeline only).
