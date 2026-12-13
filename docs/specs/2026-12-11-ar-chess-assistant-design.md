# AR Chess Assistant — Design

Date: 2026-12-11 · Status: approved by Ken (pipeline, app flow, build order) · Source of truth for decisions: `docs/decisions.md`

## 1. Intent

A Computer Vision course final project (BINUS COMP7116001, AOL). A user photographs a physical chessboard with a phone; the app recognises the position, lets the user correct it, asks a chess engine for the best move, and draws that move as an arrow on the original photo.

Graded deliverables: **presentation, demo video, code (GitHub)**. No report, no live demo (confirmed by Ken; the AOL guideline mentions a report in one section, but Ken confirmed it is not required). No deadline constraint: all phases are in scope. The project is graded on the computer vision work (board localisation, homography, piece recognition, evaluation), so the CV pipeline and its honest evaluation matter more than app polish. The demo video must show the app working on a phone with Ken's own chess set.

The submitted proposal (`Project ComVis Group.pdf`) fixes: classical board detection, homography to 8×8 grid, 13-class per-square classifier (CNN) vs HOG–SVM baseline, ChessReD2K dataset + own chess set, user review step, FEN → Stockfish, AR arrow via inverse homography, and the metrics listed in §7.

## 2. Goals

1. A Streamlit app, usable from a phone browser on the same Wi-Fi, that goes photo → corrected position → best-move arrow on the photo.
2. Automatic board corner detection (classical CV) with a manual fallback.
3. A fine-tuned ResNet-18 square classifier and a HOG+SVM baseline, trained on ChessReD2K, compared fairly.
4. Adaptation to Ken's own chess set via self-collected, labelled photos (fine-tune + held-out test).
5. Reproducible evaluation that produces slide-ready figures and tables.

## Non-goals
- Live video tracking / continuous AR (out of scope per proposal).
- Training on full ChessReD (10,800 images without corner labels) — future work.
- Automatic inference of side to move / castling rights (user confirms).
- Cloud deployment.

## Anti-goals (failure even if it "works")
- Test-set leakage: any training, tuning, or threshold selection on ChessReD2K test or the own-set test split.
- Reporting metrics after manual correction as recognition accuracy.
- An app that only works with manual input (auto detection + classifier must be the default path).
- Silent deviation from these decisions by the builder.

## 3. Constraints

- **Hardware:** Ken's Windows laptop, NVIDIA RTX 5050 (Blackwell, ~8 GB VRAM). PyTorch must be a build for CUDA **12.8 or newer** (cu128 wheels); older builds fail with "no kernel image is available". CPU fallback must work for inference.
- **Repo:** `C:\Kenneth\BINUS\Semester 5\ComputerVision\AOL\chess-solver`, pushed to GitHub. Datasets, model weights and raw photos are not committed.
- **Phone access:** app served with `streamlit run ... --server.address 0.0.0.0`, opened at `http://<laptop-IP>:8501`. Plain HTTP means phone browsers block live camera APIs, so photo input uses an upload widget (`st.file_uploader`), which offers "Take photo" on phones. Windows Firewall may need an inbound rule for port 8501.
- **Engine:** online API is acceptable (no live demo). Must be behind one function so it can switch to local Stockfish.
- **Decision rule:** if the builder hits a decision these docs don't cover and that changes behaviour or results, it stops and asks Ken.

## 4. Approaches considered

| Approach | Trade-off | Verdict |
|---|---|---|
| **A. Classical board detection + homography + per-square classifier** | Matches the proposal; HOG–SVM vs CNN comparison is fair (same patches); showcases core CV content (edges, lines, homography). Weak spot: detection at oblique angles. | **Chosen** |
| B. Whole-image object detector (YOLO) + map boxes to squares | Robust, but replaces the homography/board-detection work and makes the HOG–SVM baseline meaningless. | Rejected |
| C. End-to-end position prediction (Masouris & van Gemert) | 15.26% full-board accuracy in the paper; not what was proposed. | Rejected (cited as related work) |

**Build order (chosen): working app first.** Phase 1 delivers a complete manual pipeline (manual corners, manual piece entry); later phases replace manual parts with learned/automatic ones. The app is demo-able at every stage.

## 5. System design

### 5.1 App flow (Streamlit, mobile-first, single page with steps)

```
[1 Scan]    Upload/take photo → auto-detect corners → show detected outline
            "Corners wrong?" → tap 4 corners on the photo (fallback)
[2 Review]  2D board diagram of the recognised position
            Tap a square → choose piece (12 pieces or empty)
            Confirm: board orientation (which edge is White's side),
            side to move (default White), castling rights (default: inferred
            from king/rook home squares)
            FEN validity check (python-chess); invalid → explain why, block analysis
[3 Result]  Original photo with arrow from source to destination square
            Move in SAN, engine evaluation, recognition time, "Scan again"
```

- Tapping on images: use the `streamlit-image-coordinates` component (photo corners and board diagram). Board diagram rendered from python-chess (SVG → PNG) or drawn with PIL; builder's choice.
- Orientation: corners from detection have no known a1. The app guesses orientation (my call: choose the rotation that places most white pieces on ranks 1–2 side), and the user can rotate (0/90/180/270). The guess and the user's choice both get logged during evaluation.
- Images are downscaled for detection (e.g. longest side ~1000 px) but patches are cut from the full-resolution photo using scaled corners.

### 5.2 Pipeline modules (`src/chess_solver/`)

| Module | Responsibility |
|---|---|
| `geometry.py` | Corner ordering, homography (image ↔ board plane), square polygons/centres in image space, orientation rotation |
| `detect_board.py` | Classical corner detection: preprocessing → Canny → Hough lines → line clustering into two families → grid fitting → 4 outer corners; returns corners + confidence |
| `patches.py` | Rectify board and cut 64 patches with context (see 5.3) |
| `hog_svm.py` | HOG feature extraction + SVM training/inference |
| `cnn.py` | ResNet-18 model, training loop, inference |
| `position.py` | 64 predictions → board array → FEN (with user-confirmed state), validation |
| `engine.py` | `get_best_move(fen) -> (uci_move, san, evaluation)`; local Stockfish primary, StockfishOnline API fallback, timeout |
| `overlay.py` | Draw best-move arrow on original photo via inverse homography |
| `datasets.py` | ChessReD2K and own-set loading, split handling |

App lives in `app/streamlit_app.py`; scripts (training, evaluation, labelling tool) in `scripts/`.

### 5.3 Square patches

- Warp the board to a fixed top-down canvas (e.g. 100 px per square) **with margin** around the board so pieces near the edge keep their tops.
- Each patch = the square plus extra context in the direction pieces extend in the rectified view (tall pieces project "away" from the camera). Exact crop scheme (fixed taller crop vs. row-dependent crop as in Wölflein & Arandjelović 2021) is the builder's call, chosen on the **validation** split and documented in `docs/decisions.md`.
- Same patch function for training, baseline, evaluation and the app.
- **Pinned in the implementation plan (2026-12-11):** patches are cut from the original photo, not the warped board: the square's image polygon extended upward by `height_factor` × polygon width (pieces extend upward in the image), padded, resized to 64×128. `height_factor` chosen on val in P3. The warped top-down board is used only for display.

### 5.4 Models

- **Baseline:** HOG (skimage) on grayscale patches + linear SVM (hinge loss) trained with SGD (`SGDClassifier`, class-balanced, averaged; no feature scaler since HOG is already L2-Hys normalised). Regularisation `alpha` tuned on val (decision 2026-12-13: `LinearSVC` was too slow). Empty squares may be subsampled for training to manage imbalance; evaluation always uses all 64 squares.
- **Main:** ImageNet-pretrained ResNet-18 (torchvision), fine-tuned, 13-way softmax. Augmentation on training data only (colour jitter, small rotation/scale, blur). Class imbalance handled by weighted loss or sampling; selection on val macro-F1. Checkpoint chosen by val macro-F1.
- **Own-set fine-tuning:** start from the ChessReD-trained ResNet-18 and continue training on ChessReD2K train + own-set fine-tune split mixed (my call: mixing avoids forgetting ChessReD). The baseline is also retrained on the same mix so the comparison stays fair.
- **Checkpoint selection after fine-tuning (my call):** select on the own-set **val** split's macro-F1 (the target domain), same rule for both models. Fine-tuned models are re-scored on ChessReD2K test as well, to show whether ChessReD performance dropped. The fine-tuned ResNet-18 is the model shipped in the app.

### 5.5 Engine

- Primary: local Stockfish binary via `python-chess` (`chess.engine.SimpleEngine`) with a fixed time limit, path from `config.yaml` (`engine.local_path`). Changed 2026-12-12 (Ken): the online API rate-limits too hard to be primary.
- Fallback: StockfishOnline REST API (FEN + depth ≤ 15; returns best move, evaluation, mate, continuation). Fixed depth (e.g. 12–15) recorded in config. Timeout ~10 s. If neither engine answers, the app shows a clear error, not a crash.
- Engine time is measured and reported separately from recognition time.

## 6. Data

### 6.1 ChessReD2K
- Download from 4TU.ResearchData (DOI 10.4121/99b5c721-280b-450b-b058-b2900b69a90f). Inspect the annotation JSON, document its structure in `docs/data.md`, and use only the images that have corner annotations (ChessReD2K) with the **official** train/val/test split (1,442 / 330 / 306).
- Record the dataset licence from the 4TU page in `docs/decisions.md` (not yet verified).
- Corners in the annotations are named relative to White's view (e.g. "bottom-left"); use them to fix orientation so patch labels match algebraic squares.

### 6.2 Own chess set (Option B)
- Collection protocol: play out recorded games (PGN files from a public database or python-chess sample games), photograph after every move. Vary camera angle (top-down to oblique), side of the board, and lighting across sessions. Target ~150–250+ photos over ~6–8 games.
- Labels: FEN per photo comes from the PGN move index; corners are labelled with a small labelling tool (`scripts/label_own_set.py`), which shows the photo next to the expected board diagram so desync between photos and moves is caught; it can copy corners forward when the camera hasn't moved.
- Split **by game**: fine-tune subset (with a small val part) and a held-out test subset of **≥ 50 board configurations** from separate sessions. Test split is frozen before any fine-tuning.
- Storage: `data/own_set/<game_id>/` with images + `labels.json`; not committed.
- Timing (my call): photo collection can start as soon as the chess set arrives, in parallel with P2–P5; the labelling tool only needs P1's geometry code.

## 7. Evaluation

All recognition metrics measured **before** manual correction. Reported on (a) ChessReD2K test, (b) own-set test before own-set fine-tuning, (c) own-set test after fine-tuning; for both HOG+SVM and ResNet-18.

| Metric | Definition |
|---|---|
| Per-square accuracy | correct squares / all squares |
| Macro-F1 | over 13 classes |
| Complete-board accuracy | boards with all 64 correct; detection failures count as wrong |
| Boards with ≤ 1 error | proxy for user correction effort |
| Confusion matrix | 13×13, normalised |
| Board detection | success rate (all 4 corners within threshold) + mean corner error (px, and normalised by board size) vs ground-truth corners |
| Two settings | classification with ground-truth corners (isolates the classifier) and with detected corners (full system) |
| Orientation (my call) | In the detected-corners setting, the main recognition numbers use detected corners aligned to the ground-truth orientation (isolates detection + classification). The app's orientation guess is scored separately as **orientation accuracy**, and a strict full-system number (detected corners + guessed orientation, no correction) is also reported. |
| Arrow placement accuracy | projected source/destination centres (from detected corners) fall inside the true square polygons (from GT corners); computed automatically on own-set test |
| Processing time | median recognition time per scan (detection + patches + classification) on the documented laptop GPU and CPU; engine time separate |

Outputs: `results/<experiment>/metrics.json` + figures (`.png`) and a summary table (`results/summary.md`) ready for slides. Also save a gallery of correct and failed examples for the presentation.

Proposal success criteria (macro-F1 ≥ 0.85, complete-board ≥ 60%, arrow ≥ 95%, median ≤ 5 s) are reported as-is; the first two are mutually inconsistent, so results are reported honestly with the per-square → full-board relationship explained.

## 8. Build phases

| Phase | Output |
|---|---|
| P0 Setup | conda env, CUDA 12.8+ PyTorch verified on GPU, repo skeleton, `.gitignore`, ChessReD2K downloaded and `docs/data.md` written |
| P1 App skeleton | manual corners → homography → manual piece entry → FEN → engine → arrow, working on phone |
| P2 Patches | patch extraction + cached patch dataset from ChessReD2K (train/val/test) |
| P3 Baseline | HOG+SVM trained, val/test metrics |
| P4 CNN | ResNet-18 trained, metrics, plugged into app |
| P5 Board detection | classical detector, corner metrics on ChessReD2K, plugged into app with fallback |
| P6 Own set | labelling tool, photo collection (Ken), splits, fine-tuning, before/after metrics |
| P7 Evaluation | full evaluation suite, figures, summary table, example gallery |
| P8 Polish | phone UX, speed, error handling, README with setup/run steps for graders |

## 9. Repo conventions (builder's call within these)
- Python 3.11, conda env `chess-solver`; dependencies pinned in `requirements.txt` (+ a note for the cu128 PyTorch install command).
- `data/`, `models/`, raw photos gitignored; `results/` figures and summaries committed.
- Config in one place (`config.yaml` or `src/chess_solver/config.py`): paths, engine settings, model paths.
- Tests (pytest) for pure logic: geometry round-trips, square mapping/orientation, FEN building, engine wrapper parsing (mocked).
- Commit at the end of each phase with a clear message.

## 10. Left to the builder
- Exact patch crop scheme (chosen on val, documented).
- HOG parameters, SVM kernel, CNN hyperparameters, augmentation details, imbalance strategy (chosen on val).
- Detection algorithm internals (thresholds, clustering method), within "classical".
- Board diagram rendering method, UI styling.
- Exact StockfishOnline endpoint/params (verify against https://stockfish.online/docs.php).

## 11. References
- Masouris, A., & van Gemert, J. (2024). End-to-end chess recognition. VISAPP 2024, 393–403. https://doi.org/10.5220/0012370200003660
- Masouris, A. (2023). Chess Recognition Dataset (ChessReD) (Version 2) [Data set]. 4TU.ResearchData. https://doi.org/10.4121/99b5c721-280b-450b-b058-b2900b69a90f.v2
- Wölflein, G., & Arandjelović, O. (2021). Determining chess game state from an image. Journal of Imaging, 7(6), 94.
- Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. CVPR 2005.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. CVPR 2016.
- Stockfish developers. Stockfish. https://github.com/official-stockfish/Stockfish
