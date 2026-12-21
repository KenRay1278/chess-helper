# AR Chess Assistant — Decisions Log

Running record of decisions made while planning. Newest decisions at the bottom of each section.
Course: COMP7116001 Computer Vision (BINUS), AOL final project. Team: Jericho Gleneus Teneddy, Kenneth Raymond, Muhammad Sulthan Affan, Raffel Aditya Ramadhan.

## Deliverables (confirmed 2026-12-10)
- Graded deliverables: presentation, demo video, code (GitHub). No written report. No live demo.
- The submitted proposal (Project ComVis Group.pdf) is final; no lecturer feedback was given.

## Workflow
- Planning happens in the claude.ai "Computer Vision" Project chat. Claude Code builds from the docs in this repo.
- Code lives in `C:\Kenneth\BINUS\Semester 5\ComputerVision\AOL\chess-solver`, backed up to a GitHub repo.
- Claude Code writes all code. Docs focus on building only.
- If a phase needs a decision the docs don't cover, Claude Code stops and asks Ken instead of inventing one.

## Hardware / environment
- Training runs locally on Ken's laptop GPU: NVIDIA RTX 5050 (Blackwell). Needs a PyTorch build for CUDA 12.8 or newer.
- OS: Windows.

## App
- Frontend: Streamlit, opened from a phone on the same Wi-Fi (http://<laptop-IP>:8501).
- Photo input: upload widget (on phones it offers the native camera; works over plain HTTP). HTTPS tunnel (e.g. cloudflared) only if live camera preview is wanted later.
- Flow:
  1. Scan: take/upload photo -> automatic corner detection -> manual 4-corner tap fallback if detection is wrong.
  2. Review: 2D board diagram of the recognised position; tap a square to correct it; confirm white's side, side to move, castling rights.
  3. Result: original photo with best-move arrow on the real board, move text (SAN), engine evaluation, "Scan again".

## Pipeline
- Board detection: classical (Canny edges + Hough lines -> board corners), per the proposal. Manual corner fallback in the app.
- Rectification: homography to a flat top-down board, cut into 64 patches with extra context above each square so tall pieces are not cut off.
- Piece classification: 13 classes (6 white, 6 black, empty).
  - Main model: pretrained ResNet-18 fine-tuned on square patches.
  - Baseline: HOG + SVM on the same patches and splits.
- Position -> FEN with user-confirmed game state; validated with python-chess.
- Engine: StockfishOnline API behind a single `get_best_move(fen)` function; local Stockfish (python-chess) as fallback.
- AR overlay: move's source/destination square centres mapped back through the inverse homography; arrow drawn on the original photo.

## Data
- ChessReD2K (subset of ChessReD with corner + bounding-box labels), official split by game: 1,442 train / 330 val / 306 test images. Full ChessReD without corners = future work only.
- Dataset citation: Masouris, A. (2023). Chess Recognition Dataset (ChessReD) (Version 2) [Data set]. 4TU.ResearchData. https://doi.org/10.4121/99b5c721-280b-450b-b058-b2900b69a90f.v2
- Licence: CC BY-NC-SA 4.0 (non-commercial, attribution, share-alike) — fine for coursework; images are not redistributed.
- Download used: `annotations.json` (22 MB) + `chessred2k.zip` (4.7 GB) from 4TU version 2, into `data/chessred/`; the full `chessred.zip` (24.6 GB) is not needed.
- Paper citation: Masouris, A., & van Gemert, J. (2024). End-to-end chess recognition. VISAPP 2024, pp. 393–403. https://doi.org/10.5220/0012370200003660
- Own chess set (ordered): OPTION B chosen — collect photos for fine-tuning AND a held-out test set.
  - Play out recorded games (PGN), photo after every move; piece labels come from the game record (FEN).
  - Corners labelled with a small labelling tool.
  - Split by game into fine-tune and test subsets; test set >= 50 unseen board configurations (proposal requirement), captured in separate sessions.
  - Ken is fine with taking many photos.

## Evaluation outputs
- Per-square accuracy, macro-F1, complete-board accuracy, confusion matrices, processing time, arrow-placement accuracy, board-detection corner error.
- Reported on ChessReD2K test and on the own-set test, before and after fine-tuning; recognition measured before manual correction.
- Saved as figures and tables ready for slides.
- Note: proposal success criteria (macro-F1 >= 0.85 vs complete-board >= 60%) are mutually inconsistent; report honest numbers and explain in the presentation.

## Design doc (2026-12-11)
- Full design: `docs/specs/2026-12-11-ar-chess-assistant-design.md`. Build order approved: working manual app first (P1), then replace manual parts (P2–P8).
- No deadline constraint; all phases in scope. Report confirmed not required.
- Calls made by Claude (Ken can override):
  - ResNet-18 as main CNN; HOG+SVM baseline retrained on the same data for every comparison.
  - Own-set fine-tuning mixes ChessReD2K train + own-set fine-tune split; checkpoint selected on own-set val macro-F1; ChessReD2K test re-reported after fine-tuning.
  - Orientation: app guesses (most white pieces on ranks 1–2 side), user can rotate. Metrics: main numbers use GT-aligned orientation; orientation accuracy reported separately; strict full-system number also reported.
  - Photo collection starts as soon as the chess set arrives, in parallel with P2–P5.
  - Tap input via `streamlit-image-coordinates`; engine = StockfishOnline API with local Stockfish fallback.

## Implementation plan (2026-12-11)
- Plan files: `CLAUDE.md` (rules + conventions), `ROADMAP.md` (phases, global constraints, review focus), `docs/phases/P0–P8`.
- Conventions: unoriented corners TL,TR,BR,BL; oriented corners a1,h1,h8,a8; orientation k=0 White at image bottom, k=1 right, k=2 top, k=3 left; square index = python-chess (a1=0…h8=63); classes ["empty","P","N","B","R","Q","K","p","n","b","r","q","k"].
- Patches: cut from the original photo (square polygon + upward context = height_factor × polygon width), 64×128 px; height_factor chosen on val in P3 from {0.5, 1.0, 1.5, 2.0}.
- CNN input 224×112, ImageNet-normalised; starting hyperparameters AdamW lr 3e-4, 10 epochs, batch 256 (tuned on val).
- Own set: 8 historical games photographed after every ply (~30 plies each); games 1–4 finetune, game 5 val, games 6–8 test (separate days/lighting); test labels hashed and frozen before fine-tuning.
- Test splits used only in P7 (`scripts/evaluate.py`).

## Implementation notes (P1, 2026-12-12)
- P1 Task 1.1 `test_square_center_e4`: the phase file expected e4 ≈ (450, 350) on an 800×800 board with White at the bottom. Under the CLAUDE.md conventions (a1 at the image bottom-left, rank r centred at y = 800 − (r + 0.5)·100) e4 is at **(450, 450)**; (450, 350) is e5. The test uses (450, 450); no convention changed.
- `geometry.rotate_labels(l, k)` = `np.rot90(l.reshape(8, 8), k)`, checked against the homographies for every k in `test_rotate_labels_matches_geometry`.
- StockfishOnline v2 API (`GET https://stockfish.online/api/s/v2.php?fen=...&depth=13`), observed 2026-12-12:
  `{"success": true, "evaluation": 0.35, "mate": null, "bestmove": "bestmove e2e4 ponder e7e5", "continuation": "e2e4 e7e5 ..."}`.
  `evaluation` is in **pawns** (engine converts to centipawns); with a forced mate, `evaluation` is null and `mate` is a **string** (`"1"`). Side of the evaluation sign (White's view vs side to move) not yet confirmed: a Black-to-move probe was rate-limited.
- The API rate-limits hard: HTTP 429 on calls spaced 30–90 s apart, and then the whole site (docs page too) for several minutes. Consequences: the app caches the result per FEN (no repeat calls on reruns); a 429 shows "too many requests: wait a minute and retry"; a local Stockfish (`engine.local_path`) is needed for a reliable demo.
- The docs page (stockfish.online/docs.php) could not be read (429).
- P1 code review (2026-12-12): fixes as listed in `docs/phases/P1-app-skeleton.md` Results. Corner taps must form a convex quad with every side ≥ 5 px and area ≥ 100 px² (`geometry.is_valid_quad`) before the app continues. Evaluation text says "White's view" only for the local engine until the API's sign convention is confirmed; mates are shown as "forced mate in N" (no side) for the same reason.
- Dev note: Streamlit hot-reloads `app/` scripts but not the installed `chess_solver` package; restart `streamlit run` after changing `src/`.

## Decisions before P2 (2026-12-12, Ken)
1. **Engine order: local Stockfish first, StockfishOnline API as the fallback.** Reason: the API rate-limits too hard (HTTP 429) to be the primary engine. `engine.get_best_move`: game over → local (`engine.local_path`) → API → `EngineError` naming both failures. ROADMAP, design §5.5 and the P8 README task were updated. A fresh clone has no Stockfish (gitignored `tools/`), so the README must explain how to get one.
2. **Castling boxes keep the user's choices.** After a diagram tap or a typed FEN edit, a right is cleared only when its king or rook is no longer on its home square, and a right is never re-ticked automatically (`position.kept_castling`). The **Starting position** / **Empty board** buttons and a new photo reset the boxes to what the pieces allow (Ken's choice when asked about the buttons and FEN edits).
3. **ChessReD licence CC BY-NC-SA 4.0:** used for coursework only. It is credited in the README and the slides, its images are never redistributed, and any released model weights carry the same licence. This was added to P8 Task 8.2.
- Housekeeping: the repo folder was renamed to `chess-helper` (`pip install -e .` re-run; package `chess_solver` and env `chess-solver` unchanged; 73 tests passed after the rename). `chessred2k.zip` was deleted (images kept). `.claude/settings.local.json` is gitignored.

## Implementation notes (P2, 2026-12-12)
- ChessReD2K corner mapping confirmed visually on 12 train images (all four viewpoints): `bottom_left`=a1, `bottom_right`=h1, `top_right`=h8, `top_left`=a8. Every game's first photo equals the starting position (data test).
- Patch crop boxes are rounded to whole pixels (not floor/ceil) so every orientation k gives identical patches.
- `build_patches.py --max-images N` takes the first N of a seed-42 shuffle per split. Each cache folder has a `meta.json` (config, commit, date, counts). The patch array is written as `*.partial.npy` and renamed only when complete.
- Disk: about 3.3 GB per full cache (one height factor). C: had about 22 GB free, so P3 tunes the height factor on subsets and builds the full cache only for the chosen value.

## P3 decisions (2026-12-13)
- First sweep (superseded by the SGD switch below): `StandardScaler` + `LinearSVC`, C = 1, 300 train images. Val macro-F1: hf 0.5 → 0.633, 1.0 → 0.624, 1.5 → 0.594, 2.0 → 0.596. LinearSVC took ≈ 100 min per fit (single-threaded liblinear, CPU only, superlinear in N). Ken first chose to keep it, then changed his mind after the benchmark below.
- **Baseline model changed to a linear SVM (hinge loss) trained with SGD, no scaler (Ken).** `HogSvmClassifier` = `SGDClassifier(loss="hinge", alpha, class_weight="balanced", n_jobs=-1, random_state=42, average=True)`; `C` replaced by `alpha`. Ken's benchmark (150 train images at hf 0.5, 60 val images): `StandardScaler` + `LinearSVC` by far the slowest; `LinearSVC` without scaler 101 s, val macro-F1 0.616; `SGDClassifier(loss="hinge", alpha=1e-4)` without scaler 2 s, val macro-F1 0.615. HOG is already L2-Hys normalised, so the scaler only slowed convergence and hurt accuracy. Design §5.4 updated.
- **Patch height factor = 0.5** (`config.yaml` `patches.height_factor`), from the sweep redone with the SGD model (alpha = 1e-4, 300 train images, full val). Val macro-F1: hf 0.25 → 0.677, 0.5 → **0.694**, 1.0 → 0.687, 1.5 → 0.667. 0.5 is inside the grid, so no extension step was needed. Chosen on val only. Only the hf 0.5 full cache is kept; the other caches were deleted.
- Full baseline: alpha ∈ {1e-5, 1e-4, 1e-3} × empty-keep ∈ {0.3, 1.0}, every pair trained on the full train split and scored on val. Result: best alpha = 1e-5, empty-keep = 0.3 (val macro-F1 0.771, per-square acc 0.940, complete-board 0.085); fit times 9–71 s. 1e-5 was at the low edge of the grid, so (Ken) the grid was extended to 1e-6: val macro-F1 0.769 (empty-keep 0.3) and 0.763 (1.0), both below 1e-5, so 1e-5 / 0.3 stays.

## Order change: P6 Tasks 6.1–6.2 before P4 (2026-12-13, Ken)
- P6 Tasks 6.1 (protocol, PGNs, label preparation) and 6.2 (corner labelling tool) are done now, before P4. They need only P1–P2, and Ken can photograph the own-set games while P4 trains. Tasks 6.3 and 6.4 wait.
- PGN choice rules (Ken): 8 well-known historical games, each ≥ 30 plies; prefer games where both queens stay on the board for most of the first 30 plies (queens and bishops are the HOG baseline's weakest classes, P3); at least one game with castling on each side; avoid early mass trades.
- Own-board photo rules (Ken; they were not yet in this log, so they are recorded here): the two board halves pushed tightly together; the hinge propped so the board lies flat; whole board in frame; phone upright; no hands in frame; the board never moved within a game; games 6–8 shot on different days and in different lighting from games 1–5.
- Move sheets: one printable file per game, one numbered ply per line with the photo number to take after it.

## Note for P7: own test on unseen configurations (2026-12-13, Ken)
- Some own-set test positions repeat training positions: photo 0 is the starting position in every game, and test games share first moves (1.e4 / 1.d4) with finetune games. These photos measure memorised configurations, not generalisation.
- P7 Task 7.1 therefore also reports own-test metrics on **unseen configurations only**: drop every test photo whose piece placement (FEN board part) appears in any finetune or val game photo. Report the number dropped; the remaining count must stay ≥ 50.

## P4 decisions (2026-12-14)
- **CNN choice: lr 3e-4, unweighted cross-entropy, best epoch of 10** (`models/resnet18_chessred.pt`). Val sweep at hf 0.5, batch 256: 3e-4 / unweighted macro-F1 0.9983, 3e-4 / weighted 0.9982, 1e-4 / unweighted 0.9972. Chosen on val only. It beats HOG+SVM val macro-F1 0.7706, so the P4 Step 3 gate passed.
- The three runs differ by at most one or two squares out of 21,120, so val no longer separates them well; the choice is "highest val macro-F1" as planned, not a meaningful ranking. How well the CNN transfers to Ken's own set is measured in P6/P7.
- GPU: on 2026-12-14 the RTX 5050 ran at full clocks under load (~2.2 GHz, ~49 W), although `nvidia-smi` still lists "SW Power Cap: Active". About 19 min per 10-epoch run.


## P4 follow-ups (2026-12-14, after review)
- `metrics.json`: `history.best_epoch` is now 1-based, like the top-level `best_epoch` and the printed epoch. The four P4 files were rewritten by script (no retraining).
- **Local Stockfish is kept alive**: one engine process per path, reused across calls (replaced once if it died, closed at exit). Timing on the P4 check position: process start 0.26 s warm / 1.6 s cold + 1.0 s search (`local_time_s`) + 0.03 s quit. In the app: first call 2.1 s, later calls 1.0 s. The 7.9 s in the P4 manual check was the reported `seconds`, which included the process start; it could not be reproduced (most likely a cold start of the .exe while the CNN was loading).

## P5 decisions (2026-12-14) — board detection and orientation; tuned on ChessReD2K val only
- **Detector** (`detect_board.py`, all thresholds in its `P` dict): downscale to 1000 px → gray, CLAHE, blur → Canny → HoughLines (80 strongest after NMS) → hypotheses from two pairs of neighbouring near-parallel lines (one pair per direction = one lattice cell), strongest lines first, scored by the most line intersections inside any 9×9 block of lattice points → up to 4 distinct candidate lattices → per lattice, the 8×8 window inside the photo with the strongest light/dark checker contrast (+ half-weight line support) → refine the 9 + 9 grid lines on Canny pixels with matching gradient direction (Huber line fit, 3 rounds) → corners.
- **Confidence** = share of the 81 lattice points of the window hit by a Hough line intersection (recounted after refinement, the larger count kept). `detection.min_confidence` = 0.5 in `config.yaml`.
- **Extra rejection rules** (not in the phase file): window checker contrast ≥ 20 gray levels, and every row and column of the window ≥ 0.15 of the window's contrast. They reject a lattice at the wrong pitch and a window hanging off the board (synthetic half-off-image test). On val every failure is a rejection; no wrong board is accepted.
- Rejected during tuning (val subset): per-corner local homographies (worse), sub-pixel X-corner snapping (slides along edges; replaced by line refinement), more hypotheses / a per-direction line cap for frontal low-angle views (did not recover them).
- **Orientation guess** (`orientation.py`): score per k = Σ over pieces of (Black: rank offset, White: −rank offset), pawns ×2, minus 50 per pawn on rank 1 or 8 (a pawn can never stand there). The pawn rule raised the val accuracy (ground-truth labels, all 4 rotations) from 0.80 to 0.86. Remaining errors: sparse endgames where a 90° reading fits as well; the user corrects the preselected radio, and the validation (pawn on rank 1/8) catches many wrong readings.
- **App**: Scan runs detection and the orientation guess; the user sees outline + grid + a1 and chooses "Looks right" or "Adjust corners" (manual taps). On failure: a message and manual taps.
- **Own board (Ken's notes: hinge gap, printed logos)**: not handled yet. Waiting for Ken's description and own-board photos (no own-set photos exist yet); the P5 own-board check is open.
- **P5 closed without the own-board check (Ken, 2026-12-20).** The phone check and detection on Ken's board (hinge gap, printed logos) are done once own-set photos exist: P6 Step 5 (phone, real board) and P7 (evaluation). If detection fails there, the manual corner taps remain the fallback.

## P6: detector on Ken's board (2026-12-21, Ken)
- **No detector changes; the P5 detector is accepted as is on the own board. Reason: time.** Misses fall back to manual corner taps in the app.
- Evidence (`results/p6_own_detection_check/`, `scripts/eval_own_detection.py`, games g01–g05 only): corners returned on 137/152 photos (90.1%); on g01, fully hand-labelled, 27/31 correct (87.1%), median corner error 0.96% of the diagonal. Every g01 failure is "no corners returned", none a wrong board. Weakest game g04 (90° turned, oblique): 9/30 missed. One visibly wrong box in unlabelled games (g02 IMG_1539, one rank off).
- Test games g06–g08 were never loaded or run through the detector. The first report version named "IMG_1637" (a g06 file name) by misreading a blurry g02 thumbnail label; it was IMG_1539. Fixed in the summary. The only contact with g06–g08 was listing file names.
- The own test games are listed once, in `config.yaml` `own_set.test_games` (g06, g07, g08). `eval_own_detection.py` and the labelling tool's detector pre-fill refuse them.
- `data/own_set/splits.json` written 2026-12-21 as planned in the protocol: finetune g01–g04, val g05, test g06–g08. Not frozen yet: Task 6.3 Steps 3–4 (validation, hashes) run once all games are labelled. `load_own_set` reads only the requested splits, so building val never reads the test games' labels.
- **Deviation from the protocol (Ken, 2026-12-22):** all 8 own-set games were shot on the same day (2026-12-20/21), varied only in camera angle, height, side and spot. The protocol asked for the test games g06–g08 on other days and in other lighting. Recorded as a limitation in `docs/experiment_story.md` (chapter 8) and to be stated in the P7 report: own-test numbers do not cover new lighting.

## P6: own-set split frozen (2026-12-22)
- Split (`data/own_set/splits.json`): finetune g01–g04 (121 photos), val g05 (31), test g06–g08 (93). 245 photos, none skipped; g02–g04 start after ply 1 (starting position missed, `notes.txt`).
- Validated: no game in two splits; every labels.json lists exactly the photos on disk; every FEN comes from the game PGN; every photo has corners forming a valid quad; test 93 ≥ 50.
- Corner sources: 171 tapped by hand (g01 31 before the source field existed, 140 `manual`), 74 `prefill_confirmed` (g02–g04 only; test games could not use pre-fill).
- **Test frozen.** From now on test labels are never edited; P7 checks these hashes:
  - g06: 31 photos · labels.json SHA-256 `3b4b4da1155365558002ac93bd73d2de4bc0e90d4acd4d43060b3a9198a1d667` · photos SHA-256 (sorted file hashes, newline-joined) `2716eca5ccb74e24371c7cb5391580544f81e87e42d28413de202f1c99d69780`
  - g07: 31 photos · labels.json SHA-256 `b11a5ae6517d9bcee3db441edc5f5b2b58f64454f263c1bbfa29943fe390f19e` · photos SHA-256 (sorted file hashes, newline-joined) `a695f9a5fbac38dbe82c138bf506f2be01f657aff75709bc7b58c58d9e620f7c`
  - g08: 31 photos · labels.json SHA-256 `fb4263aa7152318521f4916bdb9acfb5d28dcfd5268b0ec4b8b5701b76717dbe` · photos SHA-256 (sorted file hashes, newline-joined) `790b393f5fc73199b3ab5106e8cecf48eb58e2eba0c3cc0efdf8e2d7d9097d54`

## P6 fine-tuning (2026-12-22) — chosen on own val (g05) only
- CNN: start `models/resnet18_chessred.pt`, lr 1e-4, 5 epochs, own patches repeated so they are ~50% of each batch (0.25 and 0.5 tried, the phase file's limit of 2) → `models/resnet18_finetuned.pt` (own-val macro-F1 0.981, best epoch 3). HOG+SVM: P3 settings (alpha 1e-5, empty-keep 0.3), own share 0.5 → `models/hog_svm_finetuned.joblib` (0.276). C/alpha not re-checked (optional in the phase file; the HOG gap is far beyond what alpha moves).
- `config.yaml` classifier paths now point to the fine-tuned models (app and scripts); `finetune.py --init` is pinned to the P4 model so a rerun does not start from the fine-tuned one.

## Scope change: P8 cut, README into P7 (Ken, 2026-12-22)
- P8 is reduced to the README only; no UI polish (P8 Task 8.1 dropped). The README task (P8 Task 8.2, incl. the model-weights release question) moves to P7 as Task 7.3. The clean-clone check (P8 Task 8.3) is not planned unless Ken asks.
- **Amended (Ken, 2026-12-22, later the same day):** P7 becomes the finalisation phase and absorbs P8. P8 = README + a small UI polish of `app/streamlit_app.py` only (layout, spacing, max width, title, step headers Upload → Board → Review → Best move, wording, hiding debug clutter, light theme in `.streamlit/config.toml`), done inside P7 for the demo screen recording on a laptop browser. No changes to recognition, detection, engine or anything that affects numbers; no new features; the phone flow must keep working. Order in P7: evaluation → story check → UI polish (before/after screenshots, Ken's OK before committing) → README → finish.
- **P7 rule (Ken, 2026-12-22):** test splits are opened once; no tuning or reruns after seeing test numbers. Anything that looks wrong is reported, not fixed (this replaces the phase file's "fix the bug and rerun").
- P6 closed 2026-12-22. Its last step, the phone check with the real board using the fine-tuned models, is done by Ken during P7 and does not block it.

## P7 close (2026-12-22, Ken)
- **Model weights released:** `resnet18_finetuned.pt` and `hog_svm_finetuned.joblib` attached to GitHub Release v1.0 (public repo), licensed CC BY-NC-SA 4.0 because they are trained on ChessReD; stated in the README and the release notes. The ChessReD-only models are not released (retrain with the scripts).
- Own-test gallery images (`results/final/gallery/`) are built from own photos and stay local (gitignored), like the P6 contact sheets.
- P7 and P8 closed: P8 merged into P7 (README + UI polish). The clean-clone check (P8 Task 8.3) was not done.

- **Repo cleanup before submission (Ken, 2026-12-22):** the 55 P5 detection gallery images (`results/p5_detection_val/gallery/`, ChessReD val photos with outlines) were removed from git (kept locally) and gitignored, so no ChessReD images are redistributed, as the README states. The only images left in git are charts (`results/final/figures/`, P4 training curves). The P6 Step 2 tick was committed with this cleanup.
