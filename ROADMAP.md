# AR Chess Assistant — Implementation Roadmap

> **For agentic workers:** work one phase file at a time from `docs/phases/`, task by task, ticking `- [ ]` steps as you go. If the superpowers skills are installed, use superpowers:executing-plans (or subagent-driven-development).

**Goal:** A Streamlit app, opened on a phone, that turns a photo of a physical chessboard into a corrected position and draws the engine's best move as an arrow on the photo, plus an honest evaluation of a ResNet-18 vs HOG+SVM square classifier and a classical board detector.

**Architecture:** Classical board detection (Canny + Hough → 4 corners) → homography → 64 square patches cut from the original photo with upward context → 13-class classifier → user review → FEN → local Stockfish (StockfishOnline API fallback) → arrow via inverse homography. Built "working app first": Phase 1 runs end-to-end with manual corners and manual pieces; later phases replace manual parts.

**Tech stack:** Python 3.11, OpenCV, NumPy, scikit-image, scikit-learn, PyTorch (CUDA 12.8 build) + torchvision ResNet-18, python-chess, Streamlit + streamlit-image-coordinates, requests, matplotlib, pytest.

**Spec:** `docs/specs/2026-12-11-ar-chess-assistant-design.md` · **Decisions:** `docs/decisions.md` · **Rules:** `CLAUDE.md`

## Global Constraints
- Python 3.11; PyTorch from the cu128 index (RTX 5050 needs CUDA ≥ 12.8); inference must also work on CPU.
- Dataset: ChessReD2K only, **official** split 1,442 train / 330 val / 306 test images, split by game.
- Own set: split by game; test split ≥ 50 board configurations from separate sessions; frozen before any fine-tuning.
- 13 classes: `["empty","P","N","B","R","Q","K","p","n","b","r","q","k"]`.
- Main CNN: ImageNet-pretrained torchvision ResNet-18; baseline: HOG + SVM; both always trained and evaluated on identical patches and splits.
- Engine: local Stockfish via python-chess first (path in `config.yaml`, fixed time limit), StockfishOnline REST API as the fallback (depth ≤ 15, timeout ~10 s), behind `engine.get_best_move(fen)` (decision 2026-12-12).
- App served with `--server.address 0.0.0.0`, opened at `http://<laptop-IP>:8501`; photo input via `st.file_uploader` (no camera API over HTTP).
- All recognition metrics computed before manual correction; test splits used only in Phase 7.
- `data/`, `models/`, raw photos never committed.

## Review Focus
Inputs the design implies but nothing obviously exercises; each has a test in the owning task.
1. **Phone photos with EXIF rotation** (portrait shots stored sideways): must display and process upright → `imageio.load_image` test (P1, Task 1.4).
2. **Large photos (12 MP+)**: detection runs on a downscaled copy, corners scaled back exactly; patches cut from full resolution → `recognize` scaling test (P4, Task 4.3) and detection scaling test (P5, Task 5.1).
3. **Board not found / partly out of frame / blank image**: detector returns `None`, app falls back to manual corners without crashing → P5, Task 5.1 and 5.3.
4. **Invalid recognised position** (no king, two kings, pawn on rank 1/8, side not to move in check): validation lists readable reasons and the engine is not called → P1, Task 1.2.
5. **Engine unavailable or game already over** (API timeout/HTTP error/bad JSON; checkmate or stalemate position): clear message, no crash, the other engine tried → P1, Task 1.3.

## Phases

| # | Phase | File | Depends on | Status |
|---|---|---|---|---|
| P0 | Setup: env, GPU check, repo skeleton, ChessReD2K data | `docs/phases/P0-setup.md` | — | - [x] |
| P1 | App skeleton: manual corners → manual pieces → FEN → engine → arrow | `docs/phases/P1-app-skeleton.md` | P0 | - [x] |
| P2 | Patches + ChessReD2K loader + cached patch dataset | `docs/phases/P2-patches.md` | P1 | - [x] |
| P3 | Metrics + HOG+SVM baseline (+ choose patch height factor) | `docs/phases/P3-baseline.md` | P2 | - [x] |
| P4 | ResNet-18 classifier, recognition pipeline, plugged into app | `docs/phases/P4-cnn.md` | P3 | - [x] |
| P5 | Classical board detection + orientation guess, plugged into app | `docs/phases/P5-board-detection.md` | P4 | - [x] |
| P6 | Own chess set: protocol, labelling tool, collection, fine-tuning | `docs/phases/P6-own-set.md` | P4 (tools need P1–P2) | - [x] |
| P7 | Final evaluation on test splits, figures, summary, gallery, README + small UI polish (from P8) | `docs/phases/P7-evaluation.md` | P5, P6 | - [x] |
| P8 | ~~Polish: phone UX, speed, errors, README~~ merged into P7 2026-12-22: README + small UI polish done there | `docs/phases/P8-polish.md` | — | - [x] merged |

**Parallel track (Ken):** once the chess set arrives and P6 Tasks 6.1–6.2 are done, Ken collects and labels photos (P6 Task 6.3) while Claude Code continues P4–P5.

## Results log
Key numbers are recorded in each phase file's "Results" section and finally in `results/summary.md`.
