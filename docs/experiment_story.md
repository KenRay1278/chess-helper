# Experiment story: AR Chess Assistant

Source material for the presentation. Chronological: each chapter adds what was tried, the numbers, and what they mean.
**Every session appends here** when it produces a number (see CLAUDE.md). Numbers come from `results/<experiment>/metrics.json`
and the phase files' Results sections; the source is named in each chapter.

Metric reminder: **per-square accuracy** = share of the 64 squares classified right; **macro-F1** = F1 averaged over all
13 classes (empty + 12 pieces), so rare pieces (queens, kings) count as much as empty squares; **complete-board
accuracy** = share of photos with all 64 squares right (what a user needs: one wrong square = wrong position).

---

## 1. The goal (2026-12-10)
A phone photo of a real chessboard → the position → the best move from a chess engine → an arrow drawn on the real
board in the photo. Pipeline: find the board (4 corners) → cut the photo into 64 square patches → classify each
patch into 13 classes → user checks/corrects → FEN → Stockfish → arrow via the board's homography.

**Two models compared throughout**, always on identical patches and splits:
- **HOG + linear SVM**: classical computer vision baseline (hand-made gradient features).
- **ResNet-18 CNN**: ImageNet-pretrained, fine-tuned (deep learning).

## 2. Data: ChessReD2K (P0, 2026-12-11)
- Public dataset ChessReD (10,800 photos of real games); its subset **ChessReD2K = 2,078 photos from 20 games** has
  annotated board corners and piece positions. Three phones (Huawei P40 Pro, iPhone 12, Galaxy S8), square
  3024–3072 px photos. Licence CC BY-NC-SA 4.0.
- Official split **by game** (a game is never in two splits): **1,442 train / 330 val / 306 test** photos.
- Cut into 64 patches each: **92,288 train · 21,120 val · 19,584 test patches** (64 × 128 px; the patch reaches half a
  square upward so tall pieces fit).
- Rule kept all project long: all choices on **val**; test is opened only once, in the final evaluation (P7).
- *Source: docs/phases/P0-setup.md, P2-patches.md, P3-baseline.md.*

## 3. Working app first, with manual input (P1, 2026-12-12)
- Before any machine learning: the full app with **manual corner taps and manual piece entry** → FEN → engine → arrow.
  Tested on a ChessReD photo and on Ken's phone over Wi-Fi (passed).
- Engine: the online Stockfish API rate-limits hard (HTTP 429), so a **local Stockfish** is the main engine and the API
  the fallback. Start position → e2e4 in 1.6 s.
- *Slide line:* "End-to-end first, then replace each manual step with computer vision."

## 4. How tall should a patch be? (P3, 2026-12-13)
- A piece stands on its square but sticks up into the square above it. The patch therefore reaches upward by a
  *height factor* (share of a square). Chosen with the HOG+SVM on val (300 train photos):

| height factor | 0.25 | **0.5** | 1.0 | 1.5 |
|---|---|---|---|---|
| val macro-F1 | 0.677 | **0.694** | 0.687 | 0.667 |

- **0.5 chosen** (best in both sweeps, an interior optimum). *Source: results/p3_hf_sweep_sgd/.*

## 5. Baseline: HOG + SVM on ChessReD2K (P3, 2026-12-13)
- Trained on all 1,442 train photos (92,288 patches); grid over regularisation (alpha) and keeping only 30% of the
  many empty squares. Best: alpha 1e-5, empty-keep 0.3.
- **Val: per-square accuracy 0.940 · macro-F1 0.771 · complete-board accuracy 0.085** (28 of 330 boards fully right;
  3.9 wrong squares per board on average). ~91 ms per board on the CPU (first run; the `metrics.json` holds the 1e-6 grid rerun on a busier machine, 175 ms/board: P3 phase file. *Corrected 2026-12-22 (story check): the source was named without this caveat.*)
- Weakest classes: queens (F1 0.65 white / 0.59 black), bishops (0.68 / 0.75). Empty squares: 0.997.
- *Slide line:* "94% of squares right sounds good, but only 8.5% of whole boards are right: one error spoils the position."
- *Source: results/p3_hog_svm_val/.*

## 6. CNN: ResNet-18 on ChessReD2K (P4, 2026-12-14)
- 10 epochs, AdamW + cosine schedule, ~19 min per run on the RTX 5050 laptop GPU. Three runs on val:

| learning rate / loss | val macro-F1 | per-square acc | complete-board acc |
|---|---|---|---|
| **3e-4 / plain** | **0.9983** | 0.9998 | 0.985 |
| 3e-4 / class-weighted | 0.9982 | 0.9997 | 0.979 |
| 1e-4 / plain | 0.9972 | 0.9995 | 0.967 |

- **Chosen CNN, val: per-square 0.9998 · macro-F1 0.998 · complete boards 0.985 (325 of 330).** All 5 errors are
  piece-type mix-ups within one colour (knight→pawn, king→queen…); never empty vs occupied, never the wrong colour.
- Speed: 18 ms per board on the GPU, 373 ms on the CPU.
- **CNN vs HOG+SVM on val: complete boards 98.5% vs 8.5%.**
- *Slide line:* "Deep learning wins clearly on the benchmark: 325/330 boards perfect vs 28/330."
- *Source: results/p4_cnn_lr3e-4/, p4_cnn_lr3e-4_w/, p4_cnn_lr1e-4/.*

## 7. Finding the board automatically (P5, 2026-12-14)
- Classical CV, no learning: Canny edges → Hough lines → fit a 9×9 lattice of grid lines → pick the 8×8 window with
  the strongest light/dark checker pattern → refine lines → 4 corners.
- Developed step by step on a 60-photo val subset; success rate per iteration:
  0.617 → 0.850 (checker contrast) → 0.900 (better lattice score) → 0.933 (line refinement) → **0.983** (several
  candidate lattices, so a checkered carpet no longer wins).
- **Full val (330 photos): 92.4% found (305/330)**, mean corner error 8.7 px (0.4% of the board diagonal). All 25
  failures are "no board found" (the app then asks for 4 taps); **no wrong board was ever accepted.**
- With detected corners + CNN: **91.5% of val photos fully right** (302/330, failures counted as wrong).
- **Orientation guess** (which side is White?) from where the pieces stand: 84.9% right on detected boards; a rule
  "pawns can't be on rank 1/8" raised it from 0.80 to 0.86 on ground truth.
- Detection takes 1.15 s per photo on the laptop CPU.
- *Source: results/p5_detection_val/, docs/phases/P5-board-detection.md.*

## 8. Our own chessboard: collecting data (P6, 2026-12-13 → 2026-12-21)
- To test the real use case: Ken's own magnetic folding board. 8 well-known historical games replayed and
  photographed **after every move** (~30 moves each). **All 8 games were shot on the same day (2026-12-20/21).**
  Between games only the camera angle, camera height, the side of the board and the spot (table, background)
  changed; lighting and day were the same. Board quirks: a hinge gap between ranks 4 and 5, printed logos on d1/e1/d8/e8, text
  on a1/h8.
- Split by game: **g01–g04 fine-tune (121 photos) · g05 val (31) · g06–g08 test (frozen before any fine-tuning).**
- Labels: the position comes from the game's move list; Ken taps the 4 corners per photo in a labelling tool.
- **245 photos in total**: g01 31, g02–g04 30 each, g05 31, g06–g08 31 each → **finetune 121 · val 31 · test 93**
  (none discarded). **171 of 245 corner sets (70%) were tapped by hand**, including all 124 val and test photos; the
  other 74 (g02–g04 only) were proposed by the board detector and confirmed by Ken (see chapter 9).
- Test split frozen 2026-12-22 (SHA-256 of labels and photos recorded) **before any fine-tuning**.
- **Limitation:** the test games g06–g08 share the day and the lighting conditions with the training games g01–g05
  (the protocol had planned other days and lighting for the test games). Own-test results therefore measure new
  games, angles and spots, not new lighting; they are likely optimistic for a different room or time of day.
- *Source: docs/own_set_protocol.md, docs/phases/P6-own-set.md.*

## 9. Does the board detector work on our board? (P6, 2026-12-21)
- P5 detector unchanged, run on g01–g05 (152 photos). It returned corners on **137/152 (90.1%)**.
- On g01 (31 photos, hand-labelled): **27/31 correct (87.1%)**, corner error 0.96% of the diagonal. Every failure
  was again "no board found", never a wrong board. Weakest game g04 (board turned 90°, oblique, clutter): 9/30 missed.
- The hinge gap and the printed logos did not visibly break detection.
- **Update 2026-12-22, all of g01–g05 labelled:** 136/152 correct (89.5%). Fairest number, from the two games
  where every photo was tapped by hand, no pre-fill (g01, g05): **58/62 = 93.5%**, close to ChessReD val (92.4%). For the first time **one wrong
  board was accepted** (g02 IMG_1539, one rank off); all other failures are "no board found".
- Decision (Ken): **keep the detector as is** (time); misses fall back to manual taps.
- Used as a labelling aid: the tool pre-fills the detector's corners, Ken confirms or retaps (g02–g04: 74 of 90
  photos confirmed from the detector, 16 tapped by hand).
- *Source: results/p6_own_detection_check/.*

## 10. Domain gap: the ChessReD models on our board (P6 Task 6.4 Step 3, 2026-12-21)
- Both models trained only on ChessReD2K, tested on own val (g05: 31 photos, 1,984 squares), corners from labels:

| | per-square acc | macro-F1 | complete boards | wrong squares / board |
|---|---|---|---|---|
| CNN, ChessReD val | 0.9998 | 0.998 | 98.5% | 0.02 |
| **CNN, own val (g05)** | **0.612** | **0.258** | **0 / 31** | **24.8** |
| HOG+SVM, ChessReD val | 0.940 | 0.771 | 8.5% | 3.9 |
| **HOG+SVM, own val (g05)** | **0.534** | **0.148** | **0 / 31** | **29.8** |

- **Where the CNN fails:** it still finds the pieces (98.6% of occupied squares found, 100% of empty squares kept
  empty) and their colour (97.8%), but **not the piece type**: it calls most pieces a king (predicted 285 white kings
  and 363 black kings; there are 31 of each). Ken's pieces seen from above look like ChessReD kings to it.
- On the fine-tune games (g01–g04) the CNN's empty/occupied call agrees with the labels on 97.1% of squares (7,744 squares; this number had no stored source and was recomputed in the P7 story check: 0.9707, confirmed); g01 is
  worst (white pieces shot straight down in bright light blend into white squares). Labels checked: correct.
- *Slide line:* "98.5% → 0%: a model that is near-perfect on the benchmark fails on a new chess set. Occupancy and
  colour transfer; piece shape does not. This is why we fine-tune on our own photos."
- *Source: results/p6_before_val/.*

## 11. Fine-tuning on our own photos (P6 Task 6.4 Step 4, 2026-12-22)
- Both models retrained on **ChessReD2K train (92,288 patches) + own fine-tune games g01–g04 (121 photos, 7,744
  patches)**. The own patches are repeated so they make up a chosen share of every batch; two shares tried, chosen
  on own val (g05) only. The test games stayed frozen and unused.
- CNN: starts from the ChessReD model, learning rate 1e-4 (lower, to keep what it learned), 5 epochs, 18.5 min on the
  laptop GPU for the chosen run. HOG+SVM: same settings as on ChessReD (P3), 66 s to fit.

| own share of each batch | CNN own-val macro-F1 | HOG+SVM own-val macro-F1 |
|---|---|---|
| 25% | 0.954 | 0.264 |
| **50% (chosen)** | **0.981** | **0.276** |

- **Own val (g05, 31 photos): before → after fine-tuning**

| | per-square acc | macro-F1 | complete boards | ≤ 1 wrong square | wrong squares / board |
|---|---|---|---|---|---|
| CNN before | 0.612 | 0.258 | 0 / 31 | 0% | 24.8 |
| **CNN after** | **0.991** | **0.981** | **17 / 31 (54.8%)** | **90.3%** | **0.55** |
| HOG+SVM before | 0.534 | 0.148 | 0 / 31 | 0% | 29.8 |
| HOG+SVM after | 0.659 | 0.276 | 0 / 31 | 0% | 21.8 |

- **Did the CNN forget ChessReD?** No: ChessReD val macro-F1 0.9983 → 0.9989, complete boards 98.5% → 97.9%
  (325 → 323 of 330). HOG+SVM lost some: 0.771 → 0.721 macro-F1, 8.5% → 5.5% complete boards.
- **What is left for the CNN:** 17 wrong squares in 31 photos, all on **Black** pieces: rook read as bishop (6),
  pawn missed as empty (6), bishop read as king (3), king read as queen (2). White pieces are perfect, and no colour
  errors at all. Black pieces on dark squares are the hard case.
- *Slide line:* "121 own photos fix the CNN: 0 → 55% fully correct boards and 90% of boards with at most one wrong
  square (one tap to fix in the app), without forgetting the benchmark. The classical HOG+SVM can't learn the new
  set (0 boards), so the CNN is the model the app uses."
- *Source: results/p6_finetune_cnn_val/, results/p6_finetune_hog_val/.*

## 12. Final test results (P7, 2026-12-22)
- The test splits were opened **once**: ChessReD2K test (306 photos, 4 games never used before) and own test (g06–g08,
  93 photos, frozen 2026-12-22; SHA-256 checked before loading: match). Models frozen as they were after P6. No tuning
  or rerun after the numbers were seen. Recognition measured before any manual correction. Run time 17 min.
- **Recognition with labelled corners** (classifier only):

| | ChessReD2K test: macro-F1 · complete boards | own test: per-square · macro-F1 · complete boards · wrong squares / board |
|---|---|---|
| HOG+SVM, ChessReD only | 0.802 · 8.8% | 0.534 · 0.130 · 0 / 93 · 29.8 |
| CNN, ChessReD only | **0.999 · 98.0%** | 0.613 · 0.250 · 0 / 93 · 24.8 |
| HOG+SVM fine-tuned | 0.756 · 4.9% | 0.620 · 0.218 · 0 / 93 · 24.3 |
| **CNN fine-tuned (app)** | 0.998 · 96.7% | **0.932 · 0.802 · 2 / 93 (2.2%) · 4.3** |

- **ChessReD2K test confirms val:** CNN 98.0% complete boards (val 98.5%), HOG+SVM 8.8% (val 8.5%). Fine-tuning on
  our photos costs the CNN little on ChessReD (96.7%).
- **Own test is far below own val.** CNN fine-tuned: macro-F1 0.802 (own val 0.981), complete boards 2.2% (own val
  54.8%), ≤ 1 wrong square on 4.3% of boards (own val 90.3%). Errors are spread: most boards have 2–6 wrong squares.
  Fine-tuning still helps a lot (macro-F1 0.250 → 0.802), but 4 fine-tune games + 1 val game did not cover the test
  games' camera angles. Own val (g05) turned out to be an easy, unrepresentative game for choosing the model.
- **Unseen configurations only** (87 of 93 photos; 6 dropped because their position also occurs in a fine-tune or
  val photo): CNN fine-tuned macro-F1 0.801, complete boards 2.3% (2/87): the same as the full own test, so
  memorised positions did not inflate the result.
- **Board detection:** ChessReD2K test 92.5% correct (285/306 returned a board, 2 wrong boards accepted), median
  corner error 0.39% of the diagonal. **Own test only 52.7%** (51/93 returned, 49 correct, 2 wrong): g07 29/31, but g06
  13/31 and g08 9/31. On g01–g05 it was 89.5%: the test games' angles break the detector far more often.
- **End to end** (detected corners, failures count as wrong): CNN fine-tuned 90.5% complete boards on ChessReD2K test,
  1.1% on own test. With the guessed orientation (fully automatic): 88.6% and 1.1%. The orientation guess was right
  on 97.9% (ChessReD) and 100% (own, 49 boards) of the correctly detected boards.
- **Arrow** (own test, 51 photos with a detected board): both arrow ends in the right squares on **49/51 = 96.1%**;
  the 2 misses are the 2 wrongly accepted boards. **Speed:** median 2.0 s per scan (detection + CNN + orientation)
  on both GPU and CPU (detection dominates); Stockfish 1.0 s on top.
- **Error analysis** (own test, CNN fine-tuned, labelled corners; `results/summary.md`):
  - Hardest classes: White king (F1 0.22; read as queen 57 times), kings and bishops in general (B→K 41, b→k 30),
    black rook read as king (35).
  - **Logo squares d1/e1/d8/e8:** 21.5% of squares wrong vs 6.8% elsewhere. But that is where the kings and queens
    stand: K/Q error is 24.2% on logo squares and 44.8% elsewhere, so **the logos are not the cause; the piece types are.**
    Text squares a1/h8: 1.1% wrong.
  - **Hinge (ranks 4–5):** 8.2% of occupied squares wrong vs 11.2% on other squares: **the hinge gap does not hurt.**
  - **Dark squares double the error for both colours:** black pieces 13.2% on dark vs 6.8% on light; white pieces
    18.0% vs 7.7%. So the P6 "black pieces on dark squares" problem is really a **dark-square** problem: on our
    black-and-white board, black squares hide the outline of black pieces and the dark square edges confuse white
    ones.
- **Proposal criteria:** CNN beats HOG+SVM on both test sets (met); own-test macro-F1 ≥ 0.85 (0.802, **not met**) and
  complete boards ≥ 60% (2.2%, **not met**); arrow ≥ 95% (96.1%, met); ≤ 5 s per scan (2.0 s, met).
- *Slide line:* "On the benchmark the CNN is near-perfect (98% of boards). On our own board, in new games and angles,
  it gets 93% of squares right but only 2% of whole boards. In the app, one photo means about 4 taps to fix the position.
  More own games from more angles are the next step."
- *Source: results/final/metrics.json, results/summary.md, results/final/figures/.*

<!-- Next chapter (append below): 13. App polish and demo (P7, folded-in P8). -->
