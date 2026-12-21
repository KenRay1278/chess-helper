# P6: P5 board detector on own board, g01–g05 (report only)

Date 2026-12-21. Detector unchanged (P5 parameters, `config.yaml` detection settings). Games g01–g05 only;
test games g06–g08 not opened. Reproduce: `python scripts/eval_own_detection.py` (refuses `own_set.test_games`).
Numbers in `metrics.json`. Contact sheets `sheet_gNN.jpg` (red = Ken's labelled corners, green = detection) are kept
locally and not committed, because they are built from the own photos.

| Game | Photos | Corners returned | Labelled by Ken (manual) | Correct (vs labels) |
|---|---|---|---|---|
| g01 | 31 | 27 | 31 | 27 |
| g02 | 30 | 29 | 0 | – |
| g03 | 30 | 29 | 0 | – |
| g04 | 30 | 21 | 0 | – |
| g05 | 31 | 31 | 0 | – |
| **All** | **152** | **137 (90.1%)** | **31** | **27 (87.1%)** |

Median detection time 1.7 s per photo (12 MP, laptop CPU). On the 27 correct g01 photos the median corner error is
0.96% of the board diagonal (max 1.12%).

## Findings
- **Measured (g01, all 31 photos labelled by hand):** 27/31 correct. Every photo where the detector returned corners was
  correct; the 4 failures (IMG_1493, IMG_1496, IMG_1516, IMG_1518) are photos where it returned no corners.
- **No corners on 15 photos:** g01 ×4, g02 ×1, g03 ×1, g04 ×9. Almost all have confidence ≈ 1.0 but no corners, which
  means the lattice it found did not fit inside the image. A likely cause (not checked) is the dark outer frame or the
  printed coordinates being taken as extra grid lines.
- **g04 is the weak game** (9/30 missed): the board is turned 90° (White on the left) and shot at an angle, with
  clothing and a bag in frame.
- **Visual check of unlabelled games (thumbnails only, not measured):** nearly all green boxes sit on the 8×8 area. One
  visible mistake: g02 IMG_1539 (confidence 0.93), where the box is one rank too far towards the far side. (The first
  version of this report named it "IMG_1637": a misreading of the blurry thumbnail label; IMG_1637 is a g06 photo and
  was never loaded.) The hinge gap between ranks 4 and 5 and the logos on d1/e1/d8/e8 did not visibly break detection.
- The app's manual-corner fallback covers the photos where no corners are returned.

Decision (Ken, 2026-12-21): detector accepted as is, no changes (see `docs/decisions.md`).

## Rerun 2026-12-22: g01–g05 all labelled (`metrics.json` now holds this run)
| Game | Photos | Corners returned | Correct vs labels | Label source |
|---|---|---|---|---|
| g01 | 31 | 27 | 27 | all manual |
| g02 | 30 | 29 | 28 | 27 pre-fill confirmed, 3 manual |
| g03 | 30 | 29 | 29 | 28 pre-fill confirmed, 2 manual |
| g04 | 30 | 21 | 21 | 19 pre-fill confirmed, 11 manual |
| g05 | 31 | 31 | 31 | all manual |
| **All** | **152** | **137 (90.1%)** | **136 (89.5%)** | |

- **Unbiased estimate: g01 + g05 (every photo tapped by hand, no pre-fill used): 58/62 = 93.5%.** Pre-fill-confirmed
  labels agree with the detector by construction (74/74), and the manual labels in g02–g04 are mostly photos where the
  detector had failed (62/78 = 79.5% on all manual labels), so neither of those rates is fair alone.
- **One wrong board accepted** (first on any data so far): g02 IMG_1539, corners off by 9.1% of the diagonal (one rank),
  confidence 0.93. Ken retapped it by hand. All other failures are "no corners returned".
- Median corner error on hand-labelled successes: 0.82% of the diagonal.
