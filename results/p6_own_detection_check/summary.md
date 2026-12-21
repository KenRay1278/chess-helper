# P6: P5 board detector on own board, g01–g05 (report only)

Date 2026-12-21. Detector unchanged (P5 parameters, `config.yaml` detection settings). Games g01–g05 only;
test games g06–g08 not opened. Script: run ad hoc (not in the repo); numbers in `metrics.json`.
Contact sheets `sheet_gNN.jpg` (red = Ken's labelled corners, green = detection) are kept locally and not committed, because they are built from the own photos.

| Game | Photos | Corners returned | Labelled by Ken | Correct (vs labels) |
|---|---|---|---|---|
| g01 | 31 | 27 | 16 | 14 |
| g02 | 30 | 29 | 0 | – |
| g03 | 30 | 29 | 0 | – |
| g04 | 30 | 21 | 0 | – |
| g05 | 31 | 31 | 0 | – |
| **All** | **152** | **137 (90.1%)** | **16** | **14 (87.5%)** |

Median detection time 1.8 s per photo (12 MP, laptop CPU).

## Findings
- **Measured (g01, 16 labelled photos):** every photo where the detector returned corners was correct. The 2 failures (IMG_1493, IMG_1496) are photos where it returned no corners.
- **No corners on 15 photos:** g01 ×4, g02 ×1, g03 ×1, g04 ×9. Almost all have confidence ≈ 1.0 but no corners, which means the lattice it found ran past the image edge. A likely cause (not checked) is the dark outer frame or the printed coordinates being taken as extra grid lines.
- **g04 is the weak game** (9/30 missed): the board is turned 90° (White on the left) and shot at an angle, with clothing and a bag in frame.
- **Visual check of unlabelled games (thumbnails only, not measured):** nearly all green boxes sit on the 8×8 area. One visible mistake: g02 IMG_1637, where the box is about one rank too high. The hinge gap between ranks 4 and 5 and the logos on d1/e1/d8/e8 did not visibly break detection.
- The app's manual-corner fallback covers the photos where no corners are returned.

Next: the measured success rate should be recomputed once Ken has labelled g02–g05. No detector changes without Ken's decision.
