# ChessReD / ChessReD2K data format

Source: 4TU.ResearchData, ChessReD version 2 (licence CC BY-NC-SA 4.0, see `docs/decisions.md`).
Downloaded: `annotations.json` (22,204,010 B) and `chessred2k.zip` (4,680,150,747 B). Regenerate this overview with `python scripts/inspect_chessred.py`.

## Folder layout
```
data/chessred/
  annotations.json        # one JSON for all 10,800 ChessReD images
  images/<game_id>/G<ggg>_IMG<mmm>.jpg   # from chessred2k.zip (ChessReD2K games only)
```
Image paths come from `images[i]["path"]`, relative to `data/chessred/`.

## JSON keys
Top level: `info`, `images`, `annotations`, `categories`, `splits`.

- `images[]`: `{file_name, path, camera, height, width, game_id, move_id, id}`.
  - `id` is the image id used everywhere else. Resolutions: 3072×3072 (Huawei P40 pro) and 3024×3024 (iPhone 12, Galaxy S8). Square images.
- `annotations.pieces[]`: `{image_id, category_id, chessboard_position, id, bbox}`.
  - One record per **occupied** square. `chessboard_position` is algebraic (`"a8"`). **Empty squares have no record** (category 12 `empty` is never used); every square without a piece is empty.
  - `bbox` = `[x, y, w, h]` in pixels; present only for ChessReD2K images.
- `annotations.corners[]`: `{image_id, corners: {top_left, top_right, bottom_right, bottom_left}, id}`, each corner `[x, y]` in pixels. 2,078 records = exactly the ChessReD2K images.
- `categories[]`: `{id, name}`, 13 entries (below).
- `splits`: `train`/`val`/`test` (full ChessReD: 6,479 / 2,192 / 2,129) and `chessred2k` → `train`/`val`/`test`, each `{image_ids: [...], n_samples}`.
  - **ChessReD2K: 1,442 / 330 / 306** (verified). 20 games: 0, 6, 19, 22, 28, 33, 38, 41, 42, 47, 56, 58, 61, 72, 76, 78, 83, 87, 91, 99.

## Category id → `position.CLASSES`
| id | name | class | | id | name | class |
|---|---|---|---|---|---|---|
| 0 | white-pawn | `P` | | 6 | black-pawn | `p` |
| 1 | white-rook | `R` | | 7 | black-rook | `r` |
| 2 | white-knight | `N` | | 8 | black-knight | `n` |
| 3 | white-bishop | `B` | | 9 | black-bishop | `b` |
| 4 | white-queen | `Q` | | 10 | black-queen | `q` |
| 5 | white-king | `K` | | 11 | black-king | `k` |
| 12 | empty (unused) | `empty` | | | | |

Note the dataset orders rook before knight; `CLASSES` orders N, B, R. Map by name, never by id.

## Corners → oriented corners
Corner names are given **relative to White's view** (dataset description), not to the image. So the expected mapping is:

| JSON key | board corner |
|---|---|
| `bottom_left` | a1 |
| `bottom_right` | h1 |
| `top_right` | h8 |
| `top_left` | a8 |

This gives oriented `corners` (a1, h1, h8, a8) directly. **To verify visually in P2 Task 2.2** (draw the square labels on a few images), The points are the corners of the 8×8 playing area, not the outer frame (seen in the P1 app test on G019_IMG000).
