# Progress report: P6 Tasks 6.1–6.2, own-set tools (2026-12-13)

This report is for Claude chat. The previous report is `docs/reports/2026-12-13-P3-report.md`. Ken's decision: do Tasks 6.1–6.2 before P4, so Ken can photograph while P4 trains. Tasks 6.3–6.4 and P4 have **not** started.

## Status

| Item | State | Verification |
|---|---|---|
| 6.1 `own_set.py` + `scripts/own_set_prepare.py` | Done | 7 tests in `tests/test_own_set.py` |
| 6.1 protocol `docs/own_set_protocol.md` | Done | includes Ken's own-board rules |
| 6.1 8 PGNs + printable move sheets | Done | all legal in python-chess |
| 6.2 labelling tool `scripts/label_own_set.py` | Done | 1 AppTest + browser test on 3 ChessReD images |

Full suite: **115 passed** (107 + 8).

## The 8 games (`docs/own_set_pgn/`)

| Game | Players | Plies | Castling in plies 1–30 | Split (planned) |
|---|---|---|---|---|
| g01 | Anderssen – Kieseritzky 1851 | 45 | none | finetune |
| g02 | Anderssen – Dufresne 1852 | 47 | W O-O | finetune |
| g03 | Kasparov – Topalov 1999 | 87 | W O-O-O, B O-O-O | finetune |
| g04 | Rotlewi – Rubinstein 1907 | 50 | both O-O | finetune |
| g05 | Byrne – Fischer 1956 | 82 | B O-O | val |
| g06 | Botvinnik – Capablanca 1938 | 81 | both O-O | test |
| g07 | Deep Blue – Kasparov 1997 | 37 | W O-O | test |
| g08 | Karpov – Kasparov 1985 (WCh g16) | 80 | both O-O | test |

- In every game both queens stay on the board for all 30 photographed plies.
- At most 8 captures in the first 30 plies; 1–4 bishops are left at ply 30.
- First pick for g08 was Fischer – Spassky 1972 g6. It was replaced because 3 pairs of pieces are traded in plies 15–20 and only 2 bishops are left.
- The move lists were written from memory. Every game was checked to be legal, and the three games that end in mate (g01, g02, g05) do end in mate. The labels come from the PGN either way, so a wrong historical move would not affect label correctness.
- Move sheets (`gNN_moves.txt`) list one ply per line with a tick box and the photo number (photo number = ply number; photo 0 = start), and stop at ply 30 (31 photos per game, 248 in all, 93 in test).

## Labelling tool
- Per photo, Ken taps a1, h1, h8, a8. Each corner takes two taps: a rough tap on the whole photo, then an exact tap on a zoomed crop (1/6 of the photo side). This keeps phone taps precise.
- Check view: the grid, plus a disc with the expected piece letter at every occupied square (white disc = White, black disc = Black).
- Buttons: Save (atomic write of `labels.json`, then jumps to the next unlabelled photo), Redo, Copy previous, Mark skip / Unskip, Prev / Next / Next unlabelled.
- **Test:** 3 ChessReD2K **train** images in a fake game folder, with FENs from the ChessReD labels. Photos 1 and 3 were labelled on a 1024 px laptop viewport, photo 2 at 375×812 (phone). Saved corners vs ChessReD corners: max error **0.21% / 0.40% / 0.23%** of the board diagonal (≤ 10 px). The P3 corner-success threshold is 2%. No console or server errors.
- **Fixed during testing:** black letters were unreadable on black pieces, so letters now sit on discs. On the phone the photo started below the fold, so navigation moved to the bottom. Save was below the diagram, so the actions now sit under the photo.
- **Known limit:** after a phone rotation or window resize, the tap component keeps its old height and can cut off the bottom of the photo. Reloading the page fixes it; saved labels are kept. This is in the protocol.

## Deviations / notes
- Ken's own-board rules (halves together, hinge propped, …) were not in `docs/decisions.md` before. They are now recorded there in the 2026-12-13 order-change entry.
- `own_set.photo_plies` (ply + FEN per photo) was added next to `photo_fens`, because `labels.json` needs the ply. `read_skip` parses `notes.txt` (integers per line, `#` starts a comment).
- Game folders `data/own_set/raw/g01…g08` with `game.pgn` were created, and the PGNs were copied to `data/own_set/pgn/` (gitignored).
- Nothing was pushed (pushing waits for the end of P6).

## How Ken starts
See `docs/own_set_protocol.md`. In short: print the move sheets → shoot a game (≈ 15–20 min) → copy the original JPGs to `data/own_set/raw/gNN/` → `python scripts/own_set_prepare.py --game data/own_set/raw/gNN` → `streamlit run scripts/label_own_set.py --server.address 0.0.0.0 -- --game data/own_set/raw/gNN`. Labelling takes ≈ 10–15 min per game with a hand-held phone (≈ 20–30 s per photo), or ≈ 5 min if the phone stayed fixed and Copy previous works.

## Next
Waiting for Ken before P4 (ResNet-18).
