# Own chess set: photo protocol (P6 Task 6.3)

Goal: photos of Ken's own board for 8 recorded games, one photo after every ply. The piece labels come from the game record, so **the board in each photo must match the move sheet exactly**.

## Once, before the first game
1. Print the 8 move sheets: `docs/own_set_pgn/g01_moves.txt` … `g08_moves.txt` (one page each). Each line is one ply and the photo to take after it, e.g. `[ ] 12. ...Nf6  -> photo 24`. Tick the box as you go.
2. Phone camera settings:
   - Save photos as **JPG**, not HEIC (iPhone: Settings → Camera → Formats → *Most Compatible*).
   - Date and time set automatically. The photos are put in order by the time they were taken.
   - No burst mode, no Live/Portrait mode, no filters. Normal 1× lens, flash off.
3. The game folders already exist: `data/own_set/raw/g01` … `g08`, each with its `game.pgn`.

## Board rules (every game)
- Push the two board halves **tightly together** (no gap at the hinge).
- **Prop up the hinge** so the board lies flat.
- **Whole board in frame**, all four corners of the playing area visible, with a little margin.
- Hold the phone **upright** (portrait).
- **No hands in the frame** when you press the shutter.
- **Never move the board within a game.** Moving the phone is fine.
- Put each piece in the middle of its square. Captured pieces go off the board and out of the frame.

## One game = one session
Vary the conditions **between** games, not within a game. Suggested plan:

| Game | Players (move sheet) | Split | Camera side | Angle | Light |
|---|---|---|---|---|---|
| g01 | Anderssen – Kieseritzky 1851 | finetune | White's side | near top-down | daylight |
| g02 | Anderssen – Dufresne 1852 | finetune | Black's side | ~20° | daylight |
| g03 | Kasparov – Topalov 1999 | finetune | left side | ~40° oblique | lamp |
| g04 | Rotlewi – Rubinstein 1907 | finetune | right side | ~30° | evening, room light |
| g05 | Byrne – Fischer 1956 | **val** | White's side | ~40° | lamp |
| g06 | Botvinnik – Capablanca 1938 | **test** | Black's side | near top-down | other day, daylight |
| g07 | Deep Blue – Kasparov 1997 | **test** | left side | ~30° | other day, evening |
| g08 | Karpov – Kasparov 1985 | **test** | right side | ~40° | other day, lamp |

- **Games 6–8 (test) must be shot on different days and in different lighting from games 1–5.**
- Angle: 0° = phone straight above the board; 40° = clearly from the side, as when sitting at the table.
- Tip: if the phone rests on something steady (a stack of books or a tripod) for the whole game, the camera does not move between photos. Labelling is then much faster, because each photo can reuse the previous photo's corners.

## Shooting a game (~31 photos, about 15–20 minutes)
1. Set up the starting position. Take **photo 0**.
2. Play the next ply on the sheet, take your hand away, take the photo, tick the line.
3. Stop after **photo 30** (ply 30). Every game has more moves than that; the rest are not needed.

Mistakes:
- **Bad photo** (blurry, hand in frame, board cut off): retake it at once and **delete the bad one**. Each ply must have exactly one photo.
- **Missed a ply** (moved on without a photo): write its ply number (the photo number on the sheet) on its own line in `notes.txt` in the game folder, e.g. `14`. Then carry on.
- **Played a wrong move**: undo it, play the right one, retake.

## After a game: copy, prepare, label
1. **Copy the original photos** into the game folder, e.g. `data/own_set/raw/g01/`, next to `game.pgn`. Use a USB cable or Google Drive/Photos "download original". **Do not send them through WhatsApp or similar apps**: they remove the capture time and recompress the image.
2. Prepare the labels (from the repo folder, in the `chess-solver` env):
   ```
   python scripts/own_set_prepare.py --game data/own_set/raw/g01
   ```
   It should print `g01: 31 photos (plies 0-30, ...)`. If it reports more photos than positions, a bad photo was not deleted.
3. Label the corners:
   ```
   streamlit run scripts/label_own_set.py --server.address 0.0.0.0 -- --game data/own_set/raw/g01
   ```
   Open `http://localhost:8501` on the laptop, or `http://<laptop-IP>:8501` on the phone (same Wi-Fi; find the IP with `ipconfig`).
   For each photo:
   - Tap the 4 corners of the **playing area** (the outer corner of the 8×8 squares, not the board's border) in the order **a1, h1, h8, a8**. The next corner is highlighted on the diagram. a1 is White's left-hand corner.
   - Each corner takes two taps: a rough tap on the whole photo, then an exact tap on the zoomed view.
   - Check: the grid must lie on the squares and each disc on its piece (white disc = White piece, black disc = Black piece). If a disc sits on the wrong piece, the photo does not match its ply. One odd photo: mark it **skip**. If **every** photo from some point on is one move behind, a ply was missed: close the tool, add that ply number to `notes.txt`, rerun the prepare command (corners already saved are kept) and restart the tool.
   - **Save** moves on to the next photo.
   - **Copy previous** reuses the last labelled photo's corners (camera not moved): check them, then Save.
   - **Mark skip** is for a bad photo.
   - Everything is saved to `labels.json` after every Save. You can stop and continue later.
   - If the photo looks cut off after rotating the phone or resizing the window, reload the page. Nothing saved is lost.
4. When all 8 games are labelled, tell Claude Code: it writes `splits.json` and freezes the test games (Task 6.3 Steps 3–5). **Do not edit test labels after the freeze.**
