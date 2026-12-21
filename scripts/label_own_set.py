"""Own-set corner labelling tool (P6 Task 6.2), Streamlit; works on a laptop and on a phone on the same Wi-Fi.

Run: streamlit run scripts/label_own_set.py --server.address 0.0.0.0 -- --game data/own_set/raw/g01
Per photo: tap a1, h1, h8, a8 (each corner is tapped twice: roughly on the photo, then exactly on a zoomed crop),
check the outline and the expected piece letters, then Save. Corners are full-resolution pixels of the upright photo
(after EXIF rotation, as chess_solver.imageio.load_image returns it), written to the game's labels.json.
"Pre-fill (detector)" proposes the P5 detector's corners for an unlabelled photo; they are saved only when Ken checks
and presses Save. Each saved photo records "corner_source": "manual" or "prefill_confirmed". Pre-fill is refused for
the own test games (config.yaml own_set.test_games).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import board_diagram  # noqa: E402

from chess_solver import geometry, overlay  # noqa: E402
from chess_solver.config import load_config  # noqa: E402
from chess_solver.detect_board import detect_board  # noqa: E402
from chess_solver.imageio import load_image  # noqa: E402
from chess_solver.position import CLASSES, fen_to_labels  # noqa: E402

PREVIEW_MAX = 1000  # longest side of the on-screen photo
ZOOM_FRAC = 1 / 6  # zoomed crop side, as a fraction of the photo's longest side
CORNERS = ["a1", "h1", "h8", "a8"]
CORNER_SQ = [0, 7, 63, 56]
CORNER_HINT = ["White's left-hand corner", "White's right-hand corner", "Black's left-hand corner",
               "Black's right-hand corner"]
TAP_RGB = (255, 225, 0)

ap = argparse.ArgumentParser()
ap.add_argument("--game", type=Path, required=True)
GAME = ap.parse_args(sys.argv[1:]).game
LABELS = GAME / "labels.json"
CFG = load_config()
PREFILL_ALLOWED = GAME.name not in CFG["own_set"]["test_games"]

st.set_page_config(page_title=f"Label {GAME.name}", page_icon="♞", layout="centered")
ss = st.session_state
if ss.get("game") != str(GAME):
    ss.game = str(GAME)
    ss.labels = json.loads(LABELS.read_text(encoding="utf-8"))
    ss.idx = next((i for i, e in enumerate(ss.labels) if e["corners"] is None and not e["skip"]), 0)
    ss.taps, ss.rough, ss.redo, ss.source, ss.note = [], None, False, "manual", None
labels = ss.labels
if not labels:
    st.error(f"{LABELS} has no photos. Run scripts/own_set_prepare.py first.")
    st.stop()


@st.cache_resource(max_entries=4, show_spinner="Loading photo…")
def photo(path: str) -> tuple[np.ndarray, np.ndarray, float]:
    """(full-res RGB, preview RGB, full-res px per preview px)."""
    img = load_image(path)
    scale = max(1.0, max(img.shape[:2]) / PREVIEW_MAX)
    prev = cv2.resize(img, (round(img.shape[1] / scale), round(img.shape[0] / scale)), interpolation=cv2.INTER_AREA)
    return img, prev, scale


def save() -> None:
    tmp = LABELS.with_suffix(".json.tmp")  # write then rename: a crash never leaves a half-written labels.json
    tmp.write_text(json.dumps(labels, indent=1), encoding="utf-8")
    os.replace(tmp, LABELS)


def goto(i: int) -> None:
    ss.idx = i % len(labels)
    ss.taps, ss.rough, ss.redo, ss.source, ss.note = [], None, False, "manual", None


def next_unlabelled() -> None:
    n = len(labels)
    todo = [(ss.idx + d) % n for d in range(1, n + 1)
            if labels[(ss.idx + d) % n]["corners"] is None and not labels[(ss.idx + d) % n]["skip"]]
    goto(todo[0] if todo else ss.idx + 1)


def new_click(value: dict | None, key: str) -> dict | None:
    """The component keeps returning its last click across reruns; only report a click once."""
    if value and value.get("unix_time") != ss.get(f"_t_{key}"):
        ss[f"_t_{key}"] = value.get("unix_time")
        return value
    return None


def prefill(img: np.ndarray, prev_corners: list | None) -> None:
    """Detector corners -> ss.taps as a suggestion (never saved here). Orientation: the one closest to the previous
    labelled photo's corners (camera mostly unmoved), else White at the bottom; "Rotate" fixes the rest."""
    if not PREFILL_ALLOWED:  # the button is disabled too; this guards any other path
        ss.note = f"{GAME.name} is a test game: no pre-fill, tap the corners."
        return
    tlbr = detect_board(img, CFG["detection"]["max_side"], CFG["detection"]["min_confidence"]).corners_tlbr
    if tlbr is None:
        ss.note = "The detector found no board here: tap the corners."
        return
    ref = None if prev_corners is None else np.array(prev_corners, np.float32)
    k = 0 if ref is None else min(
        range(4), key=lambda k: np.linalg.norm(geometry.orient_corners(tlbr, k) - ref, axis=1).sum())
    ss.taps = [tuple(map(float, p)) for p in geometry.orient_corners(tlbr, k)]
    ss.rough, ss.source, ss.note = None, "prefill", None


def check_view(prev: np.ndarray, corners_prev: np.ndarray, board: np.ndarray) -> np.ndarray:
    """Outline + grid + the expected piece letter at every occupied square's centre (preview coordinates)."""
    out = overlay.draw_board_outline(prev, corners_prev)
    H = geometry.plane_to_image_homography(corners_prev)
    size = max(0.4, min(prev.shape[:2]) / 900)
    for s in np.flatnonzero(board):
        name = CLASSES[board[s]]
        x, y = geometry.square_center(H, int(s)).round().astype(int)
        fg, disc = ((0, 0, 0), (255, 255, 255)) if name.isupper() else ((255, 255, 255), (0, 0, 0))
        (w, h), _ = cv2.getTextSize(name.upper(), cv2.FONT_HERSHEY_SIMPLEX, size, 2)
        r = int(max(w, h) * 0.8)  # disc + ring keep the letter readable on any piece or square colour
        cv2.circle(out, (int(x), int(y)), r + 2, overlay.GRID_RGB, -1, cv2.LINE_AA)
        cv2.circle(out, (int(x), int(y)), r, disc, -1, cv2.LINE_AA)
        cv2.putText(out, name, (int(x - w / 2), int(y + h / 2)), cv2.FONT_HERSHEY_SIMPLEX, size, fg, 2, cv2.LINE_AA)
    return out


entry = labels[ss.idx]
img, prev, scale = photo(str(GAME / entry["file"]))
board = fen_to_labels(entry["fen"])
n_done = sum(e["corners"] is not None for e in labels)
n_skip = sum(e["skip"] for e in labels)

st.markdown(f"**{GAME.name}** · photo **{ss.idx + 1}/{len(labels)}** (`{entry['file']}`, after ply {entry['ply']}) · "
            f"{n_done} labelled, {n_skip} skipped, {len(labels) - n_done - n_skip} to do")


def nav() -> None:
    """Navigation row, drawn last so the photo comes first on a phone (columns stack there)."""
    c1, c2, c3 = st.columns(3)
    c1.button("◀ Prev", on_click=goto, args=(ss.idx - 1,), width="stretch")
    c2.button("Next ▶", on_click=goto, args=(ss.idx + 1,), width="stretch")
    c3.button("Next unlabelled", on_click=next_unlabelled, width="stretch")


if entry["skip"]:
    st.warning("This photo is marked **skip**: it is left out of training and testing.")
    if st.button("Unskip"):
        entry["skip"] = False
        save()
        st.rerun()
    st.image(prev, width="stretch")
    nav()
    st.stop()

shown = (np.array(ss.taps, np.float32) if len(ss.taps) == 4
         else np.array(entry["corners"], np.float32) if entry["corners"] and not ss.taps and not ss.redo else None)
col_photo, col_diag = st.columns([3, 2])  # side by side on a laptop; Streamlit stacks them on a phone

with col_diag:
    nxt = len(ss.taps) if shown is None else None
    st.image(board_diagram.render(board, 320, highlight=CORNER_SQ[nxt] if nxt is not None else None),
             width="stretch", caption="Expected position (White at the bottom)")

with col_photo:
    if shown is not None:
        if ss.source == "prefill" and ss.taps:
            st.info("Detector suggestion, not saved. Check the grid and letters, then **Save** to confirm, "
                    "**Rotate** if the letters are turned, or **Redo corners** to tap them yourself.")
        st.caption("Check: the grid must sit on the squares and every letter on its piece "
                   "(white disc = White piece, black disc = Black piece)." + ("" if ss.taps else " ✔ saved"))
        st.image(check_view(prev, shown / scale, board), width="stretch")
    elif ss.rough is None:
        i = len(ss.taps)
        st.markdown(f"Tap **{CORNERS[i]}** ({i + 1}/4): {CORNER_HINT[i]}, roughly. Highlighted on the diagram.")
        disp = prev.copy()
        r = max(4, disp.shape[1] // 120)
        for j, (x, y) in enumerate(ss.taps):
            p = (round(x / scale), round(y / scale))
            cv2.circle(disp, p, r + 2, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(disp, p, r, TAP_RGB, -1, cv2.LINE_AA)
            cv2.putText(disp, CORNERS[j], (p[0] + r + 2, p[1] - r), cv2.FONT_HERSHEY_SIMPLEX, r / 8, TAP_RGB, 2)
        click = new_click(streamlit_image_coordinates(disp, width="stretch", key="full", image_format="JPEG"), "full")
        if click:
            f = prev.shape[1] / click["width"] * scale
            ss.rough = (click["x"] * f, click["y"] * f)
            st.rerun()
    else:
        i = len(ss.taps)
        side = round(max(img.shape[:2]) * ZOOM_FRAC)
        x0 = int(np.clip(ss.rough[0] - side / 2, 0, max(0, img.shape[1] - side)))
        y0 = int(np.clip(ss.rough[1] - side / 2, 0, max(0, img.shape[0] - side)))
        crop = img[y0:y0 + side, x0:x0 + side]
        st.markdown(f"Zoomed: tap **{CORNERS[i]}** exactly (the outer corner of the playing area).")
        click = new_click(streamlit_image_coordinates(crop, width="stretch", key="zoom", image_format="JPEG"), "zoom")
        if click:
            f = crop.shape[1] / click["width"]
            ss.taps.append((x0 + click["x"] * f, y0 + click["y"] * f))
            ss.rough = None
            st.rerun()
        if st.button("Back to the whole photo"):
            ss.rough = None
            st.rerun()

with col_photo:  # action buttons right under the photo, also on a phone
    prev_entry = next((labels[j] for j in range(ss.idx - 1, -1, -1) if labels[j]["corners"]), None)
    prev_corners = prev_entry["corners"] if prev_entry else None
    if ss.note:
        st.warning(ss.note)
    if entry["corners"] is None and not ss.taps:
        st.button("Pre-fill (detector)", disabled=not PREFILL_ALLOWED, on_click=prefill, args=(img, prev_corners),
                  width="stretch", help="Detector suggestion to check; never saved without Save." if PREFILL_ALLOWED
                  else f"Refused: {GAME.name} is an own test game.")
    if ss.source == "prefill" and len(ss.taps) == 4:
        if st.button("Rotate 90°", width="stretch", help="Same outline, board labels turned by 90°."):
            ss.taps = ss.taps[1:] + ss.taps[:1]  # orient_corners(tlbr, k + 1)
            st.rerun()
    b1, b2 = st.columns(2)
    b3, b4 = st.columns(2)
    if b1.button("Save", type="primary", disabled=len(ss.taps) != 4, width="stretch"):
        if not geometry.is_valid_quad(np.array(ss.taps, np.float32)):
            st.error("These 4 taps don't form a board shape. Redo.")
        else:
            entry["corners"] = [[round(float(x), 1), round(float(y), 1)] for x, y in ss.taps]
            entry["corner_source"] = "prefill_confirmed" if ss.source == "prefill" else "manual"
            save()
            next_unlabelled()
            st.rerun()
    if b2.button("Redo corners", disabled=not (ss.taps or entry["corners"] or ss.rough), width="stretch"):
        ss.taps, ss.rough, ss.redo, ss.source = [], None, True, "manual"  # saved corners stay in labels.json until the new ones are saved
        st.rerun()
    if b3.button("Copy previous", disabled=prev_corners is None, width="stretch",
                 help="Corners of the last labelled photo before this one (camera not moved). Check, then Save."):
        ss.taps, ss.rough = [tuple(p) for p in prev_corners], None
        ss.source = "prefill" if prev_entry.get("corner_source") == "prefill_confirmed" else "manual"
        st.rerun()
    if b4.button("Mark skip", width="stretch", help="Bad photo (blurry, hand in frame, wrong position)."):
        entry["skip"] = True
        save()
        next_unlabelled()
        st.rerun()
nav()
