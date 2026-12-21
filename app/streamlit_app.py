"""AR Chess Assistant: photo -> board detection (or 4 corner taps) -> orientation (guessed) -> recognised pieces
(review) -> engine -> arrow.

Run: streamlit run app/streamlit_app.py --server.address 0.0.0.0
"""
import sys
from pathlib import Path

import chess
import cv2
import numpy as np
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board_diagram  # noqa: E402

from chess_solver import geometry, overlay  # noqa: E402
from chess_solver.config import load_config  # noqa: E402
from chess_solver.detect_board import detect_board  # noqa: E402
from chess_solver.engine import EngineError, get_best_move  # noqa: E402
from chess_solver.imageio import load_image  # noqa: E402
from chess_solver.position import CLASSES, build_board, default_castling, fen_to_labels, kept_castling, validate  # noqa: E402
from chess_solver.recognize import load_classifier, recognize  # noqa: E402

PREVIEW_MAX = 1000  # longest side of the on-screen copy; all geometry is kept at full resolution
DIAGRAM_PX = 480
ORIENTATIONS = ["White at the bottom", "White on the right", "White at the top", "White on the left"]
PIECE_LABELS = {
    "empty": "Empty", "P": "♙ P", "N": "♘ N", "B": "♗ B", "R": "♖ R", "Q": "♕ Q", "K": "♔ K",
    "p": "♟ p", "n": "♞ n", "b": "♝ b", "r": "♜ r", "q": "♛ q", "k": "♚ k",
}
# internal step -> header shown to the user (Corners and Orientation are both "Board")
STEP_HEADERS = {"Scan": "Upload", "Corners": "Board", "Orientation": "Board", "Review": "Review", "Result": "Best move"}
IMAGE_MAX_H = 470  # on-screen photo height (px): a portrait photo and its buttons fit one laptop screen
CLASSIFIERS = {"cnn": "ResNet-18 (CNN)", "hog_svm": "HOG + SVM"}
UNCERTAIN_BELOW = 0.6  # max class probability under this -> square tinted for checking

st.set_page_config(page_title="AR Chess Assistant", page_icon="♞", layout="wide", initial_sidebar_state="collapsed")
# wide layout for side-by-side columns on a laptop, capped so the page does not sprawl; columns stack on a phone
st.html("<style>[data-testid='stMainBlockContainer']{max-width:1150px;padding-top:3rem}</style>")
cfg = load_config()
ss = st.session_state
ss.setdefault("step", "Scan")
# Streamlit drops a widget's state on runs where the widget isn't drawn; re-assigning keeps the user's
# side-to-move and castling choices alive while they visit other steps.
for _key in ("side", "castle_K", "castle_Q", "castle_k", "castle_q"):
    if _key in ss:
        ss[_key] = ss[_key]


@st.cache_resource(show_spinner="Loading the classifier…")
def get_classifier(name: str):
    return load_classifier(cfg, name)


# ---------- state helpers ----------
def reset() -> None:
    for key in list(ss.keys()):
        del ss[key]
    ss.step = "Scan"


def go(step: str) -> None:
    ss.step = step


def set_labels(labels: np.ndarray, reset_castling: bool = False) -> None:
    """Change the position; keeps the FEN field and castling boxes in sync (call before those widgets render).

    Castling boxes keep the user's choices and only lose rights that became impossible; `reset_castling`
    (new photo, Empty board, Starting position) re-defaults them from the pieces instead.
    """
    ss.labels = np.asarray(labels, np.int64).copy()
    ss.fen_text = build_board(ss.labels).board_fen()
    chosen = "".join(r for r in "KQkq" if ss.get(f"castle_{r}"))
    rights = default_castling(ss.labels) if reset_castling else kept_castling(chosen, ss.labels)
    for r in "KQkq":
        ss[f"castle_{r}"] = r in rights
    ss.fen_error = None
    ss.pop("result", None)


def on_fen_edit() -> None:
    try:
        set_labels(fen_to_labels(ss.fen_text.strip()))
    except ValueError as e:
        ss.fen_error = f"Not a valid FEN placement: {e}"


def recognise(k: int | None) -> int | None:
    """Recognise the pieces for the current corners, k (None = guess it) and classifier; returns the k used.

    Runs only when one of those changed, so the user's corrections survive Back / Next. The recognised position
    replaces the board, so castling is re-defaulted from the pieces (reset_castling).
    """
    name = ss.get("clf_name", cfg["classifier"]["default"])
    if ss.get("rec_key") == (tuple(map(tuple, ss.taps)), k, name):
        return k
    try:
        rec = recognize(ss.image, get_classifier(name), cfg,
                        corners_tlbr=geometry.order_corners(np.array(ss.taps, np.float32)), k=k)
    except Exception as e:  # missing model file, bad weights, ...: fall back to manual setup
        ss.rec_key = (tuple(map(tuple, ss.taps)), k, name)
        ss.rec_info, ss.uncertain = f"Recognition unavailable ({e}). Set up the pieces by hand.", set()
        return k
    ss.rec_key = (tuple(map(tuple, ss.taps)), rec.k, name)
    set_labels(rec.labels, reset_castling=True)
    ss.uncertain = set(np.flatnonzero(rec.proba.max(axis=1) < UNCERTAIN_BELOW).tolist())
    ss.rec_info = (f"Recognised with {CLASSIFIERS[name]} in {rec.timings['total']:.2f} s. " +
                   (f"{len(ss.uncertain)} uncertain square{'s are' if len(ss.uncertain) > 1 else ' is'} tinted red: "
                   "check them." if ss.uncertain else "No uncertain squares."))
    return rec.k


def to_review() -> None:
    recognise(ss.k)
    go("Review")


def auto_detect() -> None:
    """Find the board in the photo and guess White's side from the recognised pieces. On failure: manual taps."""
    d = cfg["detection"]
    try:
        det = detect_board(ss.image, d["max_side"], d["min_confidence"])
    except Exception as e:  # the manual path must always stay available
        det, ss.det_msg = None, f"Automatic board detection failed ({e}). Tap the 4 corners of the playing area."
    else:
        ss.det_msg = "The board was not found automatically. Tap the 4 corners of the playing area."
    if det is None or det.corners_tlbr is None:
        ss.taps, ss.auto = [], False
        return
    ss.taps = [(float(x), float(y)) for x, y in det.corners_tlbr]
    ss.auto, ss.det_conf, ss.det_msg = True, det.confidence, None
    k = recognise(None)
    ss.k, ss.k_guessed = (k, True) if k is not None else (0, False)


def corners_full() -> np.ndarray:
    """Oriented corners (a1, h1, h8, a8) at full resolution."""
    return geometry.orient_corners(geometry.order_corners(np.array(ss.taps, np.float32)), ss.k)


def shown_width(img: np.ndarray) -> int:
    """Display width (px) that keeps the photo at most IMAGE_MAX_H tall (never wider than the image)."""
    return min(img.shape[1], round(img.shape[1] * IMAGE_MAX_H / img.shape[0]))


def new_click(value: dict | None, key: str) -> dict | None:
    """The component keeps returning its last click across reruns; only report a click once."""
    if value and value.get("unix_time") != ss.get(f"_t_{key}"):
        ss[f"_t_{key}"] = value.get("unix_time")
        return value
    return None


# ---------- page ----------
st.title("♞ AR Chess Assistant")
st.sidebar.radio("Piece classifier", list(CLASSIFIERS), format_func=CLASSIFIERS.get, key="clf_name",
                 index=list(CLASSIFIERS).index(cfg["classifier"]["default"]))
st.caption("Photo of a real chessboard → recognised position → best move drawn on the board.  \n"
           + "  →  ".join(f"**{i}\\. {h}**" if h == STEP_HEADERS[ss.step] else f"{i}\\. {h}"
                          for i, h in enumerate(dict.fromkeys(STEP_HEADERS.values()), 1)))

if ss.step == "Scan":
    st.subheader("Upload a photo")
    st.write("Take or choose a photo of the chessboard: the whole board in frame, no hands over it.")
    up = st.file_uploader("Board photo", type=["jpg", "jpeg", "png"])
    if up is not None:
        try:
            img = load_image(up.getvalue())
        except Exception as e:  # unreadable upload: tell the user, keep the app alive
            st.error(f"Could not read this image ({e}). Try a JPG or PNG photo.")
        else:
            scale = max(img.shape[:2]) / PREVIEW_MAX
            scale = max(scale, 1.0)
            ss.image = img
            ss.scale = scale  # full-resolution px per preview px
            ss.preview = cv2.resize(img, (round(img.shape[1] / scale), round(img.shape[0] / scale)),
                                    interpolation=cv2.INTER_AREA)
            ss.taps = []
            set_labels(fen_to_labels(chess.STARTING_FEN), reset_castling=True)
            with st.spinner("Looking for the board…"):
                auto_detect()
            go("Corners")
            st.rerun()

elif ss.step == "Corners" and ss.get("auto"):
    left, right = st.columns([3, 2], gap="large")
    left.image(overlay.draw_board_outline(ss.preview, corners_full() / ss.scale), width=shown_width(ss.preview))
    with right:
        st.subheader("Check the board")
        st.write("Board found automatically. Check that the outline and grid sit on the 8×8 squares.")
        st.button("Looks right", type="primary", on_click=go, args=("Orientation",), width="stretch")
        if st.button("Adjust corners", width="stretch"):
            ss.auto, ss.taps, ss.det_msg = False, [], None
            st.rerun()
        st.button("New photo", on_click=reset, width="stretch")

elif ss.step == "Corners":
    left, right = st.columns([3, 2], gap="large")
    with right:
        st.subheader("Mark the board")
        if ss.get("det_msg"):
            st.warning(ss.det_msg)
        st.write(f"Tap the **4 corners** of the playing area (any order). {len(ss.taps)}/4 tapped.")
    disp = ss.preview.copy()
    r = max(4, disp.shape[1] // 120)
    for i, (x, y) in enumerate(ss.taps):
        p = (round(x / ss.scale), round(y / ss.scale))
        cv2.circle(disp, p, r + 2, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(disp, p, r, (255, 225, 0), -1, cv2.LINE_AA)
        cv2.putText(disp, str(i + 1), (p[0] + r + 2, p[1] - r), cv2.FONT_HERSHEY_SIMPLEX, r / 8, (255, 225, 0), 2)
    if len(ss.taps) == 4:
        quad = (geometry.order_corners(np.array(ss.taps, np.float32)) / ss.scale).round().astype(np.int32)
        cv2.polylines(disp, [quad.reshape(-1, 1, 2)], True, (0, 200, 255), max(1, r // 3), cv2.LINE_AA)
    with left:
        click = new_click(streamlit_image_coordinates(disp, width="stretch", key="corner_img", image_format="JPEG"),
                          "corner_img")
    if click and len(ss.taps) < 4:
        f = ss.preview.shape[1] / click["width"] * ss.scale
        ss.taps.append((click["x"] * f, click["y"] * f))
        st.rerun()
    quad_ok = len(ss.taps) == 4 and geometry.is_valid_quad(np.array(ss.taps, np.float32))
    right.button("Next", type="primary", disabled=not quad_ok, on_click=go, args=("Orientation",), width="stretch")
    if len(ss.taps) == 4 and not quad_ok:
        right.warning("These 4 points don't form a board shape (taps too close or in a line). Undo and re-tap.")
    c1, c2, c3 = right.columns(3)
    if c1.button("Undo", disabled=not ss.taps, width="stretch"):
        ss.taps.pop()
        st.rerun()
    if c2.button("Reset", disabled=not ss.taps, width="stretch"):
        ss.taps = []
        st.rerun()
    c3.button("New photo", on_click=reset, width="stretch")

elif ss.step == "Orientation":
    left, right = st.columns([3, 2], gap="large")
    with right:
        st.subheader("Which side is White?")
        st.write("Check that the red **a1** mark sits on White's left-hand corner.")
        if "orient" not in ss:  # stable widget key: an `index=` that changes every run would drop clicks
            ss.orient = ORIENTATIONS[ss.get("k", 0)]
        if ss.get("k_guessed"):
            st.caption("Preselected from the recognised pieces (White's pawns and pieces nearest to White's side).")
        ss.k = ORIENTATIONS.index(st.radio("White's side", ORIENTATIONS, key="orient"))
        corners = corners_full()
        c1, c2 = st.columns(2)
        c1.button("Back", on_click=go, args=("Corners",), width="stretch")
        c2.button("Next", type="primary", on_click=to_review, width="stretch")
        with st.expander("Top-down view (White at the bottom)"):
            st.image(geometry.rectify_board(ss.image, corners, square_px=60), width="stretch")
    left.image(overlay.draw_board_outline(ss.preview, corners / ss.scale), width=shown_width(ss.preview))

elif ss.step == "Review":
    st.subheader("Review the position")
    st.write("Pick a piece, then tap squares to fix them (White is at the bottom).")
    if ss.get("rec_info"):
        st.caption(ss.rec_info)
    # above the columns: on a phone the picker stays right above the diagram it is used with
    piece = st.radio("Piece to place", CLASSES, format_func=PIECE_LABELS.get, horizontal=True, key="piece")
    left, right = st.columns([3, 5], gap="large")
    with left:
        click = new_click(
            streamlit_image_coordinates(board_diagram.render(ss.labels, DIAGRAM_PX, uncertain=ss.get("uncertain")),
                                        width="stretch", key="diagram"),
            "diagram",
        )
    with right:
        if click:
            sq = board_diagram.square_at(int(click["x"] * DIAGRAM_PX / click["width"]),
                                         int(click["y"] * DIAGRAM_PX / click["height"]), DIAGRAM_PX)
            if sq is not None:
                labels = ss.labels.copy()
                labels[sq] = CLASSES.index(piece)
                ss.get("uncertain", set()).discard(sq)  # the user has checked this square
                set_labels(labels)
                st.rerun()
        c1, c2 = st.columns(2)
        c1.button("Empty board", on_click=set_labels, args=(np.zeros(64, np.int64), True), width="stretch")
        c2.button("Starting position", on_click=set_labels, args=(fen_to_labels(chess.STARTING_FEN), True),
                  width="stretch")
        with st.expander("Edit as FEN", expanded=bool(ss.get("fen_error"))):
            st.text_input("FEN (piece placement)", key="fen_text", on_change=on_fen_edit,
                          help="Only the piece placement is used; set side to move and castling below.")
            if ss.get("fen_error"):
                st.error(ss.fen_error)
        white_to_move = st.radio("Side to move", ["White", "Black"], horizontal=True, key="side") == "White"
        st.write("Castling rights")
        cols = st.columns(4)
        names = {"K": "White O-O", "Q": "White O-O-O", "k": "Black O-O", "q": "Black O-O-O"}
        for col, r in zip(cols, "KQkq"):
            col.checkbox(names[r], key=f"castle_{r}")
        castling = "".join(r for r in "KQkq" if ss[f"castle_{r}"]) or "-"
        board = build_board(ss.labels, white_to_move, castling)
        problems = validate(board)
        for p in problems:
            st.error(p)
        ss.fen = board.fen()
        c1, c2 = st.columns(2)
        c1.button("Back", on_click=go, args=("Orientation",), width="stretch")
        c2.button("Analyse", type="primary", disabled=bool(problems), on_click=go, args=("Result",),
                  width="stretch")

elif ss.step == "Result":
    # cache per FEN: reruns must not call the (rate-limited) API again
    if ss.get("result", (None,))[0] != ss.fen:
        with st.spinner("Asking the engine…"):
            try:
                ss.result = (ss.fen, get_best_move(ss.fen, cfg["engine"]), None)
            except EngineError as e:
                ss.result = (ss.fen, None, str(e))
    _, res, err = ss.result
    left, right = st.columns([3, 2], gap="large")
    with right:
        st.subheader("Best move")
        if err:
            st.error(err)
        else:
            # only the local engine's sign convention is known (White's view); don't claim one for the API
            view = " (White's view)" if res.source == "local" else ""
            score = f"forced mate in {abs(res.mate)}" if res.mate is not None else (
                f"{res.eval_cp / 100:+.2f}{view}" if res.eval_cp is not None else "n/a")
            mover = "White" if chess.Board(ss.fen).turn == chess.WHITE else "Black"
            st.success(f"**{mover} plays {res.san}** ({res.uci})")
            st.caption(f"Evaluation: {score} · engine: {res.source} · {res.seconds:.1f} s")
        st.button("New photo", type="primary", on_click=reset, width="stretch")
        st.button("Edit position", on_click=go, args=("Review",), width="stretch")
        if err and st.button("Retry", width="stretch"):
            ss.pop("result", None)
            st.rerun()
        with st.expander("Position (FEN)"):
            st.code(ss.fen, language=None)
    if err:
        left.image(overlay.draw_board_outline(ss.preview, corners_full() / ss.scale), width=shown_width(ss.preview))
    else:
        H = geometry.plane_to_image_homography(corners_full() / ss.scale)
        left.image(overlay.draw_move_arrow(ss.preview, H, res.uci), width=shown_width(ss.preview))
