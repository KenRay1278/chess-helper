"""Figures, gallery, error analysis and results/summary.md from the P7 evaluation (P7 Task 7.2).

Reads results/final/metrics.json and results/final/predictions/*.npz (written by scripts/evaluate.py); never runs a
model. Writes results/final/figures/*.png (200 dpi), results/final/error_analysis.json, results/summary.md and
results/final/gallery/*.jpg (own photos: gitignored, not committed).

Usage: python scripts/make_figures.py
"""
import json
from pathlib import Path

import chess
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from chess_solver import geometry  # noqa: E402
from chess_solver.config import REPO_ROOT, load_config  # noqa: E402
from chess_solver.imageio import load_image  # noqa: E402
from chess_solver.metrics import corner_metrics  # noqa: E402
from chess_solver.position import CLASSES  # noqa: E402

# one colour per model in every chart (validated categorical slots 1-4, adjacent-pair CVD dE >= 11.8)
COLOURS = {"cnn_finetuned": "#257de0", "hog_svm_finetuned": "#f47230", "cnn": "#00b894", "hog_svm": "#f2a600"}
NAMES = {"cnn_finetuned": "CNN fine-tuned", "hog_svm_finetuned": "HOG+SVM fine-tuned",
         "cnn": "CNN (ChessReD only)", "hog_svm": "HOG+SVM (ChessReD only)"}
SETS = {"chessred2k_test": "ChessReD2K test", "own_test": "Own test (g06-g08)",
        "own_test_unseen": "Own test, unseen configs"}
SETTING_NAMES = {"gt_corners": "labelled corners", "detected_aligned": "detected corners",
                 "strict": "detected + guessed orientation"}
TEXT, GRID = "#191919", "#d9d9d9"
LOGO_SQUARES = {"d1": 3, "e1": 4, "d8": 59, "e8": 60}  # Ken's board: printed logos (story ch. 8)
TEXT_SQUARES = {"a1": 0, "h8": 63}  # printed text

plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "xtick.color": TEXT,
                     "ytick.color": TEXT, "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})


def pct(x) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def save(fig, path: Path) -> None:
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path.relative_to(REPO_ROOT))


def bars(ax, groups: list[str], series: dict[str, list[float]], ylabel: str, ylim=(0, 1.08)) -> None:
    """Grouped bars: groups on x, one bar per model (colour = model), value printed above each bar."""
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(groups))
    for i, (model, vals) in enumerate(series.items()):
        pos = x - 0.4 + w * (i + 0.5)
        ax.bar(pos, vals, w * 0.92, color=COLOURS[model], label=NAMES[model])
        for p, v in zip(pos, vals):
            ax.text(p, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, color=TEXT)
    ax.set_xticks(x, groups)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def confusion_fig(m: dict, out: Path) -> None:
    panels = [("own_test", "cnn_finetuned"), ("own_test", "hog_svm_finetuned"), ("chessred2k_test", "cnn")]
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.4))
    for ax, (ts, model) in zip(axes, panels):
        cm = np.array(m[ts][model]["gt_corners"]["square"]["confusion"], float)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(13):
            for j in range(13):
                if norm[i, j] >= 0.01:
                    ax.text(j, i, "1" if norm[i, j] >= 0.995 else f"{norm[i, j]:.2f}"[1:], ha="center", va="center",
                            fontsize=7, color="white" if norm[i, j] > 0.55 else TEXT)
        ax.set_xticks(range(13), CLASSES, rotation=90)
        ax.set_yticks(range(13), CLASSES)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{NAMES[model]}\n{SETS[ts]}, labelled corners", fontsize=11)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Confusion matrices (rows normalised; uppercase = White)", fontweight="bold")
    save(fig, out)


def comparison_fig(m: dict, out: Path) -> None:
    sets = ["chessred2k_test", "own_test", "own_test_unseen"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, (key, sub, label) in zip(axes, [("square", "macro_f1", "macro-F1"),
                                            ("board", "complete_board_acc", "complete-board accuracy")]):
        bars(ax, [SETS[s].replace(" (", "\n(").replace(", ", ",\n") for s in sets], {mod: [m[s][mod]["gt_corners"][key][sub] for s in sets] for mod in COLOURS},
             label)
        ax.set_title(label + " (labelled corners)")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.2), ncol=4)
    save(fig, out)


def domain_fig(m: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, (key, sub, label) in zip(axes, [("square", "macro_f1", "macro-F1"),
                                            ("board", "complete_board_acc", "complete-board accuracy")]):
        n = {mod: m["own_test"][mod]["gt_corners"][key][sub] for mod in COLOURS}
        x = np.arange(2)
        for i, (before, after) in enumerate([("cnn", "cnn_finetuned"), ("hog_svm", "hog_svm_finetuned")]):
            for j, mod in enumerate((before, after)):
                ax.bar(i + (j - 0.5) * 0.38, n[mod], 0.35, color=COLOURS[mod])
                ax.text(i + (j - 0.5) * 0.38, n[mod] + 0.015, f"{n[mod]:.2f}\n{'before' if j == 0 else 'after'}",
                        ha="center", va="bottom", fontsize=9, color=TEXT)
        ax.set_xticks(x, ["CNN (ResNet-18)", "HOG+SVM"])
        ax.set_ylim(0, 1.15)
        ax.set_ylabel(label)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(f"Own test: {label}")
    fig.suptitle("Before vs after fine-tuning on own photos (labelled corners)", fontweight="bold", y=1.03)
    save(fig, out)


def per_class_fig(m: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(15, 4.8))
    bars(ax, CLASSES, {mod: [m["own_test"][mod]["gt_corners"]["square"]["per_class_f1"][c] for c in CLASSES]
                       for mod in ("cnn_finetuned", "hog_svm_finetuned")}, "F1", ylim=(0, 1.12))
    ax.set_title("Per-class F1, own test, fine-tuned models, labelled corners (uppercase = White)")
    ax.legend(loc="upper right", ncol=2, bbox_to_anchor=(1, 1.02))
    save(fig, out)


def compounding_fig(m: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    markers = {"chessred2k_test": "o", "own_test": "s"}
    for ax, lo in zip(axes, (0.5, 0.95)):
        p = np.linspace(lo, 1, 400)
        ax.plot(p, p ** 64, color="#666666", lw=2, label="p⁶⁴ (squares independent)")
        for ts, mk in markers.items():
            for mod in COLOURS:
                c = m[ts][mod]["gt_corners"]
                x, y = c["square"]["per_square_acc"], c["board"]["complete_board_acc"]
                if x >= lo:
                    ax.scatter(x, y, s=70, marker=mk, color=COLOURS[mod], edgecolor="white", linewidth=2, zorder=3)
        ax.set_xlim(lo, 1.001)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("per-square accuracy p")
        ax.set_ylabel("complete-board accuracy")
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_title("Error compounding: one wrong square = wrong board")
    axes[1].set_title("Zoom: p from 0.95 to 1")
    handles = [plt.Line2D([], [], color="#666666", lw=2, label="p⁶⁴ (squares independent)")]
    handles += [plt.Line2D([], [], ls="", marker="o", ms=8, color=COLOURS[mod], label=NAMES[mod]) for mod in COLOURS]
    handles += [plt.Line2D([], [], ls="", marker=mk, ms=8, color="#999999", label=SETS[ts]) for ts, mk in markers.items()]
    axes[1].legend(handles=handles, loc="upper left", fontsize=9)
    save(fig, out)


def corner_errors(pred: dict) -> np.ndarray:
    """Per photo normalised corner error (NaN = no board returned)."""
    out = []
    for gt, det in zip(pred["corners_gt"], pred["det_tlbr"]):
        if np.isnan(det[0, 0]):
            out.append(np.nan)
        else:
            out.append(corner_metrics(geometry.order_corners(gt)[None], [det])["median_err_norm"])
    return np.array(out)


def detection_fig(m: dict, preds: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    ax = axes[0]
    bins = np.logspace(-3.3, 0, 40)
    for ts, col in (("chessred2k_test", "#6a4ce2"), ("own_test", "#00b894")):
        e = corner_errors(preds[(ts, "cnn_finetuned")])
        ok = e[~np.isnan(e)]
        ax.hist(np.clip(ok, bins[0], None), bins=bins, color=col, alpha=0.6,
                label=f"{SETS[ts]}: {len(ok)}/{len(e)} returned a board")
    ax.axvline(0.02, color=TEXT, ls="--", lw=1)
    ax.text(0.021, ax.get_ylim()[1] * 0.45, "success threshold\n2% of diagonal", fontsize=9, color=TEXT)
    ax.set_xscale("log")
    ax.set_xlabel("mean corner error / board diagonal")
    ax.set_ylabel("photos")
    ax.set_title("Corner error of the detector (returned boards)")
    ax.legend(loc="upper right", fontsize=9)

    sets = ["chessred2k_test", "own_test"]
    ax = axes[1]
    w = 0.26
    shades = {"gt_corners": "#257de0", "detected_aligned": "#7fb1ec", "strict": "#c6dcf6"}  # one hue, light = more automatic
    for j, s in enumerate(shades):
        for i, ts in enumerate(sets):
            v = m[ts]["cnn_finetuned"][s]["board"]["complete_board_acc"]
            ax.bar(i + (j - 1) * w, v, w * 0.92, color=shades[s], label=SETTING_NAMES[s] if i == 0 else None)
            ax.text(i + (j - 1) * w, v + 0.015, f"{v:.2f}", ha="center", fontsize=9, color=TEXT)
    ax.set_xticks(range(2), [SETS[t] for t in sets])  # two groups: room enough
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("complete-board accuracy")
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("CNN fine-tuned: corners and orientation from labels vs automatic")
    ax.legend(loc="upper right", fontsize=9)
    save(fig, out)


def error_analysis(pred: dict) -> dict:
    """Own-test square error rates by board region and by piece colour x square colour (labelled corners)."""
    true, p = pred["true"], pred["pred_gt"]
    wrong = true != p
    sq = np.arange(64)
    region = {"logo squares d1 e1 d8 e8": np.isin(sq, list(LOGO_SQUARES.values())),
              "text squares a1 h8": np.isin(sq, list(TEXT_SQUARES.values())),
              "hinge ranks 4-5": np.isin(sq // 8, [3, 4])}
    region["all other squares"] = ~(region["logo squares d1 e1 d8 e8"] | region["text squares a1 h8"]
                                    | region["hinge ranks 4-5"])

    def rate(mask_sq, mask_cells=None):
        cells = np.broadcast_to(mask_sq, true.shape) if mask_cells is None else mask_cells & mask_sq
        n = int(cells.sum())
        return {"n": n, "errors": int(wrong[cells].sum()), "rate": float(wrong[cells].mean()) if n else None}

    out = {"by_region_all": {k: rate(v) for k, v in region.items()},
           "by_region_occupied": {k: rate(v, true != 0) for k, v in region.items()}}
    dark = (sq % 8 + sq // 8) % 2 == 0  # a1 is dark
    colour = {"white piece": (true >= 1) & (true <= 6), "black piece": true >= 7, "empty": true == 0}
    out["by_piece_and_square_colour"] = {f"{c} on {'dark' if d else 'light'}": rate(dark if d else ~dark, cm)
                                         for c, cm in colour.items() for d in (True, False)}
    kq, logo = np.isin(true, [5, 6, 11, 12]), np.isin(sq, list(LOGO_SQUARES.values()))
    out["kings_queens"] = {"on logo squares": rate(logo, kq), "elsewhere": rate(~logo, kq)}  # logos vs piece type
    pairs = {}
    for t, q in zip(true[wrong], p[wrong]):
        k = f"{CLASSES[t]}->{CLASSES[q] if q >= 0 else 'none'}"
        pairs[k] = pairs.get(k, 0) + 1
    out["top_confusions"] = dict(sorted(pairs.items(), key=lambda kv: -kv[1])[:10])
    return out


def gallery(pred: dict, cfg: dict, out_dir: Path) -> list[dict]:
    """6 correct and 6 failed own-test boards (CNN fine-tuned, labelled corners): letters = prediction, red = wrong."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("*.jpg"):
        f.unlink()
    errs = (pred["true"] != pred["pred_gt"]).sum(1)
    games = np.array([i.split("/")[0] for i in pred["image_ids"]])
    picks = []
    for kind, cond in (("ok", errs == 0), ("fail", errs > 0)):
        chosen = []
        for g in sorted(set(games)):  # two per game, spread over the game
            idx = np.flatnonzero(cond & (games == g))
            if kind == "fail":
                idx = idx[np.argsort(-errs[idx], kind="stable")]  # most errors first
                chosen += list(idx[:2])
            else:
                chosen += list(idx[np.linspace(0, len(idx) - 1, min(2, len(idx))).round().astype(int)]) if len(idx) else []
        picks += [(kind, i) for i in chosen[:6]]
    rows = []
    for kind, i in picks:
        image_id = str(pred["image_ids"][i])
        img = load_image(REPO_ROOT / cfg["paths"]["own_set"] / "raw" / image_id)
        s = 900 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        corners = pred["corners_gt"][i] * s
        H = geometry.plane_to_image_homography(corners)
        cv2.polylines(img, [corners.round().astype(np.int32)], True, (0, 200, 0), 2, cv2.LINE_AA)
        wrong = []
        for sq in range(64):
            t, q = int(pred["true"][i, sq]), int(pred["pred_gt"][i, sq])
            if t == 0 and q == 0:
                continue
            x, y = geometry.square_center(H, sq)
            letter = CLASSES[q] if q > 0 else "-"
            col = (230, 20, 20) if t != q else (255, 255, 255)
            for th, c in ((4, (0, 0, 0)), (2, col)):
                cv2.putText(img, letter, (int(x) - 7, int(y) + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.65, c, th, cv2.LINE_AA)
            if t != q:
                wrong.append(f"{chess.square_name(sq)} {CLASSES[t]}->{CLASSES[q]}")
        board = chess.Board(None)
        for sq in range(64):
            if pred["true"][i, sq]:
                board.set_piece_at(sq, chess.Piece.from_symbol(CLASSES[pred["true"][i, sq]]))
        strip = np.full((70, img.shape[1], 3), 255, np.uint8)
        cv2.putText(strip, f"{image_id}  true FEN: {board.board_fen()}", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(strip, ("wrong: " + ", ".join(wrong))[:110] if wrong else "all 64 squares right", (8, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 0, 0) if wrong else (0, 120, 0), 1, cv2.LINE_AA)
        name = f"{kind}_{image_id.replace('/', '_').rsplit('.', 1)[0]}.jpg"
        cv2.imwrite(str(out_dir / name), cv2.cvtColor(np.vstack([img, strip]), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        rows.append({"file": name, "image": image_id, "errors": wrong})
    return rows


def summary(m: dict, ea: dict, gal: list[dict], doc: dict) -> str:
    L = ["# Final results (P7, test splits)", "",
         f"Generated by `scripts/make_figures.py` from `results/final/metrics.json` (commit {doc['git_commit'][:7]}, "
         f"{doc['date'][:10]}). Test splits opened once; no tuning or reruns afterwards. Recognition is measured before "
         "any manual correction.", "",
         "Models: ChessReD-only = trained on ChessReD2K train (P3/P4); fine-tuned = ChessReD2K train + own games "
         "g01-g04 (P6). Settings: **labelled corners** (classifier only), **detected corners** (detector, orientation "
         "aligned to the truth, a missed board = all 64 squares wrong), **strict** (detector + guessed orientation, "
         "fully automatic).", "",
         f"Own test = games g06-g08, 93 photos. Unseen configurations = own-test photos whose piece placement occurs in "
         f"no fine-tune or val photo: {m['unseen_info']['own_test_unseen']['n']} photos "
         f"({m['unseen_info']['own_test_unseen']['dropped']} dropped).", "",
         "## Recognition", ""]
    for ts in SETS:
        L += [f"### {SETS[ts]}", "", "| model | setting | per-square acc | macro-F1 | complete boards | ≤ 1 wrong | wrong squares / board |",
              "|---|---|---|---|---|---|---|"]
        for mod in ("cnn_finetuned", "hog_svm_finetuned", "cnn", "hog_svm"):
            for s in SETTING_NAMES:
                c = m[ts][mod][s]
                b = c["board"]
                L.append(f"| {NAMES[mod]} | {SETTING_NAMES[s]} | {c['square']['per_square_acc']:.4f} | "
                         f"{c['square']['macro_f1']:.4f} | {pct(b['complete_board_acc'])} "
                         f"({round(b['complete_board_acc'] * b['n_boards'])}/{b['n_boards']}) | {pct(b['le1_error_rate'])} | "
                         f"{b['mean_errors_per_board']:.2f} |")
        L.append("")
    L += ["## Board detection and orientation", "",
          "| test set | board returned | correct (all corners within 2% of diagonal) | wrong board accepted | median corner error / diagonal | orientation guess right (CNN fine-tuned, correct detections) | median detection time |",
          "|---|---|---|---|---|---|---|"]
    for ts in SETS:
        d, o = m["detection"][ts], m["orientation"][ts]["cnn_finetuned"]
        L.append(f"| {SETS[ts]} | {pct(d['detected_rate'])} ({d['n_detected']}/{d['n']}) | {pct(d['success_rate'])} | "
                 f"{d['n_wrong_board_accepted']} | {100 * d['median_err_norm']:.2f}% | {pct(o['acc'])} ({o['n']}) | "
                 f"{d['median_detect_s']:.2f} s |")
    a, t = m["arrow"]["own_test"], m["timing"]
    L += ["", "## Arrow, timing", "",
          f"- Arrow placement (own test, every photo where the detector returned a board, orientation aligned): "
          f"**{a['n_hit']}/{a['n_valid']} = {pct(a['hit_rate'])}** with both arrow ends inside the true squares.",
          f"- Median scan time (`recognize`: detection + patches + CNN fine-tuned + orientation guess, own-test photos): "
          f"**GPU {t.get('median_scan_s_cuda', float('nan')):.2f} s · CPU {t['median_scan_s_cpu']:.2f} s**; "
          f"engine (local Stockfish, 1 s limit) median {t['median_engine_s']:.2f} s, separately.", ""]

    own = m["own_test"]["cnn_finetuned"]["gt_corners"]
    crit = [("CNN macro-F1 > HOG+SVM macro-F1, ChessReD2K test (ChessReD-only models)",
             f"{m['chessred2k_test']['cnn']['gt_corners']['square']['macro_f1']:.3f} vs "
             f"{m['chessred2k_test']['hog_svm']['gt_corners']['square']['macro_f1']:.3f}",
             m['chessred2k_test']['cnn']['gt_corners']['square']['macro_f1'] >
             m['chessred2k_test']['hog_svm']['gt_corners']['square']['macro_f1']),
            ("CNN macro-F1 > HOG+SVM macro-F1, own test (fine-tuned models)",
             f"{own['square']['macro_f1']:.3f} vs {m['own_test']['hog_svm_finetuned']['gt_corners']['square']['macro_f1']:.3f}",
             own['square']['macro_f1'] > m['own_test']['hog_svm_finetuned']['gt_corners']['square']['macro_f1']),
            ("Own test (≥ 50 configs): CNN macro-F1 ≥ 0.85", f"{own['square']['macro_f1']:.3f}",
             own['square']['macro_f1'] >= 0.85),
            ("Own test: CNN complete-board ≥ 60%", pct(own['board']['complete_board_acc']),
             own['board']['complete_board_acc'] >= 0.6),
            ("Arrow endpoints correct ≥ 95% of valid cases", pct(a['hit_rate']), (a['hit_rate'] or 0) >= 0.95),
            ("Median processing time ≤ 5 s per scan (CPU)", f"{t['median_scan_s_cpu']:.2f} s",
             t['median_scan_s_cpu'] <= 5)]
    L += ["## Proposal success criteria", "", "| criterion | measured | met |", "|---|---|---|"]
    L += [f"| {c} | {v} | {'yes' if ok else '**no**'} |" for c, v, ok in crit]
    p = own["square"]["per_square_acc"]
    pm = m["own_test"]["hog_svm_finetuned"]["gt_corners"]["square"]["per_square_acc"]
    L += ["", "### Why macro-F1 ≥ 0.85 and complete-board ≥ 60% cannot describe the same model", "",
          "A board is complete only if all 64 squares are right. If each square were right independently with "
          "probability p, complete-board accuracy would be p⁶⁴. 60% complete boards needs p ≥ 0.6^(1/64) = 0.9921 "
          "(at most about one wrong square in every two boards), while macro-F1 0.85 allows roughly one wrong square "
          "in ten among the pieces. A model at macro-F1 0.85 therefore has p⁶⁴ near zero: the two targets describe "
          f"very different models. Measured on the own test: CNN fine-tuned p = {p:.4f} → p⁶⁴ = {p ** 64:.3f}, "
          f"measured {pct(own['board']['complete_board_acc'])}; HOG+SVM fine-tuned p = {pm:.4f} → p⁶⁴ = {pm ** 64:.2e}, "
          f"measured {pct(m['own_test']['hog_svm_finetuned']['gt_corners']['board']['complete_board_acc'])}. Errors "
          "cluster on a few hard photos, so measured complete-board accuracy is a little above p⁶⁴ "
          "(figure `compounding.png`).", ""]
    L += ["## Error analysis (own test, CNN fine-tuned, labelled corners)", "",
          "| squares | all squares: errors / n (rate) | occupied squares only |", "|---|---|---|"]
    for k in ea["by_region_all"]:
        r1, r2 = ea["by_region_all"][k], ea["by_region_occupied"][k]
        L.append(f"| {k} | {r1['errors']}/{r1['n']} ({pct(r1['rate'])}) | {r2['errors']}/{r2['n']} ({pct(r2['rate'])}) |")
    L += ["", "| true content | errors / n | rate |", "|---|---|---|"]
    L += [f"| {k} | {v['errors']}/{v['n']} | {pct(v['rate'])} |" for k, v in ea["by_piece_and_square_colour"].items()]
    kq = ea["kings_queens"]
    L += ["", f"Kings and queens (the hardest classes) stand on the logo squares in the opening: their error rate is "
          f"{pct(kq['on logo squares']['rate'])} on the logo squares ({kq['on logo squares']['n']}) and "
          f"{pct(kq['elsewhere']['rate'])} elsewhere ({kq['elsewhere']['n']}), so the logos do not explain the "
          "logo-square errors: the piece types do."]
    L += ["", "Most frequent confusions (true->predicted): " + ", ".join(f"{k} {v}" for k, v in ea["top_confusions"].items()),
          "", "## Gallery", "", "`results/final/gallery/` (local only, built from own photos): "
          "letters = CNN fine-tuned prediction at labelled corners, red = wrong, '-' = piece missed.", ""]
    L += [f"- `{g['file']}`: {'all right' if not g['errors'] else ', '.join(g['errors'])}" for g in gal]
    L += ["", "## Limitations", "",
          "- The own test games g06-g08 were shot on the same day and in the same lighting as the training games "
          "(protocol deviation, decision 2026-12-22): own-test numbers cover new games, angles and spots, not new "
          "lighting or a new room.",
          "- One chess set and one board: the fine-tuned models are not shown to work on other sets.",
          "- ChessReD2K test games come from the same recording setup as its train games.", "",
          "Figures: `results/final/figures/` (confusion.png, comparison.png, domain_shift.png, per_class_f1.png, "
          "compounding.png, detection.png).", ""]
    return "\n".join(L)


def main() -> None:
    cfg = load_config()
    final = REPO_ROOT / cfg["paths"]["results"] / "final"
    doc = json.loads((final / "metrics.json").read_text(encoding="utf-8"))
    m = doc["metrics"]
    preds = {}
    for f in (final / "predictions").glob("*__*.npz"):
        ts, mod = f.stem.split("__")
        preds[(ts, mod)] = dict(np.load(f))
    fig_dir = final / "figures"
    fig_dir.mkdir(exist_ok=True)
    confusion_fig(m, fig_dir / "confusion.png")
    comparison_fig(m, fig_dir / "comparison.png")
    domain_fig(m, fig_dir / "domain_shift.png")
    per_class_fig(m, fig_dir / "per_class_f1.png")
    compounding_fig(m, fig_dir / "compounding.png")
    detection_fig(m, preds, fig_dir / "detection.png")
    ea = {mod: error_analysis(preds[("own_test", mod)]) for mod in ("cnn_finetuned", "hog_svm_finetuned")}
    (final / "error_analysis.json").write_text(json.dumps(ea, indent=1), encoding="utf-8")
    gal = gallery(preds[("own_test", "cnn_finetuned")], cfg, final / "gallery")
    path = REPO_ROOT / cfg["paths"]["results"] / "summary.md"
    path.write_text(summary(m, ea["cnn_finetuned"], gal, doc), encoding="utf-8")
    print("wrote", path.relative_to(REPO_ROOT), "| gallery", len(gal), "images")


if __name__ == "__main__":
    main()
