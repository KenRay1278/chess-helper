"""Train the HOG+SVM baseline on cached train patches and evaluate on val (P3 Task 3.3).

Grid-searches every (alpha, empty-keep) pair on val macro-F1, keeps the best model, saves it and writes
results/<experiment>/metrics.json (val square + board metrics, the grid, train time, inference ms per board).
--empty-keep keeps a seeded random fraction of empty squares in training only; val is always complete.

Usage: python scripts/train_hog_svm.py --patches data/patches/chessred2k_hf1.0 [--max-train-images N]
       [--alpha 1e-5 1e-4 1e-3] [--empty-keep 0.3 1.0] --out models/hog_svm.joblib --experiment p3_hog_svm_val
"""
import argparse
import time
from pathlib import Path

import numpy as np

from chess_solver.config import REPO_ROOT, load_config
from chess_solver.hog_svm import HogSvmClassifier
from chess_solver.metrics import board_metrics, save_metrics, square_metrics


def train_rows(labels: np.ndarray, max_images: int | None, empty_keep: float, seed: int) -> np.ndarray:
    """Row indices of the training subset: the first max_images images of a seeded shuffle, then empties thinned."""
    rng = np.random.default_rng(seed)
    images = np.arange(len(labels) // 64)
    if max_images is not None:
        images = np.sort(rng.permutation(images)[:max_images])
    rows = (images[:, None] * 64 + np.arange(64)).ravel()
    keep = (labels[rows] != 0) | (rng.random(len(rows)) < empty_keep)
    return rows[keep]


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patches", type=Path, required=True)
    ap.add_argument("--max-train-images", type=int, default=None)
    ap.add_argument("--alpha", type=float, nargs="+", default=[1e-4])
    ap.add_argument("--empty-keep", type=float, nargs="+", default=[1.0])
    ap.add_argument("--out", type=Path, default=Path(cfg["classifier"]["hog_svm_path"]))
    ap.add_argument("--experiment", required=True)
    args = ap.parse_args()
    pdir = args.patches if args.patches.is_absolute() else REPO_ROOT / args.patches

    def load(split):
        return np.load(pdir / f"{split}_patches.npy", mmap_mode="r"), np.load(pdir / f"{split}_labels.npy")

    (xtr, ytr), (xva, yva) = load("train"), load("val")
    probe = HogSvmClassifier()
    t = time.perf_counter()
    rows_all = train_rows(ytr, args.max_train_images, 1.0, cfg["seed"])
    ftr = probe.features(xtr[rows_all])  # HOG once; each grid point picks its rows (a subset of the sorted rows_all)
    fva = probe.features(xva)
    hog_s = time.perf_counter() - t
    print(f"HOG: {len(rows_all)} train + {len(yva)} val patches in {hog_s:.0f} s")

    grid, best = [], None
    for ek in args.empty_keep:
        rows = train_rows(ytr, args.max_train_images, ek, cfg["seed"])
        f = ftr[np.searchsorted(rows_all, rows)]
        for alpha in args.alpha:
            t = time.perf_counter()
            clf = HogSvmClassifier(alpha=alpha).fit(None, ytr[rows], features=f)
            fit_s = time.perf_counter() - t
            m = square_metrics(yva, clf.predict(None, features=fva))
            grid.append({"alpha": alpha, "empty_keep": ek, "n_train": int(len(rows)), "fit_s": round(fit_s, 1),
                         "val_macro_f1": m["macro_f1"], "val_per_square_acc": m["per_square_acc"]})
            print(f"alpha={alpha:g} empty_keep={ek:g} n={len(rows)} fit={fit_s:.0f}s val macro-F1={m['macro_f1']:.4f} "
                  f"acc={m['per_square_acc']:.4f}")
            if best is None or m["macro_f1"] > best[0]["val_macro_f1"]:
                best = grid[-1], clf

    params, clf = best
    t = time.perf_counter()
    pred = clf.predict(xva)  # timed end to end (HOG + SVM) for inference speed
    infer_ms = 1000 * (time.perf_counter() - t) / (len(yva) // 64)
    sq = square_metrics(yva, pred)
    bd = board_metrics(yva.reshape(-1, 64), pred.reshape(-1, 64))
    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    clf.save(out)
    metrics = {"split": "val", "patches": str(args.patches), "max_train_images": args.max_train_images,
               "best": params, "grid": grid, "square": sq, "board": bd, "hog_s": round(hog_s, 1),
               "train_s": params["fit_s"], "inference_ms_per_board": round(infer_ms, 1), "model": str(args.out)}
    path = save_metrics(metrics, args.experiment, cfg)
    print(f"[{args.experiment}] best alpha={params['alpha']:g} empty_keep={params['empty_keep']:g} | val acc "
          f"{sq['per_square_acc']:.4f} macro-F1 {sq['macro_f1']:.4f} complete-board {bd['complete_board_acc']:.4f} "
          f"| {infer_ms:.0f} ms/board -> {path}")


if __name__ == "__main__":
    main()
