"""Score saved classifiers on a cached patch split (P6 Task 6.4 Step 3 "before" numbers). Never on test (P7 only).

Usage: python scripts/eval_patches.py --patches data/patches/own_hf0.5 --split val --experiment p6_before_val
Writes results/<experiment>/metrics.json with square and board metrics per classifier (config paths) and prints one line each.
"""
import argparse
from pathlib import Path

import numpy as np

from chess_solver.config import REPO_ROOT, load_config
from chess_solver.metrics import board_metrics, save_metrics, square_metrics
from chess_solver.recognize import load_classifier


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patches", type=Path, required=True)
    ap.add_argument("--split", choices=["val", "finetune"], default="val", help="test is evaluated only in P7")
    ap.add_argument("--classifiers", nargs="+", default=["cnn", "hog_svm"], choices=["cnn", "hog_svm"])
    ap.add_argument("--experiment", required=True)
    args = ap.parse_args()

    d = REPO_ROOT / args.patches
    x = np.load(d / f"{args.split}_patches.npy", mmap_mode="r")
    y = np.load(d / f"{args.split}_labels.npy")
    metrics = {"patches": str(args.patches), "split": args.split, "n_patches": len(y), "n_boards": len(y) // 64}
    for name in args.classifiers:
        pred = load_classifier(cfg, name).predict(np.asarray(x))
        sq, bd = square_metrics(y, pred), board_metrics(y.reshape(-1, 64), pred.reshape(-1, 64))
        metrics[name] = {"model": cfg["classifier"][f"{name}_path"], "square": sq, "board": bd}
        print(f"[{args.experiment}] {name}: acc {sq['per_square_acc']:.4f} macro-F1 {sq['macro_f1']:.4f} | "
              f"complete boards {bd['complete_board_acc']:.3f}, mean errors/board {bd['mean_errors_per_board']:.2f}")
    save_metrics(metrics, args.experiment, cfg)


if __name__ == "__main__":
    main()
