"""Fine-tune ResNet-18 on cached ChessReD2K train patches, select on val (P4 Task 4.2).

Writes results/<experiment>/metrics.json (val square + board metrics of the best epoch, history, train time, GPU name,
inference ms per board on GPU and CPU) and curves.png. Val is always the complete split.

Usage: python scripts/train_cnn.py --patches data/patches/chessred2k_hf0.5 --epochs 10 --lr 3e-4 --batch-size 256
       [--weighted-loss] [--subset 0.05] --out models/resnet18_chessred.pt --experiment p4_cnn_val
"""
import argparse
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch

from chess_solver.cnn import CnnClassifier, PatchDataset, build_model, train_model
from chess_solver.config import REPO_ROOT, load_config
from chess_solver.metrics import board_metrics, save_metrics, square_metrics
from chess_solver.position import CLASSES

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def ms_per_board(clf: CnnClassifier, patches: np.ndarray, boards: int = 10) -> float:
    """Mean wall time to classify one board (64 patches), after one warm-up board."""
    clf.predict_proba(patches[:64])
    t = time.perf_counter()
    for b in range(boards):
        clf.predict_proba(patches[b * 64:(b + 1) * 64])
    return round(1000 * (time.perf_counter() - t) / boards, 1)


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patches", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--weighted-loss", action="store_true")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--subset", type=float, default=None, help="fraction of train images (seeded), for smoke runs")
    ap.add_argument("--out", type=Path, default=Path(cfg["classifier"]["cnn_path"]))
    ap.add_argument("--experiment", required=True)
    args = ap.parse_args()
    pdir = args.patches if args.patches.is_absolute() else REPO_ROOT / args.patches
    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out

    ytr = np.load(pdir / "train_labels.npy")
    xva, yva = np.load(pdir / "val_patches.npy"), np.load(pdir / "val_labels.npy")
    if args.subset:
        n_img = len(ytr) // 64
        images = np.sort(np.random.default_rng(cfg["seed"]).permutation(n_img)[:max(1, round(args.subset * n_img))])
        rows = (images[:, None] * 64 + np.arange(64)).ravel()
        xtr, ytr = np.load(pdir / "train_patches.npy", mmap_mode="r")[rows], ytr[rows]
    else:
        xtr = np.load(pdir / "train_patches.npy", mmap_mode="r")  # workers re-open the memmap (PatchDataset pickling)
    counts = np.bincount(ytr, minlength=len(CLASSES))
    weights = torch.tensor(len(ytr) / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32)  # "balanced"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"train {len(ytr)} val {len(yva)} patches on {device}; weighted loss {args.weighted_loss}")

    t = time.perf_counter()
    hist = train_model(build_model(len(CLASSES)), PatchDataset(xtr, ytr, train=True), PatchDataset(xva, yva, False),
                       epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                       class_weights=weights if args.weighted_loss else None, device=device, out_path=out,
                       num_workers=args.num_workers, seed=cfg["seed"])
    train_s = time.perf_counter() - t
    hist["best_epoch"] += 1  # 1-based in metrics.json, like the epoch printout and curves

    clf = CnnClassifier.load(out, device)
    pred = clf.predict(xva)
    sq = square_metrics(yva, pred)
    bd = board_metrics(yva.reshape(-1, 64), pred.reshape(-1, 64))
    speed = {"gpu": ms_per_board(clf, xva) if device == "cuda" else None,
             "cpu": ms_per_board(CnnClassifier.load(out, "cpu"), xva)}

    exp_dir = REPO_ROOT / cfg["paths"]["results"] / args.experiment
    exp_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    ep = np.arange(1, args.epochs + 1)
    ax[0].plot(ep, hist["train_loss"])
    ax[0].set(title="train loss", xlabel="epoch")
    ax[1].plot(ep, hist["val_macro_f1"], label="val macro-F1")
    ax[1].plot(ep, hist["val_acc"], label="val per-square acc")
    ax[1].set(title="val", xlabel="epoch")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(exp_dir / "curves.png", dpi=120)

    metrics = {"split": "val", "patches": str(args.patches), "subset": args.subset, "epochs": args.epochs,
               "lr": args.lr, "batch_size": args.batch_size, "weighted_loss": args.weighted_loss,
               "n_train": int(len(ytr)), "history": hist, "best_epoch": hist["best_epoch"], "square": sq,
               "board": bd, "train_s": round(train_s, 1), "device": device,
               "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
               "inference_ms_per_board": speed, "model": str(args.out)}
    path = save_metrics(metrics, args.experiment, cfg)
    print(f"[{args.experiment}] best epoch {hist['best_epoch']} | val acc {sq['per_square_acc']:.4f} macro-F1 "
          f"{sq['macro_f1']:.4f} complete-board {bd['complete_board_acc']:.4f} | {speed} ms/board | "
          f"{train_s / 60:.1f} min -> {path}")


if __name__ == "__main__":
    main()
