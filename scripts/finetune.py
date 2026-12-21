"""Fine-tune on ChessReD2K train + own finetune patches, select on own val (P6 Task 6.4 Step 4).

Own patches are oversampled by repetition so that about `--own-fraction` of every shuffled batch is own-set patches.
Each fraction (at most 2, per the phase file) is one run; the run with the best own-val macro-F1 is kept.
  cnn:     starts from --init (P4 model), AdamW + cosine, checkpoint = best own-val epoch.
  hog_svm: P3 hyperparameters (alpha 1e-5, empty-keep 0.3 on ChessReD rows); --alpha may list values to re-check.
Both report own val and ChessReD2K val (forgetting check). Never touches test splits (P7 only).
Writes results/<experiment>/metrics.json and the chosen model to --out.

Usage: python scripts/finetune.py --model cnn --own-fraction 0.25 0.5 --experiment p6_finetune_cnn_val
       python scripts/finetune.py --model hog_svm --own-fraction 0.25 0.5 --experiment p6_finetune_hog_val
"""
import argparse
import shutil
import time
from pathlib import Path

import numpy as np

from chess_solver.config import REPO_ROOT, load_config
from chess_solver.metrics import board_metrics, save_metrics, square_metrics


def repeats_for_fraction(n_base: int, n_own: int, fraction: float) -> int:
    """Times to repeat the own rows so they make up about `fraction` of base + own (at least once)."""
    return max(1, round(fraction * n_base / ((1 - fraction) * n_own)))


def scores(clf, x: np.ndarray, y: np.ndarray) -> dict:
    pred = clf.predict(np.asarray(x))
    return {"square": square_metrics(y, pred), "board": board_metrics(y.reshape(-1, 64), pred.reshape(-1, 64))}


def run_cnn(args, cfg, xc, yc, xo, yo, xv, yv, k: int, out: Path) -> dict:
    import torch
    from torch.utils.data import ConcatDataset, Subset

    from chess_solver.cnn import CnnClassifier, PatchDataset, train_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CnnClassifier.load(REPO_ROOT / args.init, device).model
    own = PatchDataset(xo, yo, train=True)
    train = ConcatDataset([PatchDataset(xc, yc, train=True), Subset(own, np.tile(np.arange(len(yo)), k))])
    hist = train_model(model, train, PatchDataset(xv, yv, False), epochs=args.epochs, lr=args.lr,
                       batch_size=args.batch_size, class_weights=None, device=device, out_path=out,
                       num_workers=args.num_workers, seed=cfg["seed"])
    hist["best_epoch"] += 1  # 1-based, as in P4
    return {"history": hist, "device": device, "clf": CnnClassifier.load(out, device)}


def run_hog(args, cfg, xc, yc, xo, yo, xv, yv, k: int, out: Path, cache: dict) -> dict:
    from chess_solver.hog_svm import HogSvmClassifier

    probe = HogSvmClassifier()
    if "fc" not in cache:  # HOG once for all fractions and alphas
        rng = np.random.default_rng(cfg["seed"])
        cache["rows"] = np.flatnonzero((yc != 0) | (rng.random(len(yc)) < args.empty_keep))
        cache["fc"], cache["fo"], cache["fv"] = (probe.features(np.asarray(xc[cache["rows"]])),
                                                 probe.features(np.asarray(xo)), probe.features(np.asarray(xv)))
    f = np.concatenate([cache["fc"], np.tile(cache["fo"], (k, 1))])
    y = np.concatenate([yc[cache["rows"]], np.tile(yo, k)])
    best = None
    for alpha in args.alpha:
        clf = HogSvmClassifier(alpha=alpha).fit(None, y, features=f)
        f1 = square_metrics(yv, clf.predict(None, features=cache["fv"]))["macro_f1"]
        print(f"  alpha={alpha:g} own val macro-F1 {f1:.4f}", flush=True)
        if best is None or f1 > best[0]:
            best = f1, alpha, clf
    best[2].save(out)
    return {"alpha": best[1], "clf": best[2]}


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["cnn", "hog_svm"], required=True)
    ap.add_argument("--own-fraction", type=float, nargs="+", default=[0.25, 0.5])
    ap.add_argument("--chessred-patches", type=Path, default=Path("data/patches/chessred2k_hf0.5"))
    ap.add_argument("--own-patches", type=Path, default=Path("data/patches/own_hf0.5"))
    ap.add_argument("--init", type=Path, default=Path("models/resnet18_chessred.pt"), help="cnn start checkpoint (P4)")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--alpha", type=float, nargs="+", default=[1e-5])
    ap.add_argument("--empty-keep", type=float, default=0.3)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--experiment", required=True)
    args = ap.parse_args()
    if len(args.own_fraction) > 2 or not all(0 < f < 1 for f in args.own_fraction):
        ap.error("--own-fraction: at most 2 values in (0, 1) (phase file)")
    ext = ".pt" if args.model == "cnn" else ".joblib"
    out = REPO_ROOT / (args.out or Path(cfg["paths"]["models"]) / f"{'resnet18' if args.model == 'cnn' else 'hog_svm'}_finetuned{ext}")

    def load(d: Path, split: str):
        d = REPO_ROOT / d
        return np.load(d / f"{split}_patches.npy", mmap_mode="r"), np.load(d / f"{split}_labels.npy")

    xc, yc = load(args.chessred_patches, "train")
    xcv, ycv = load(args.chessred_patches, "val")
    xo, yo = load(args.own_patches, "finetune")
    xv, yv = load(args.own_patches, "val")
    print(f"ChessReD train {len(yc)}, own finetune {len(yo)}, own val {len(yv)}, ChessReD val {len(ycv)} patches")

    runs, best, cache = [], None, {}
    for frac in args.own_fraction:
        n_base = len(yc) if args.model == "cnn" else int((yc != 0).sum() + args.empty_keep * (yc == 0).sum())
        k = repeats_for_fraction(n_base, len(yo), frac)
        tmp = out.with_name(f"{out.stem}_f{frac:g}{ext}")
        t = time.perf_counter()
        print(f"own fraction {frac:g}: own rows x{k}", flush=True)
        r = (run_cnn(args, cfg, xc, yc, xo, yo, xv, yv, k, tmp) if args.model == "cnn"
             else run_hog(args, cfg, xc, yc, xo, yo, xv, yv, k, tmp, cache))
        clf = r.pop("clf")
        run = {"own_fraction": frac, "own_repeats": k, "train_s": round(time.perf_counter() - t, 1), **r,
               "own_val": scores(clf, xv, yv), "model": str(tmp.relative_to(REPO_ROOT))}
        runs.append(run)
        print(f"  own val macro-F1 {run['own_val']['square']['macro_f1']:.4f} "
              f"complete boards {run['own_val']['board']['complete_board_acc']:.3f}", flush=True)
        if best is None or run["own_val"]["square"]["macro_f1"] > best[0]["own_val"]["square"]["macro_f1"]:
            best = run, clf, tmp

    run, clf, tmp = best
    shutil.copyfile(tmp, out)
    metrics = {"model_type": args.model, "chosen": {k: v for k, v in run.items() if k != "history"},
               "runs": runs, "own_val": run["own_val"], "chessred_val": scores(clf, xcv, ycv),
               "model": str(out.relative_to(REPO_ROOT)), "init": str(args.init) if args.model == "cnn" else None,
               "epochs": args.epochs, "lr": args.lr, "empty_keep": args.empty_keep}
    save_metrics(metrics, args.experiment, cfg)
    ov, cv = metrics["own_val"], metrics["chessred_val"]
    print(f"[{args.experiment}] chosen own fraction {run['own_fraction']:g} | own val macro-F1 "
          f"{ov['square']['macro_f1']:.4f} complete {ov['board']['complete_board_acc']:.3f} | ChessReD val macro-F1 "
          f"{cv['square']['macro_f1']:.4f} complete {cv['board']['complete_board_acc']:.3f} -> {out}")


if __name__ == "__main__":
    main()
