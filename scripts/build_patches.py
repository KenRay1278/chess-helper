"""Build cached patch datasets (P2 Task 2.3; own set: P6 Task 6.4).

Writes data/patches/{chessred2k|own}_hf{hf}/ with, per split: {split}_patches.npy (uint8 (N, H, W, 3), written as a memmap),
{split}_labels.npy (int64 (N,)), {split}_index.json ([image_id, square] per row), plus meta.json (config snapshot,
git commit, date, counts). Also saves results/debug/patch_sheet_{split}.png: the first image's 64 patches as a board.
Load later with np.load(path, mmap_mode="r").

Usage: python scripts/build_patches.py [--dataset chessred2k|own] --height-factor 1.0 [--splits ...] [--max-images N] [--workers K]
Splits: chessred2k = train val test; own = finetune val test (default: all of the dataset's splits).
"""
import argparse
import datetime as dt
import functools
import json
import os
import random
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import cv2
import numpy as np
from tqdm import tqdm

from chess_solver.config import REPO_ROOT, load_config
from chess_solver.datasets import Sample, load_chessred2k, load_own_set, sample_patches
from chess_solver.position import CLASSES


def select_samples(samples: list[Sample], max_images: int | None, seed: int) -> list[Sample]:
    """All samples (original order), or the first `max_images` of a seeded shuffle."""
    if max_images is None:
        return samples
    order = list(samples)
    random.Random(seed).shuffle(order)
    return order[:max_images]


def build_split(samples: list[Sample], out_dir: Path, split: str, width: int, height: int, height_factor: float,
                workers: int = 0) -> int:
    """Cut and store 64 patches per sample; returns the number of patch rows. workers=0 runs in this process."""
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{split}_patches.npy"
    partial = out_dir / f"{split}_patches.partial.npy"  # renamed at the end: an interrupted build leaves no valid-looking cache
    n = 64 * len(samples)
    arr = np.lib.format.open_memmap(partial, mode="w+", dtype=np.uint8, shape=(n, height, width, 3))
    job = functools.partial(sample_patches, width=width, height=height, height_factor=height_factor)
    bar = dict(total=len(samples), desc=split, unit="img")
    if workers:
        with ProcessPoolExecutor(workers) as pool:
            for i, p in enumerate(tqdm(pool.map(job, samples, chunksize=4), **bar)):
                arr[64 * i:64 * (i + 1)] = p
    else:
        for i, s in enumerate(tqdm(samples, **bar)):
            arr[64 * i:64 * (i + 1)] = job(s)
    arr.flush()
    del arr  # release the file handle before renaming (Windows)
    os.replace(partial, final)
    np.save(out_dir / f"{split}_labels.npy", np.concatenate([s.labels for s in samples]).astype(np.int64)
            if samples else np.zeros(0, np.int64))
    index = [[s.image_id, sq] for s in samples for sq in range(64)]
    (out_dir / f"{split}_index.json").write_text(json.dumps(index), encoding="utf-8")
    return n


def contact_sheet(patches: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """64 patches (64, H, W, 3) -> RGB board grid (rank 8 at the top), each with its square and class name."""
    h, w = patches.shape[1:3]
    scale = max(1, 96 // w)
    ch, cw, strip = h * scale, w * scale, 18
    sheet = np.full((8 * (ch + strip), 8 * cw, 3), 255, np.uint8)
    for sq in range(64):
        r, c = 7 - sq // 8, sq % 8
        y, x = r * (ch + strip), c * cw
        sheet[y:y + ch, x:x + cw] = cv2.resize(patches[sq], (cw, ch), interpolation=cv2.INTER_NEAREST)
        text = f"{chess.square_name(sq)} {CLASSES[labels[sq]]}"
        cv2.putText(sheet, text, (x + 3, y + ch + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    return sheet


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--height-factor", type=float, default=cfg["patches"]["height_factor"])
    ap.add_argument("--dataset", default="chessred2k", choices=["chessred2k", "own"])
    ap.add_argument("--splits", nargs="+", default=None, choices=["train", "finetune", "val", "test"])
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()

    width, height = cfg["patches"]["width"], cfg["patches"]["height"]
    out_dir = REPO_ROOT / cfg["paths"]["patches"] / f"{args.dataset}_hf{args.height_factor}"
    own_splits = tuple(args.splits or ("finetune", "val", "test"))  # only the requested own splits are read
    data = (load_own_set(REPO_ROOT / cfg["paths"]["own_set"], own_splits) if args.dataset == "own"
            else load_chessred2k(REPO_ROOT / cfg["paths"]["chessred"]))
    if args.splits is None:
        args.splits = list(data)
    if bad := set(args.splits) - set(data):
        ap.error(f"{args.dataset} has no split(s) {sorted(bad)}")
    debug = REPO_ROOT / cfg["paths"]["results"] / "debug"
    debug.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in args.splits:
        samples = select_samples(data[split], args.max_images, cfg["seed"])
        counts[split] = build_split(samples, out_dir, split, width, height, args.height_factor, args.workers)
        if samples:
            p = np.load(out_dir / f"{split}_patches.npy", mmap_mode="r")
            sheet = contact_sheet(np.asarray(p[:64]), samples[0].labels)
            cv2.imwrite(str(debug / f"patch_sheet_{args.dataset}_{split}.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        print(f"{split}: {counts[split]} patches")
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta.update(config=cfg, git_commit=_git_commit(), date=dt.datetime.now().isoformat(timespec="seconds"),
                height_factor=args.height_factor, width=width, height=height)
    meta.setdefault("splits", {}).update({s: {"patches": n, "max_images": args.max_images} for s, n in counts.items()})
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"patch cache -> {out_dir} ({', '.join(f'{s}: {n}' for s, n in counts.items())})")


if __name__ == "__main__":
    main()
