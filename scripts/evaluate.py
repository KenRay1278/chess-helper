"""Final evaluation on the test splits (P7 Task 7.1): the only script that opens ChessReD2K test and own test.

Grid: test set (chessred2k_test, own_test, own_test_unseen) x model (hog_svm, cnn = ChessReD-only; hog_svm_finetuned,
cnn_finetuned = P6) x setting:
  gt_corners        labelled corners, classifier only
  detected_aligned  detected corners, orientation aligned to ground truth; detection failures = all 64 squares wrong
  strict            detected corners + guessed orientation, no correction; failures = all wrong
own_test_unseen = own test photos whose piece placement appears in no finetune or val photo (decision 2026-12-13).
Also: corner metrics and orientation accuracy per test set, arrow hit rate and timing (own test).
Recognition is always measured before any manual correction. Aborts if the frozen own-test hashes differ.

Writes results/final/metrics.json (grid keyed [test_set][model][setting]), predictions/*.npz, engine_cache.json.

Usage: python scripts/evaluate.py --out results/final
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from chess_solver import geometry
from chess_solver.config import REPO_ROOT, load_config
from chess_solver.imageio import load_image
from chess_solver.metrics import arrow_hit, board_metrics, corner_metrics, save_metrics, square_metrics
from chess_solver.orientation import guess_orientation
from chess_solver.patches import extract_patches

SETTINGS = ("gt_corners", "detected_aligned", "strict")
MODELS = {  # name -> (type, path relative to models/)
    "hog_svm": ("hog_svm", "hog_svm.joblib"),
    "cnn": ("cnn", "resnet18_chessred.pt"),
    "hog_svm_finetuned": ("hog_svm", "hog_svm_finetuned.joblib"),
    "cnn_finetuned": ("cnn", "resnet18_finetuned.pt"),
}
# Frozen 2026-12-22 (docs/decisions.md): labels.json SHA-256, photos SHA-256 (sorted file hashes, newline-joined)
FROZEN = {
    "g06": ("3b4b4da1155365558002ac93bd73d2de4bc0e90d4acd4d43060b3a9198a1d667",
            "2716eca5ccb74e24371c7cb5391580544f81e87e42d28413de202f1c99d69780"),
    "g07": ("b11a5ae6517d9bcee3db441edc5f5b2b58f64454f263c1bbfa29943fe390f19e",
            "a695f9a5fbac38dbe82c138bf506f2be01f657aff75709bc7b58c58d9e620f7c"),
    "g08": ("fb4263aa7152318521f4916bdb9acfb5d28dcfd5268b0ec4b8b5701b76717dbe",
            "790b393f5fc73199b3ab5106e8cecf48eb58e2eba0c3cc0efdf8e2d7d9097d54"),
}


def game_hashes(game_dir: Path) -> tuple[str, str]:
    """(labels.json SHA-256, SHA-256 of the newline-joined sorted SHA-256s of the game's photos)."""
    photos = sorted(hashlib.sha256(p.read_bytes()).hexdigest() for p in game_dir.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    return (hashlib.sha256((game_dir / "labels.json").read_bytes()).hexdigest(),
            hashlib.sha256("\n".join(photos).encode()).hexdigest())


def aligned_k(det_tlbr: np.ndarray, true_corners: np.ndarray) -> int:
    """k whose oriented detected corners are closest to the annotated a1, h1, h8, a8."""
    return min(range(4), key=lambda k: np.linalg.norm(geometry.orient_corners(det_tlbr, k) - true_corners, axis=1).mean())


def run_set(samples, models: dict, detect, cfg: dict, log_every: int = 25) -> dict:
    """Classify every sample with every model at gt and detected corners. Returns arrays per set and per model:
    true (B, 64); det_tlbr (B, 4, 2) NaN on failure; k_true (B,) -1 on failure; corner_ok (B,);
    per model: gt, aligned, strict (B, 64) labels (-1 on failure), proba_gt (B, 64, 13), k_guess (B,)."""
    p = cfg["patches"]
    B = len(samples)
    out = {"true": np.stack([s.labels for s in samples]) if B else np.zeros((0, 64), np.int64),
           "image_ids": np.array([s.image_id for s in samples]),
           "corners_gt": np.stack([s.corners for s in samples]) if B else np.zeros((0, 4, 2), np.float32),
           "det_tlbr": np.full((B, 4, 2), np.nan, np.float32), "k_true": np.full(B, -1), "corner_ok": np.zeros(B, bool),
           "detect_s": np.zeros(B), "models": {}}
    for m in models:
        out["models"][m] = {"gt": np.zeros((B, 64), np.int64), "aligned": np.full((B, 64), -1),
                            "strict": np.full((B, 64), -1), "proba_gt": np.zeros((B, 64, 13), np.float16),
                            "k_guess": np.full(B, -1)}
    for i, s in enumerate(samples):
        image = load_image(s.image_path)
        t = time.perf_counter()
        det_tlbr = detect(image)
        out["detect_s"][i] = time.perf_counter() - t
        gt_patches = extract_patches(image, s.corners, p["width"], p["height"], p["height_factor"])
        det_patches = None
        if det_tlbr is not None:
            det_tlbr = np.asarray(det_tlbr, np.float32)
            out["det_tlbr"][i] = det_tlbr
            out["k_true"][i] = aligned_k(det_tlbr, s.corners)
            out["corner_ok"][i] = corner_metrics(geometry.order_corners(s.corners)[None], [det_tlbr])["success_rate"] == 1
            det_patches = extract_patches(image, geometry.orient_corners(det_tlbr, 0), p["width"], p["height"],
                                          p["height_factor"])
        for name, clf in models.items():
            r = out["models"][name]
            proba = np.asarray(clf.predict_proba(gt_patches))
            r["proba_gt"][i], r["gt"][i] = proba, proba.argmax(1)
            if det_patches is not None:
                labels0 = np.asarray(clf.predict_proba(det_patches)).argmax(1)
                r["k_guess"][i] = guess_orientation(labels0)[0]
                r["aligned"][i] = geometry.rotate_labels(labels0, out["k_true"][i])
                r["strict"][i] = geometry.rotate_labels(labels0, r["k_guess"][i])
        if log_every and (i + 1) % log_every == 0:
            print(f"  {i + 1}/{B}", flush=True)
    return out


def cells(run: dict, mask: np.ndarray | None = None) -> tuple[dict, dict, dict]:
    """-> (grid {model: {setting: {square, board}}}, detection summary, orientation acc per model) on the masked rows."""
    mask = np.ones(len(run["true"]), bool) if mask is None else np.asarray(mask, bool)
    true, failed = run["true"][mask], np.isnan(run["det_tlbr"][mask, 0, 0])
    grid, orient = {}, {}
    for name, r in run["models"].items():
        grid[name] = {}
        for setting, key in zip(SETTINGS, ("gt", "aligned", "strict")):
            pred = r[key][mask]
            # failed rows hold -1: scored as wrong on every square (square metrics: -1 is never a true class)
            grid[name][setting] = {"square": square_metrics(true, pred),
                                   "board": board_metrics(true, np.where(pred < 0, 0, pred),
                                                          failed=failed if setting != "gt_corners" else None)}
        ok = run["corner_ok"][mask]
        orient[name] = {"acc": float(np.mean(r["k_guess"][mask][ok] == run["k_true"][mask][ok])) if ok.any() else None,
                        "n": int(ok.sum())}
    dets = [None if np.isnan(d[0, 0]) else d for d in run["det_tlbr"][mask]]
    det = {**corner_metrics(np.stack([geometry.order_corners(c) for c in run["corners_gt"][mask]]), dets),
           "detected_rate": float(1 - failed.mean()), "n_detected": int((~failed).sum()),
           "n_wrong_board_accepted": int((~failed & ~run["corner_ok"][mask]).sum()),
           "median_detect_s": float(np.median(run["detect_s"][mask]))}
    return grid, det, orient


def arrows(samples, run: dict, fens: dict[str, str], engine, cache: dict) -> dict:
    """Best move for the true FEN (engine results cached by FEN) -> both arrow endpoints inside the true squares, for
    every photo whose detection returned corners (aligned orientation). Game-over positions are skipped."""
    from chess_solver.engine import EngineError

    rows = []
    for i, s in enumerate(samples):
        if run["k_true"][i] < 0:
            continue
        fen = fens[s.image_id]
        if fen not in cache:
            try:
                r = engine(fen)
                cache[fen] = {"uci": r.uci, "san": r.san, "source": r.source, "seconds": r.seconds}
            except EngineError as e:
                cache[fen] = {"uci": None, "error": str(e)}
        if cache[fen]["uci"] is None:
            continue
        H_det = geometry.plane_to_image_homography(geometry.orient_corners(run["det_tlbr"][i], int(run["k_true"][i])))
        rows.append({"image": s.image_id, "uci": cache[fen]["uci"],
                     "hit": arrow_hit(H_det, geometry.plane_to_image_homography(s.corners), cache[fen]["uci"]),
                     "corner_ok": bool(run["corner_ok"][i])})
    secs = [cache[f]["seconds"] for f in {fens[s.image_id] for s in samples} if cache.get(f, {}).get("uci")]
    return {"hit_rate": float(np.mean([r["hit"] for r in rows])) if rows else None, "n_valid": len(rows),
            "n_hit": sum(r["hit"] for r in rows), "median_engine_s": float(np.median(secs)) if secs else None,
            "per_image": rows}


def evaluate(test_sets: dict, models: dict, detect, engine, cfg: dict, fens: dict, unseen: dict, cache: dict,
             log_every: int = 25) -> tuple[dict, dict]:
    """test_sets {name: samples}; unseen {subset name: (parent set, bool mask)}; fens {image_id: FEN} for arrow sets
    (sets whose samples all have a FEN). -> (metrics, runs). metrics[test_set][model][setting] = {square, board};
    plus metrics["detection"|"orientation"][test_set], metrics["arrow"][test_set], metrics["unseen_info"]."""
    metrics, runs = {"detection": {}, "orientation": {}, "arrow": {}, "unseen_info": {}}, {}
    for name, samples in test_sets.items():
        print(f"{name}: {len(samples)} photos", flush=True)
        runs[name] = run_set(samples, models, detect, cfg, log_every)
        metrics[name], metrics["detection"][name], metrics["orientation"][name] = cells(runs[name])
        if samples and all(s.image_id in fens for s in samples):
            metrics["arrow"][name] = arrows(samples, runs[name], fens, engine, cache)
    for sub, (parent, mask) in unseen.items():
        metrics[sub], metrics["detection"][sub], metrics["orientation"][sub] = cells(runs[parent], mask)
        metrics["unseen_info"][sub] = {"parent": parent, "n": int(np.sum(mask)), "dropped": int(np.sum(~np.asarray(mask)))}
    return metrics, runs


def unseen_mask(test, seen) -> np.ndarray:
    """True for test samples whose piece placement occurs in none of the `seen` samples."""
    placements = {s.labels.tobytes() for s in seen}
    return np.array([s.labels.tobytes() not in placements for s in test], bool)


def own_fens(own_root: Path, games) -> dict[str, str]:
    return {f"{g}/{e['file']}": e["fen"] for g in games
            for e in json.loads((own_root / "raw" / g / "labels.json").read_text(encoding="utf-8")) if not e.get("skip")}


def scan_times(samples, clf, cfg: dict) -> list[float]:
    """recognize() total seconds (detection + patches + classifier + orientation guess) per photo."""
    from chess_solver.recognize import recognize

    out = []
    for s in samples:
        image = load_image(s.image_path)
        t = time.perf_counter()
        recognize(image, clf, cfg)
        out.append(time.perf_counter() - t)
    return out


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results/final"))
    args = ap.parse_args()
    out = REPO_ROOT / args.out
    own_root = REPO_ROOT / cfg["paths"]["own_set"]
    test_games = cfg["own_set"]["test_games"]
    for g in test_games:  # freeze check before anything is loaded
        if game_hashes(own_root / "raw" / g) != FROZEN[g]:
            raise SystemExit(f"ABORT: {g} hashes differ from the frozen values in docs/decisions.md")
    print("freeze check: g06-g08 hashes match")

    import torch

    from chess_solver.cnn import CnnClassifier
    from chess_solver.datasets import load_chessred2k, load_own_set
    from chess_solver.detect_board import detect_board
    from chess_solver.engine import get_best_move
    from chess_solver.hog_svm import HogSvmClassifier

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mdir = REPO_ROOT / cfg["paths"]["models"]
    models = {n: CnnClassifier.load(mdir / f, device) if t == "cnn" else HogSvmClassifier.load(mdir / f)
              for n, (t, f) in MODELS.items()}
    own = load_own_set(own_root)
    if sorted({s.game_id for s in own["test"]}) != sorted(test_games):
        raise SystemExit("ABORT: own test split differs from config own_set.test_games")
    mask = unseen_mask(own["test"], own["finetune"] + own["val"])
    if mask.sum() < 50:
        raise SystemExit(f"STOP: only {mask.sum()} unseen own-test photos (< 50): ask Ken")
    test_sets = {"chessred2k_test": load_chessred2k(REPO_ROOT / cfg["paths"]["chessred"])["test"], "own_test": own["test"]}
    d = cfg["detection"]
    cache_path = out / "engine_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    print("timing: recognize() per own-test photo, cnn_finetuned on GPU and CPU", flush=True)
    timing = {"device": device}
    for dev in (["cuda"] if device == "cuda" else []) + ["cpu"]:
        ts = scan_times(own["test"], CnnClassifier.load(mdir / MODELS["cnn_finetuned"][1], dev), cfg)
        timing[f"median_scan_s_{dev}"] = float(np.median(ts))

    t0 = time.perf_counter()
    metrics, runs = evaluate(test_sets, models, lambda im: detect_board(im, d["max_side"], d["min_confidence"]).corners_tlbr,
                             lambda fen: get_best_move(fen, cfg["engine"]), cfg, own_fens(own_root, test_games),
                             {"own_test_unseen": ("own_test", mask)}, cache)
    out.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=1), encoding="utf-8")

    timing["median_engine_s"] = metrics["arrow"]["own_test"]["median_engine_s"]
    metrics["timing"] = timing
    metrics["models"] = {n: f"models/{f}" for n, (_, f) in MODELS.items()}
    metrics["freeze_check"] = "passed"
    metrics["runtime_min"] = round((time.perf_counter() - t0) / 60, 1)

    pdir = out / "predictions"
    pdir.mkdir(exist_ok=True)
    for ts, run in runs.items():
        for m, r in run["models"].items():
            np.savez_compressed(pdir / f"{ts}__{m}.npz", true=run["true"], image_ids=run["image_ids"],
                                corners_gt=run["corners_gt"], det_tlbr=run["det_tlbr"], k_true=run["k_true"],
                                corner_ok=run["corner_ok"], pred_gt=r["gt"], pred_aligned=r["aligned"],
                                pred_strict=r["strict"], proba_gt=r["proba_gt"], k_guess=r["k_guess"])
    np.save(pdir / "own_test_unseen_mask.npy", mask)
    save_metrics(metrics, args.out.name, cfg)  # -> results/<name>/metrics.json

    print(f"\n{'test set':<17}{'model':<19}{'setting':<18}{'sq acc':>8}{'macro-F1':>10}{'complete':>10}")
    for ts in ("chessred2k_test", "own_test", "own_test_unseen"):
        for m in MODELS:
            for s in SETTINGS:
                c = metrics[ts][m][s]
                print(f"{ts:<17}{m:<19}{s:<18}{c['square']['per_square_acc']:>8.4f}{c['square']['macro_f1']:>10.4f}"
                      f"{c['board']['complete_board_acc']:>10.3f}")
    for ts, det in metrics["detection"].items():
        print(f"detection {ts}: success {det['success_rate']:.3f} detected {det['detected_rate']:.3f} "
              f"wrong accepted {det['n_wrong_board_accepted']} median err {det['median_err_norm']:.4f} diag | "
              f"orientation (cnn_finetuned) {metrics['orientation'][ts]['cnn_finetuned']['acc']}")
    a = metrics["arrow"]["own_test"]
    print(f"arrow own_test: {a['n_hit']}/{a['n_valid']} = {a['hit_rate']:.3f} | "
          f"unseen own test {mask.sum()} photos ({(~mask).sum()} dropped) | timing {timing}")


if __name__ == "__main__":
    main()
