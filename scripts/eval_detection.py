"""Board detection on ChessReD2K val (P5 Task 5.2): corner metrics + recognition with detected corners.

For each image: detect_board -> corner_metrics vs the annotated corners. Recognition uses the detected corners with the
orientation aligned to ground truth (the cyclic shift closest to the annotated a1, h1, h8, a8), so this measures
detection, not the orientation guess. Failed detections count as wrong on every square (prediction -1). The
orientation guess (P5 Task 5.3) is scored separately on boards whose detection succeeded.

Writes results/<experiment>/metrics.json and gallery/ (failures and successes: red = annotation, green = detection).

Usage: python scripts/eval_detection.py --split val --experiment p5_detection_val [--gallery 30] [--limit 60]
"""
import argparse
import time

import cv2
import numpy as np

from chess_solver import geometry
from chess_solver.config import REPO_ROOT, load_config
from chess_solver.datasets import load_chessred2k
from chess_solver.detect_board import detect_board
from chess_solver.imageio import load_image
from chess_solver.metrics import board_metrics, corner_metrics, save_metrics, square_metrics
from chess_solver.patches import extract_patches
from chess_solver.recognize import load_classifier


def aligned_corners(det_tlbr: np.ndarray, true_corners: np.ndarray) -> tuple[np.ndarray, int]:
    """Detected TL, TR, BR, BL -> (oriented a1, h1, h8, a8 closest to the annotation, that k)."""
    k = min(range(4), key=lambda k: np.linalg.norm(geometry.orient_corners(det_tlbr, k) - true_corners, axis=1).mean())
    return geometry.orient_corners(det_tlbr, k), k


def gallery_image(image: np.ndarray, true_corners: np.ndarray, det_tlbr: np.ndarray | None, text: str) -> np.ndarray:
    s = 700 / max(image.shape[:2])
    out = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.polylines(out, [(true_corners * s).round().astype(np.int32)], True, (255, 0, 0), 2, cv2.LINE_AA)
    if det_tlbr is not None:
        cv2.polylines(out, [(det_tlbr * s).round().astype(np.int32)], True, (0, 220, 0), 2, cv2.LINE_AA)
    cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["val"], default="val", help="test is evaluated only in P7 (scripts/evaluate.py)")
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--gallery", type=int, default=0, help="save up to N failures and N successes")
    ap.add_argument("--limit", type=int, default=None, help="seeded subset of N images, for quick iterations")
    ap.add_argument("--classifier", default="cnn")
    args = ap.parse_args()

    samples = load_chessred2k(REPO_ROOT / cfg["paths"]["chessred"])[args.split]
    if args.limit:
        idx = np.sort(np.random.default_rng(cfg["seed"]).permutation(len(samples))[:args.limit])
        samples = [samples[i] for i in idx]
    clf = load_classifier(cfg, args.classifier)
    det_cfg, p = cfg["detection"], cfg["patches"]
    from chess_solver.orientation import guess_orientation  # P5 Task 5.3

    preds, dets, times, rows, orient_ok = [], [], [], [], []
    gal_dir = REPO_ROOT / cfg["paths"]["results"] / args.experiment / "gallery"
    if args.gallery:
        gal_dir.mkdir(parents=True, exist_ok=True)
        for f in gal_dir.glob("*.jpg"):
            f.unlink()
    n_fail_saved = n_ok_saved = 0
    for i, s in enumerate(samples):
        image = load_image(s.image_path)
        t = time.perf_counter()
        det = detect_board(image, det_cfg["max_side"], det_cfg["min_confidence"])
        times.append(time.perf_counter() - t)
        dets.append(det.corners_tlbr)
        cm = corner_metrics(geometry.order_corners(s.corners)[None], [det.corners_tlbr])  # orientation-free
        ok = cm["success_rate"] == 1.0
        if det.corners_tlbr is None:
            preds.append(np.full(64, -1))
        else:
            corners, k_true = aligned_corners(det.corners_tlbr, s.corners)
            k0 = geometry.orient_corners(det.corners_tlbr, 0)
            proba = clf.predict_proba(extract_patches(image, k0, p["width"], p["height"], p["height_factor"]))
            labels_k0 = proba.argmax(axis=1)
            preds.append(geometry.rotate_labels(labels_k0, k_true))
            if ok:
                orient_ok.append(guess_orientation(labels_k0)[0] == k_true)
        rows.append({"image": s.image_path.name, "confidence": round(det.confidence, 3), "success": ok,
                     "err_norm": None if np.isnan(cm["median_err_norm"]) else round(cm["median_err_norm"], 4),
                     "board_errors": int((preds[-1] != s.labels).sum()), "seconds": round(times[-1], 2)})
        failed = not ok
        if args.gallery and ((failed and n_fail_saved < args.gallery) or (not failed and n_ok_saved < args.gallery)):
            tag = "fail" if failed else "ok"
            err = rows[-1]["err_norm"]
            text = f"{s.image_path.stem} conf {det.confidence:.2f} err {'-' if err is None else f'{err:.3f}'}"
            cv2.imwrite(str(gal_dir / f"{tag}_{s.image_path.stem}.jpg"),
                        cv2.cvtColor(gallery_image(image, s.corners, det.corners_tlbr, text), cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 80])
            n_fail_saved += failed
            n_ok_saved += not failed
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(samples)} success so far {np.mean([r['success'] for r in rows]):.3f}", flush=True)

    true = np.stack([s.labels for s in samples])
    pred = np.stack(preds)
    corner = corner_metrics(np.stack([geometry.order_corners(s.corners) for s in samples]), dets)
    failed = np.array([d is None for d in dets])
    sq = square_metrics(true, pred)
    bd = board_metrics(true, np.where(pred < 0, 0, pred), failed=failed)
    metrics = {
        "split": args.split, "limit": args.limit, "classifier": args.classifier, "n": len(samples),
        "corner": corner, "detected_rate": float(1 - failed.mean()),
        "square": sq, "board": bd,
        "orientation_guess_acc": float(np.mean(orient_ok)) if orient_ok else None,
        "orientation_n": len(orient_ok),
        "median_detect_s": float(np.median(times)), "per_image": rows,
    }
    path = save_metrics(metrics, args.experiment, cfg)
    print(f"[{args.experiment}] success {corner['success_rate']:.3f} (detected {1 - failed.mean():.3f}) | "
          f"corner err {corner['mean_err_px']:.1f} px, median {corner['median_err_norm']:.4f} diag | "
          f"square acc {sq['per_square_acc']:.4f} complete-board {bd['complete_board_acc']:.4f} | "
          f"orientation {metrics['orientation_guess_acc']} | median detect {np.median(times):.2f} s -> {path}")


if __name__ == "__main__":
    main()
