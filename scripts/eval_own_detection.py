"""P5 board detector on own-set photos (report only; P6). Refuses the own test games (config own_set.test_games).

For each photo of the given games: detect_board with the config detection settings; where Ken's corners exist,
corner_metrics against them (orientation-free, same success rule as P5). Writes results/<experiment>/metrics.json and
sheet_<game>.jpg contact sheets (red = labelled corners, green = detection; built from own photos: do not commit).

Usage: python scripts/eval_own_detection.py [--games g01 g02 g03 g04 g05] [--experiment p6_own_detection_check]
"""
import argparse
import json
import time

import cv2
import numpy as np

from chess_solver import geometry
from chess_solver.config import REPO_ROOT, load_config
from chess_solver.detect_board import detect_board
from chess_solver.imageio import load_image
from chess_solver.metrics import corner_metrics, save_metrics
from chess_solver.own_set import list_photos

THUMB, CELL, COLS = 320, 330, 6


def thumb(img: np.ndarray, truth: np.ndarray | None, det: np.ndarray | None, text: str) -> np.ndarray:
    s = THUMB / max(img.shape[:2])
    th = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    for quad, rgb in ((truth, (255, 0, 0)), (det, (0, 220, 0))):
        if quad is not None:
            cv2.polylines(th, [(quad * s).round().astype(np.int32)], True, rgb, 2, cv2.LINE_AA)
    cell = np.full((CELL, CELL, 3), 255, np.uint8)
    cell[:th.shape[0], :th.shape[1]] = th
    cv2.putText(cell, text, (4, CELL - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return cell


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", nargs="+", default=["g01", "g02", "g03", "g04", "g05"])
    ap.add_argument("--experiment", default="p6_own_detection_check")
    args = ap.parse_args()
    if bad := sorted(set(args.games) & set(cfg["own_set"]["test_games"])):
        ap.error(f"{bad} are own test games: used only in P7 (scripts/evaluate.py)")

    det_cfg = cfg["detection"]
    out = REPO_ROOT / cfg["paths"]["results"] / args.experiment
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for g in args.games:
        gdir = REPO_ROOT / cfg["paths"]["own_set"] / "raw" / g
        lab_path = gdir / "labels.json"
        labels = {e["file"]: e for e in json.loads(lab_path.read_text(encoding="utf-8"))} if lab_path.exists() else {}
        cells = []
        for path in list_photos(gdir):
            img = load_image(path)
            t = time.perf_counter()
            det = detect_board(img, det_cfg["max_side"], det_cfg["min_confidence"])
            dt = time.perf_counter() - t
            e = labels.get(path.name, {})
            truth = np.array(e["corners"], np.float32) if e.get("corners") else None
            row = {"game": g, "file": path.name, "detected": det.corners_tlbr is not None,
                   "confidence": round(det.confidence, 3), "seconds": round(dt, 2), "labelled": truth is not None,
                   "skip": bool(e.get("skip")), "corner_source": e.get("corner_source")}
            if truth is not None:
                cm = corner_metrics(geometry.order_corners(truth)[None], [det.corners_tlbr])
                row["success"] = cm["success_rate"] == 1.0
                row["err_norm"] = None if np.isnan(cm["median_err_norm"]) else round(float(cm["median_err_norm"]), 4)
            rows.append(row)
            verdict = ("NONE" if not row["detected"] else "ok" if row.get("success")
                       else "FAIL" if "success" in row else "?")
            cells.append(thumb(img, truth, det.corners_tlbr, f"{path.stem} c{det.confidence:.2f} {verdict}"))
            print(g, path.name, verdict, row.get("err_norm"), flush=True)
        cells += [np.full((CELL, CELL, 3), 255, np.uint8)] * (-len(cells) % COLS)
        sheet = np.vstack([np.hstack(cells[i:i + COLS]) for i in range(0, len(cells), COLS)])
        cv2.imwrite(str(out / f"sheet_{g}.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])

    # success is scored on labelled, non-skipped photos; prefill-confirmed corners would favour the detector
    scored = [r for r in rows if r["labelled"] and not r["skip"]]
    manual = [r for r in scored if r["corner_source"] != "prefill_confirmed"]
    per_game = {g: {"n": sum(r["game"] == g for r in rows),
                    "detected": sum(r["detected"] for r in rows if r["game"] == g),
                    "scored": sum(r["game"] == g for r in scored),
                    "success": sum(bool(r.get("success")) for r in scored if r["game"] == g)} for g in args.games}
    metrics = {"games": args.games, "n": len(rows), "detected_rate": float(np.mean([r["detected"] for r in rows])),
               "n_scored": len(scored),
               "success_rate_scored": float(np.mean([r["success"] for r in scored])) if scored else None,
               "n_scored_manual": len(manual),
               "success_rate_manual": float(np.mean([r["success"] for r in manual])) if manual else None,
               "per_game": per_game, "median_detect_s": float(np.median([r["seconds"] for r in rows])),
               "per_image": rows}
    save_metrics(metrics, args.experiment, cfg)
    sr = metrics["success_rate_scored"]
    print(f"[{args.experiment}] {len(rows)} photos, detected {metrics['detected_rate']:.3f}, "
          f"success {'-' if sr is None else f'{sr:.3f}'} on {len(scored)} labelled")


if __name__ == "__main__":
    main()
