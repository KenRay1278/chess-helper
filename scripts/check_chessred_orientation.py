"""Visual check of the ChessReD2K corner -> a1 mapping (P2 Task 2.2 Step 5).

Saves N train images (one per game, seeded) to results/debug/orientation_check/ with the board grid, the a1 marker,
and each occupied square's label letter at its centre (uppercase White in white, lowercase Black in black).
Look at them: letters must sit on the real pieces, and a1 must be a dark square at White's left.

Usage: python scripts/check_chessred_orientation.py [--n 12]
"""
import argparse
import random

import cv2
import numpy as np

from chess_solver import geometry as g
from chess_solver.config import REPO_ROOT, load_config
from chess_solver.datasets import load_chessred2k
from chess_solver.imageio import load_image
from chess_solver.overlay import draw_board_outline
from chess_solver.position import CLASSES

MAX_SIDE = 1200


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=12)
    args = ap.parse_args()
    cfg = load_config()
    train = load_chessred2k(REPO_ROOT / cfg["paths"]["chessred"])["train"]
    rng = random.Random(cfg["seed"])
    by_game: dict[str, list] = {}
    for s in train:
        by_game.setdefault(s.game_id, []).append(s)
    games = rng.sample(sorted(by_game), min(args.n, len(by_game)))
    picks = [rng.choice(by_game[gid]) for gid in games]
    picks += rng.sample([s for s in train if s not in picks], args.n - len(picks))  # if fewer games than n

    out_dir = REPO_ROOT / cfg["paths"]["results"] / "debug" / "orientation_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in picks:
        img = load_image(s.image_path)
        f = MAX_SIDE / max(img.shape[:2])
        img = cv2.resize(img, (round(img.shape[1] * f), round(img.shape[0] * f)), interpolation=cv2.INTER_AREA)
        corners = s.corners * f
        out = draw_board_outline(img, corners)
        H = g.plane_to_image_homography(corners)
        for sq in np.flatnonzero(s.labels):
            letter = CLASSES[s.labels[sq]]
            x, y = g.square_center(H, int(sq)).round().astype(int)
            fill, edge = ((255, 255, 255), (0, 0, 0)) if letter.isupper() else ((0, 0, 0), (255, 255, 255))
            org = (x - 9, y + 9)
            cv2.putText(out, letter, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, edge, 5, cv2.LINE_AA)
            cv2.putText(out, letter, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, fill, 2, cv2.LINE_AA)
        cv2.putText(out, f"game {s.game_id} image {s.image_id}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 0), 2, cv2.LINE_AA)
        path = out_dir / f"G{int(s.game_id):03d}_id{s.image_id}.png"
        cv2.imwrite(str(path), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    print(f"orientation check: {len(picks)} images from {len(games)} games -> {out_dir}")


if __name__ == "__main__":
    main()
