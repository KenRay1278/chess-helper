"""Classical chessboard detection: Canny + Hough lines -> 9x9 lattice fit -> 4 playing-area corners.

Input: RGB uint8 image (H, W, 3). Output corners are `corners_tlbr` (4, 2) float32 TL, TR, BR, BL in full-resolution
pixels (CLAUDE.md conventions). Work happens on a copy downscaled to `max_side`.

Pipeline: gray + CLAHE + blur -> Canny -> HoughLines -> non-max suppression -> pairs of neighbouring near-parallel
lines -> RANSAC: two pairs (one per direction) define one lattice cell, i.e. a homography lattice -> image; score =
distinct lattice points hit by line intersections -> refit on inliers -> pick the 8x8 window with the most support
by light/dark checker contrast plus line support -> corners.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from chess_solver import geometry


@dataclass(eq=False)
class Detection:
    corners_tlbr: np.ndarray | None  # (4, 2) TL, TR, BR, BL full-res px, or None
    confidence: float  # fraction of the 81 lattice points supported by line intersections
    debug: dict[str, np.ndarray] = field(default_factory=dict)


# Tuned on ChessReD2K val (see docs/phases/P5-board-detection.md Results).
P = dict(
    clahe_clip=2.0, blur=5, canny_lo=40, canny_hi=120, hough_thresh=60, max_lines=80,
    nms_rho=6.0, nms_theta=np.deg2rad(2.0),
    pair_max_dtheta=np.deg2rad(12.0), pair_min_gap=8.0, pair_max_gap=160.0, pair_neighbours=2,
    family_min_angle=np.deg2rad(25.0), max_hyp=4000, max_refine=40, n_candidates=4, full_contrast=60.0, tol=0.12, lattice_range=12, refine_iters=3,
    support_weight=0.5, image_margin=0.02, line_bands=(0.3, 0.2, 0.12), grad_cos=0.8, line_min_px=15, min_contrast=20.0, min_line_contrast=0.15,
)


def _hough_lines(edges: np.ndarray) -> np.ndarray:
    """Edges -> (N, 2) [rho, theta] after NMS, strongest first, theta in [0, pi)."""
    raw = cv2.HoughLines(edges, 1, np.pi / 360, P["hough_thresh"])
    if raw is None:
        return np.zeros((0, 2), np.float64)
    kept: list[tuple[float, float]] = []
    for rho, th in raw[:, 0].astype(np.float64):  # OpenCV returns lines in decreasing vote order
        dup = False
        for r2, t2 in kept:
            d = abs(th - t2)
            if (d < P["nms_theta"] and abs(rho - r2) < P["nms_rho"]) or \
               (np.pi - d < P["nms_theta"] and abs(rho + r2) < P["nms_rho"]):  # wrap at theta = 0 / pi
                dup = True
                break
        if not dup:
            kept.append((rho, th))
            if len(kept) >= P["max_lines"]:
                break
    return np.array(kept, np.float64).reshape(-1, 2)


def _homog(lines: np.ndarray) -> np.ndarray:
    """[rho, theta] (N, 2) -> homogeneous lines (N, 3): x cos + y sin - rho = 0."""
    return np.stack([np.cos(lines[:, 1]), np.sin(lines[:, 1]), -lines[:, 0]], axis=1)


def _angle_diff(t1, t2):
    d = np.abs(np.asarray(t1) - np.asarray(t2)) % np.pi
    return np.minimum(d, np.pi - d)


def _intersections(L: np.ndarray, theta: np.ndarray, w: int, h: int) -> np.ndarray:
    """All pairwise intersections of lines at least family_min_angle apart, inside the (padded) image -> (M, 2)."""
    i, j = np.triu_indices(len(L), 1)
    keep = _angle_diff(theta[i], theta[j]) > P["family_min_angle"]
    p = np.cross(L[i[keep]], L[j[keep]])
    ok = np.abs(p[:, 2]) > 1e-9
    pts = p[ok, :2] / p[ok, 2:3]
    pad = 0.1 * max(w, h)
    inside = (pts[:, 0] > -pad) & (pts[:, 0] < w + pad) & (pts[:, 1] > -pad) & (pts[:, 1] < h + pad)
    return pts[inside]


def _neighbour_pairs(lines: np.ndarray, centre: np.ndarray) -> list[tuple[int, int]]:
    """Pairs of near-parallel lines that could be neighbouring grid lines (gap measured at the image centre)."""
    th = lines[:, 1]
    off = centre[0] * np.cos(th) + centre[1] * np.sin(th) - lines[:, 0]  # signed distance of centre to each line
    pairs = set()
    for a in range(len(lines)):
        near = np.where(_angle_diff(th, th[a]) < P["pair_max_dtheta"])[0]
        near = near[near != a]
        if not len(near):
            continue
        # lines with theta on opposite sides of the 0/pi wrap have flipped normals
        same = np.abs(th[near] - th[a]) < np.pi / 2
        gap = np.where(same, off[near] - off[a], -off[near] - off[a])
        for sign in (1, -1):
            cand = near[(sign * gap > P["pair_min_gap"]) & (sign * gap < P["pair_max_gap"])]
            g = np.abs(gap[np.isin(near, cand)])
            for b in cand[np.argsort(g)][:P["pair_neighbours"]]:
                pairs.add((min(a, int(b)), max(a, int(b))))
    return sorted(pairs)


UNIT = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])


def _to_lattice(Hinv: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float64), Hinv).reshape(-1, 2)


def _support(H: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lattice homography H (lattice -> image) -> (integer lattice points hit (K, 2), image point per hit (K, 2),
    index of that point in pts (K,))."""
    none = np.zeros((0, 2), int), np.zeros((0, 2)), np.zeros(0, int)
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return none
    uv = _to_lattice(Hinv, pts)
    r = np.round(uv)
    ok = (np.abs(uv - r).max(axis=1) < P["tol"]) & (np.abs(r).max(axis=1) <= P["lattice_range"])
    if not ok.any():
        return none
    idx = np.nonzero(ok)[0]
    r, uv_ok, p_ok = r[ok].astype(int), uv[ok], pts[ok]
    # one image point per lattice point: the closest one
    order = np.argsort(np.abs(uv_ok - r).max(axis=1))
    _, first = np.unique(r[order], axis=0, return_index=True)
    sel = order[first]
    return r[sel], p_ok[sel], idx[sel]


def _window_count(lat: np.ndarray) -> int:
    """Most distinct lattice points inside any 9x9 block of lattice points (a board has 81)."""
    if not len(lat):
        return 0
    r = P["lattice_range"]
    grid = np.zeros((2 * r + 1 + 8, 2 * r + 1 + 8), np.int32)
    grid[lat[:, 1] + r, lat[:, 0] + r] = 1
    c = np.pad(grid.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return int((c[9:, 9:] - c[:-9, 9:] - c[9:, :-9] + c[:-9, :-9]).max())


def _lattice_candidates(lines: np.ndarray, pts: np.ndarray, centre: np.ndarray) -> list[np.ndarray]:
    """Up to n_candidates distinct lattices (H: lattice -> image), best-supported first. Several are kept because
    another regular pattern (a checkered carpet, floor tiles) can collect as many line intersections as the board;
    the window step then decides by checker contrast and by whether an 8x8 window fits in the photo."""
    L = _homog(lines)
    pairs = _neighbour_pairs(lines, centre)
    hyps = [(p, q) for a, p in enumerate(pairs) for q in pairs[a + 1:]
            if _angle_diff(lines[p[0], 1], lines[q[0], 1]) > P["family_min_angle"]]
    # strongest lines first (HoughLines returns them by votes): board grid lines are long and high-contrast
    hyps = sorted(hyps, key=lambda h: max(h[0][1], h[1][1]))[:P["max_hyp"]]
    scored = []
    for (a1, a2), (b1, b2) in hyps:
        quad = np.cross(L[[a1, a2, a2, a1]], L[[b1, b1, b2, b2]])
        if np.any(np.abs(quad[:, 2]) < 1e-9):
            continue
        quad = (quad[:, :2] / quad[:, 2:3]).astype(np.float32)
        if not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
            continue
        H = cv2.getPerspectiveTransform(UNIT, quad)
        n = _window_count(_support(H, pts)[0])  # random hits spread over a fine fake lattice do not add up
        if n >= 9:
            scored.append((n, H))
    scored.sort(key=lambda t: -t[0])
    kept: list[tuple[np.ndarray, set]] = []
    for n, H in scored[:P["max_refine"]]:
        for _ in range(P["refine_iters"]):
            lat, img, _ = _support(H, pts)
            if len(lat) < 8:
                break
            H2, _ = cv2.findHomography(lat.astype(np.float64), img, 0)
            if H2 is None:
                break
            H = H2
        hit = set(_support(H, pts)[2].tolist())
        if len(hit) < 8 or any(len(hit & k) > 0.5 * min(len(hit), len(k)) for _, k in kept):
            continue  # the same lattice as one already kept
        kept.append((H, hit))
        if len(kept) >= P["n_candidates"]:
            break
    return [H for H, _ in kept]


def _cell_means(gray: np.ndarray, H: np.ndarray, u0: int, v0: int, n: int, px: int = 12) -> np.ndarray:
    """Mean gray level of lattice cells [u0, u0+n) x [v0, v0+n) -> (n, n) indexed [v - v0, u - u0]."""
    S = np.array([[1 / px, 0, u0], [0, 1 / px, v0], [0, 0, 1]])  # canvas px -> lattice
    warp = cv2.warpPerspective(gray, H @ S, (n * px, n * px), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_AREA,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    inner = warp.reshape(n, px, n, px)[:, 2:-2, :, 2:-2]  # skip cell borders (lines, small fit errors)
    return inner.mean(axis=(1, 3))


def _choose_window(H: np.ndarray, pts: np.ndarray, gray: np.ndarray):
    """Pick the 8x8 window (u0, v0) of the lattice with all four corners inside the image, scored by checker
    contrast (mean light cells - mean dark cells, normalised by the best window) plus a smaller line-support term.
    A margin row next to the board is uniform, so it adds ~0 contrast; a board row adds full contrast.
    Returns (u0, v0, support count, contrast in gray levels, weakest row/column contrast as a share) or None."""
    lat = _support(H, pts)[0]
    if not len(lat):
        return None
    h, w = gray.shape
    m = P["image_margin"] * max(h, w)
    lo, hi = lat.min(axis=0), lat.max(axis=0)
    span_lo, n = lo - 8, int(max(hi - lo).max() + 17)
    cells = _cell_means(gray, H, int(span_lo[0]), int(span_lo[1]), n)
    pts_set = {tuple(p) for p in lat}
    sign = np.where((np.add.outer(np.arange(8), np.arange(8)) % 2) == 0, 1.0, -1.0) / 32  # light - dark means
    cands = []
    for u0 in range(int(lo[0]) - 8, int(hi[0]) + 1):
        for v0 in range(int(lo[1]) - 8, int(hi[1]) + 1):
            corners = _window_corners(H, u0, v0)
            if (corners < -m).any() or (corners[:, 0] > w + m).any() or (corners[:, 1] > h + m).any():
                continue
            sup = sum((u, v) in pts_set for u in range(u0, u0 + 9) for v in range(v0, v0 + 9))
            c = cells[v0 - int(span_lo[1]):v0 - int(span_lo[1]) + 8, u0 - int(span_lo[0]):u0 - int(span_lo[0]) + 8]
            sc = sign * c
            total = float(sc.sum())
            # per-row and per-column contrast as a share of the whole window's (sign-aligned): ~1 on a board row,
            # ~0 on a margin row or on paper/background outside the board
            lines = np.concatenate([sc.sum(axis=0), sc.sum(axis=1)]) * 8 / (total if abs(total) > 1e-6 else 1e-6)
            cands.append((u0, v0, sup, abs(total), float(lines.min())))
    if not cands:
        return None
    top = max(c[3] for c in cands) or 1.0
    return max(cands, key=lambda c: c[3] / top + P["support_weight"] * c[2] / 81)


def _window_corners(H: np.ndarray, u0: int, v0: int) -> np.ndarray:
    return cv2.perspectiveTransform(
        np.float64([[[u0, v0]], [[u0 + 8, v0]], [[u0 + 8, v0 + 8]], [[u0, v0 + 8]]]), H).reshape(4, 2)


def _refine_lines(edges: np.ndarray, gray: np.ndarray, H: np.ndarray, u0: int, v0: int) -> np.ndarray:
    """Refine the window's 9 + 9 grid lines on the edge map and refit H from their 81 intersections, a few rounds
    with a narrowing band. Each line is fitted (Huber) to Canny pixels within `band` lattice units of the predicted
    line whose gradient is roughly perpendicular to it, so piece outlines barely count. A line with too few pixels
    (hidden by pieces) keeps its predicted position. Returns the refined H (lattice -> image)."""
    ys, xs = np.nonzero(edges)
    if len(xs) < 50:
        return H
    e = np.stack([xs, ys], 1).astype(np.float64)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)[ys, xs]
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)[ys, xs]
    gn = np.hypot(gx, gy) + 1e-9
    g = np.stack([gx / gn, gy / gn], 1)
    for band in P["line_bands"]:
        try:
            luv = _to_lattice(np.linalg.inv(H), e)
        except np.linalg.LinAlgError:
            return H
        fitted = {}
        for axis in (0, 1):  # axis 0: lines u = const, axis 1: lines v = const
            other = 1 - axis
            for i in range(9):
                c = (u0, v0)[axis] + i
                lo, hi = (u0, v0)[other] - 0.2, (u0, v0)[other] + 8.2
                a = np.zeros((2, 2))
                a[:, axis] = c
                a[:, other] = (lo, hi)
                ends = cv2.perspectiveTransform(a.reshape(-1, 1, 2), H).reshape(2, 2)
                d = ends[1] - ends[0]
                normal = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
                sel = (np.abs(luv[:, axis] - c) < band) & (luv[:, other] > lo) & (luv[:, other] < hi) & \
                      (np.abs(g @ normal) > P["grad_cos"])
                if sel.sum() >= P["line_min_px"]:
                    vx, vy, x0, y0 = cv2.fitLine(e[sel].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
                    fitted[(axis, i)] = np.cross([x0, y0, 1.0], [x0 + vx, y0 + vy, 1.0])
        src, dst = [], []
        for i in range(9):
            for j in range(9):
                lu, lv = fitted.get((0, i)), fitted.get((1, j))
                if lu is None or lv is None:
                    continue
                x = np.cross(lu, lv)
                if abs(x[2]) > 1e-9:
                    src.append((u0 + i, v0 + j))
                    dst.append(x[:2] / x[2])
        if len(src) < 12:
            break
        src, dst = np.float64(src), np.float64(dst)
        cell = np.median(np.linalg.norm(np.diff(cv2.perspectiveTransform(
            src[:2].reshape(-1, 1, 2), H).reshape(-1, 2), axis=0), axis=1)) if len(src) > 1 else 10.0
        H2, mask = cv2.findHomography(src, dst, cv2.RANSAC, max(1.0, 0.1 * float(cell)))
        if H2 is None:
            break
        H = H2
    return H


def detect_board(image: np.ndarray, max_side: int = 1000, min_confidence: float = 0.5,
                 debug: bool = False) -> Detection:
    """RGB image -> Detection of the 8x8 playing area. corners_tlbr is None when confidence < min_confidence or no
    lattice fits inside the image. Never raises on a valid (H, W, 3) uint8 image."""
    h0, w0 = image.shape[:2]
    scale = min(1.0, max_side / max(h0, w0))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    h, w = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(P["clahe_clip"], (8, 8)).apply(gray)
    gray = cv2.GaussianBlur(gray, (P["blur"], P["blur"]), 0)
    edges = cv2.Canny(gray, P["canny_lo"], P["canny_hi"])
    lines = _hough_lines(edges)
    dbg: dict[str, np.ndarray] = {}
    if debug:
        dbg["edges"] = edges
        vis = small.copy()
        for rho, th in lines:
            c, s = np.cos(th), np.sin(th)
            p0 = np.array([c * rho, s * rho])
            d = 2 * max(h, w) * np.array([-s, c])
            cv2.line(vis, tuple((p0 + d).astype(int)), tuple((p0 - d).astype(int)), (255, 0, 0), 1)
        dbg["lines"] = vis
    fail = Detection(None, 0.0, dbg)
    if len(lines) < 4:
        return fail
    pts = _intersections(_homog(lines), lines[:, 1], w, h)
    best = None  # (valid, quality, H, window)
    for H in _lattice_candidates(lines, pts, np.array([w / 2, h / 2])):
        win = _choose_window(H, pts, gray)
        if win is None:
            continue
        _, _, sup, contrast, min_line = win
        # a real board shows a light/dark checker in every row and column; a lattice at the wrong pitch (e.g. half
        # a square) or a window hanging off the board over paper/background does not
        valid = contrast >= P["min_contrast"] and min_line >= P["min_line_contrast"]
        quality = sup / 81 * min(1.0, contrast / P["full_contrast"])
        if best is None or (valid, quality) > (best[0], best[1]):
            best = (valid, quality, H, win)
    if best is None:
        return fail
    valid, _, H, (u0, v0, sup, contrast, min_line) = best
    H = _refine_lines(edges, gray, H, u0, v0)
    lat = _support(H, pts)[0]  # recount on the refined lattice: intersections now sit closer to the grid points
    inwin = (lat[:, 0] >= u0) & (lat[:, 0] <= u0 + 8) & (lat[:, 1] >= v0) & (lat[:, 1] <= v0 + 8)
    conf = max(sup, int(inwin.sum())) / 81
    corners = geometry.order_corners((_window_corners(H, u0, v0) / scale).astype(np.float32))
    if debug:
        vis = dbg["lines"].copy()
        cv2.polylines(vis, [(corners * scale).round().astype(np.int32)], True, (0, 255, 0), 2)
        dbg["result"] = vis
    if not valid or conf < min_confidence or not geometry.is_valid_quad(corners):
        return Detection(None, conf, dbg)
    return Detection(corners, conf, dbg)
