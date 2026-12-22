# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""DPI estimation from a credit-card ISO/IEC 7810 ID-1 sized rectangle.

ID-1 dimensions: 85.60 mm × 53.98 mm (3.370 in × 2.125 in). Aspect ratio
≈ 1.586:1. Same physical size for every standard credit / debit / ID
card, so users almost always have one available.

Detection runs several segmentation strategies in parallel (Otsu light,
Otsu dark, Canny + close, adaptive threshold) and merges the candidates.
This handles low-contrast scenes (white card on grey table) and busy
textures equally — single-pipeline detectors fail when the texture
overwhelms Canny.

Each candidate contour becomes the quadrilateral that ENCLOSES its convex
hull (`cv2.approxPolyN`): its corners are the sharp corners of the card's
rounded ones, not points cut inside them on the arc. Candidates are ranked
by SHAPE (aspect match × how well the quad explains the hull), never by
size: a book page or an A4 sheet in view is bigger than the card and, with
a loose aspect window, used to win. Apple Vision's rectangles (macOS) go
through the same filter and the same ranking, as extra candidates.
"""
from __future__ import annotations

import cv2
import numpy as np

ID1_LONG_MM = 85.60
ID1_SHORT_MM = 53.98
ID1_ASPECT = ID1_LONG_MM / ID1_SHORT_MM  # ≈ 1.586

# Aspect tolerance (relative). ±12 % keeps a card tilted ~20° but drops A4
# (1.414 = −10.8 %, still inside, ranked low), Letter (1.29), 16:9 (1.78).
ASPECT_TOLERANCE = 0.12
# Opposite sides of a card seen roughly square-on are nearly equal; above
# this ratio the quad is a trapezoid of something else (or a hopeless tilt).
MAX_SIDE_RATIO = 1.25
# Enclosing-quad checks: quad area / hull area (an ID-1 card with its
# rounded corners gives ≈ 1.002; a blob with a notch or a bulge does not),
# and contour area / hull area (solidity) — low enough to tolerate a glare
# spot or a finger notch eating into the contour.
QUAD_HULL_RATIO = (0.97, 1.06)
MIN_SOLIDITY = 0.75
# Plausible card area range vs frame area.
MIN_AREA_FRAC = 0.003
MAX_AREA_FRAC = 0.6
# Rounded-corner signature: mean distance from each enclosing-quad corner
# to the contour, over the short side. An ID-1 card (r = 3.18 mm) gives
# r(√2 − 1)/53.98 ≈ 0.024; a page or a sheet with sharp corners ≈ 0.007.
MIN_CORNER_GAP = 0.015
# Contours examined per mask (the largest ones in the area range; nested
# contours count, hence more than the outer ones alone would need).
MAX_CONTOURS = 40
# Candidate search runs on a frame downscaled to this width (the masks'
# kernels are tuned for it, and it keeps the live tick at ~20 ms on 1080p).
# The quads are scaled back to full-resolution coordinates.
WORK_W = 1280
# Polygon-approx epsilon sweep (fraction of the perimeter) — the fallback
# when OpenCV < 4.11 has no `approxPolyN`. Its quad is inscribed in the
# hull, not enclosing it, so it covers less: lower quad/hull floor.
EPS_SWEEP = (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06)
QUAD_HULL_MIN_INSCRIBED = 0.90
# Apple Vision aspect window (min_side / max_side): ID-1 is 0.631.
VISION_ASPECT_HALF_WIDTH = 0.08


def _order_quad(pts: np.ndarray) -> np.ndarray:
    """Return quad corners ordered tl, tr, br, bl.

    Sorted by angle around the centroid (clockwise on screen), starting from
    the corner with the smallest x + y. The older min/max of x+y and y−x
    picked the same corner twice for a card turned by exactly 45°, where
    two corners tie on each key."""
    pts = pts.reshape(-1, 2).astype(np.float32)
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def _candidate_masks(bgr: np.ndarray, gray: np.ndarray) -> list[np.ndarray]:
    """Build several binary masks; each is a plausible foreground guess."""
    masks: list[np.ndarray] = []
    # Smooth without losing card edges.
    smooth = cv2.bilateralFilter(gray, 7, 50, 50)

    # 1. Otsu, card brighter than bg.
    _, otsu = cv2.threshold(smooth, 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(otsu)
    # 2. Otsu inverted, card darker than bg.
    masks.append(cv2.bitwise_not(otsu))

    # 3. Canny with median-based auto thresholds, dilated to close gaps.
    med = float(np.median(smooth))
    lo = int(max(0, 0.66 * med))
    hi = int(min(255, 1.33 * med))
    edges = cv2.Canny(smooth, lo, hi)
    edges = cv2.dilate(
        edges,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=2,
    )
    masks.append(edges)

    # 4. Adaptive threshold (block size scaled to frame), then close to
    # merge texture speckle into card blob.
    h, w = gray.shape[:2]
    block = max(31, (min(h, w) // 16) | 1)  # odd
    adp = cv2.adaptiveThreshold(
        smooth, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY,
        block, -10,
    )
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    adp_closed = cv2.morphologyEx(adp, cv2.MORPH_CLOSE, k, iterations=2)
    masks.append(adp_closed)

    # 5. Otsu on chroma (Lab distance from grey). A coloured card on a
    # neutral page or desk stands out, and the page's black text — which
    # merges with the card in every grey-level mask — is not in it at all.
    # Skipped on a frame with no colour to speak of.
    if bgr.ndim == 3:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.int16)
        chroma = np.clip(np.abs(lab[..., 1] - 128) + np.abs(lab[..., 2] - 128),
                         0, 255).astype(np.uint8)
        chroma = cv2.GaussianBlur(chroma, (5, 5), 0)
        if int(chroma.max()) - int(chroma.min()) > 20:
            _, cm = cv2.threshold(chroma, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            masks.append(cm)
    return masks


def _quad_from_hull(hull: np.ndarray) -> np.ndarray | None:
    """The quadrilateral enclosing a convex hull, or None.

    `approxPolyN` (OpenCV ≥ 4.11) grows the hull's corners outward, so on a
    rounded card it lands on the sharp corners the card would have. Older
    OpenCV: sweep approxPolyDP's epsilon on the hull instead — vertices then
    sit on the hull, cut a little inside each rounded corner."""
    if len(hull) < 4:
        return None
    if hasattr(cv2, "approxPolyN"):
        q = cv2.approxPolyN(hull, 4, epsilon_percentage=-1.0, ensure_convex=True)
        if q is not None and q.reshape(-1, 2).shape[0] == 4:
            return q.reshape(4, 2).astype(np.float32)
        return None
    peri = cv2.arcLength(hull, True)
    if peri <= 0:
        return None
    for eps in EPS_SWEEP:
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)
    return None


def _evaluate_quad(quad: np.ndarray) -> tuple[float, float, float] | None:
    """Return (long_px, short_px, aspect_err) if the quad is card-shaped:
    aspect within ASPECT_TOLERANCE of ID-1 and opposite sides within
    MAX_SIDE_RATIO of each other. Otherwise None."""
    ordered = _order_quad(quad)
    tl, tr, br, bl = ordered
    top = float(np.linalg.norm(tr - tl))
    bot = float(np.linalg.norm(br - bl))
    lft = float(np.linalg.norm(bl - tl))
    rgt = float(np.linalg.norm(br - tr))
    if min(top, bot, lft, rgt) <= 0:
        return None
    if max(top / bot, bot / top, lft / rgt, rgt / lft) > MAX_SIDE_RATIO:
        return None
    long_px = (top + bot) / 2.0
    short_px = (lft + rgt) / 2.0
    if long_px < short_px:
        long_px, short_px = short_px, long_px
    aspect_err = abs(long_px / short_px - ID1_ASPECT) / ID1_ASPECT
    if aspect_err > ASPECT_TOLERANCE:
        return None
    return long_px, short_px, aspect_err


def _shape_score(aspect_err: float, fit: float) -> float:
    """Rank by shape, not size: 1 for a perfect ID-1 aspect and a quad that
    explains its contour exactly, falling to 0 at the aspect tolerance.
    `fit` is quad/hull area for a contour, Vision's confidence for Vision."""
    return (1.0 - aspect_err / ASPECT_TOLERANCE) * min(fit, 1.0 / fit)


def _classical_candidates(bgr: np.ndarray) -> list[tuple[float, np.ndarray, float]]:
    """OpenCV mask sweep → [(score, ordered_quad, long_px)] in the frame's
    pixel coordinates."""
    W0 = bgr.shape[1]
    scale = min(1.0, WORK_W / W0)
    small = (cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
             if scale < 1.0 else bgr)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    img_area = float(gray.shape[0] * gray.shape[1])
    min_area = MIN_AREA_FRAC * img_area
    max_area = MAX_AREA_FRAC * img_area

    enclosing = hasattr(cv2, "approxPolyN")
    out: list[tuple[float, np.ndarray, float]] = []
    for mask in _candidate_masks(small, gray):
        # RETR_LIST, not RETR_EXTERNAL: a card lying ON a page sits inside
        # the page's outline in every mask, and only the outermost contours
        # used to be examined — the normal use never reached the ranking.
        contours, _ = cv2.findContours(
            mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE,
        )
        # Area-filter first, THEN keep the largest: a few huge blobs (the
        # page, the desk) must not use up the budget.
        contours = [c for c in contours
                    if min_area <= cv2.contourArea(c) <= max_area]
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:MAX_CONTOURS]
        for c in contours:
            hull = cv2.convexHull(c)
            quad = _quad_from_hull(hull)
            if quad is None:
                continue
            hull_area = max(cv2.contourArea(hull), 1e-6)
            fit = cv2.contourArea(quad) / hull_area
            solidity = cv2.contourArea(c) / hull_area
            fit_min = QUAD_HULL_RATIO[0] if enclosing else QUAD_HULL_MIN_INSCRIBED
            if not (fit_min <= fit <= QUAD_HULL_RATIO[1]) or solidity < MIN_SOLIDITY:
                continue
            ev = _evaluate_quad(quad)
            if ev is None:
                continue
            long_px, short_px, aspect_err = ev
            # A lone paperback page has nearly the ID-1 aspect (1.62) and a
            # clean outline; its corners are sharp, the card's are rounded.
            # Needs the ENCLOSING quad: the approxPolyDP fallback's corners
            # sit on the contour, so the check is skipped without it.
            if enclosing:
                pts = c.reshape(-1, 2).astype(np.float32)
                gap = np.mean([np.min(np.linalg.norm(pts - p, axis=1)) for p in quad])
                if gap / short_px < MIN_CORNER_GAP:
                    continue
            out.append((_shape_score(aspect_err, fit),
                        _order_quad(quad / scale), long_px / scale))
    return out


def _refine_edge(gray: np.ndarray, p0: np.ndarray, p1: np.ndarray,
                 *, samples: int = 24, search_px: int = 18,
                 inset_frac: float = 0.18) -> tuple[np.ndarray, np.ndarray] | None:
    """Sample along edge p0→p1, find max-gradient point on the perpendicular
    for each sample, return (line_point, line_dir) from a robust LS fit.

    Skips the first/last `inset_frac` of the edge to avoid the rounded
    corners of an ID-1 card (≈3.2 mm radius). Returns None if too few
    inliers (degenerate / no edge detected).
    """
    p0 = p0.astype(np.float32)
    p1 = p1.astype(np.float32)
    direction = p1 - p0
    length = float(np.linalg.norm(direction))
    if length < 4.0:
        return None
    direction = direction / length
    # Perpendicular (rotate 90°). Sign doesn't matter — we scan ±.
    perp = np.array([-direction[1], direction[0]], dtype=np.float32)

    h, w = gray.shape[:2]
    # Cross-edge gradient via Sobel along the perpendicular. We use Scharr
    # (more accurate at small kernel) on the gray buffer once, then sample.
    gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)

    refined_pts: list[np.ndarray] = []
    t_start = inset_frac
    t_end = 1.0 - inset_frac
    if t_end <= t_start:
        t_start, t_end = 0.1, 0.9
    for i in range(samples):
        t = t_start + (t_end - t_start) * (i / (samples - 1))
        centre = p0 + direction * (t * length)
        best_score = -1.0
        best_d = 0.0
        for d in range(-search_px, search_px + 1):
            x = centre[0] + perp[0] * d
            y = centre[1] + perp[1] * d
            ix, iy = int(round(x)), int(round(y))
            if ix < 0 or iy < 0 or ix >= w or iy >= h:
                continue
            # |gradient · perp| = strength of the edge perpendicular to
            # the line direction at this point.
            mag = abs(gx[iy, ix] * perp[0] + gy[iy, ix] * perp[1])
            if mag > best_score:
                best_score = float(mag)
                best_d = float(d)
        if best_score < 8.0:  # noise floor
            continue
        # Subpixel parabola peak on the perpendicular score.
        # (Refine only if neighbours are in-bounds and finite.)
        x0 = centre[0] + perp[0] * (best_d - 1)
        y0 = centre[1] + perp[1] * (best_d - 1)
        x2 = centre[0] + perp[0] * (best_d + 1)
        y2 = centre[1] + perp[1] * (best_d + 1)
        if (0 <= int(x0) < w and 0 <= int(y0) < h
                and 0 <= int(x2) < w and 0 <= int(y2) < h):
            s_m = abs(gx[int(round(y0)), int(round(x0))] * perp[0]
                      + gy[int(round(y0)), int(round(x0))] * perp[1])
            s_p = abs(gx[int(round(y2)), int(round(x2))] * perp[0]
                      + gy[int(round(y2)), int(round(x2))] * perp[1])
            denom = (s_m - 2 * best_score + s_p)
            if abs(denom) > 1e-6:
                delta = 0.5 * (s_m - s_p) / denom
                if -1.0 < delta < 1.0:
                    best_d += delta
        refined = centre + perp * best_d
        refined_pts.append(refined)

    if len(refined_pts) < 6:
        return None
    pts = np.array(refined_pts, dtype=np.float32)
    # cv2.fitLine with HUBER → robust to a few outlier samples (corner
    # rounding, glare, fingers obscuring part of the edge).
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
    line_point = np.array([x0, y0], dtype=np.float32)
    line_dir = np.array([vx, vy], dtype=np.float32)
    return line_point, line_dir


def _line_intersection(p1: np.ndarray, d1: np.ndarray,
                       p2: np.ndarray, d2: np.ndarray) -> np.ndarray | None:
    """Intersect two parametric lines (point, direction). None if parallel."""
    # p1 + t*d1 = p2 + s*d2  →  solve 2x2 linear system in (t, s).
    A = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]], dtype=np.float32)
    b = (p2 - p1).astype(np.float32)
    det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    if abs(det) < 1e-6:
        return None
    t = (b[0] * A[1, 1] - b[1] * A[0, 1]) / det
    return p1 + d1 * t


def refine_and_measure(bgr: np.ndarray,
                       corners: np.ndarray) -> tuple[float, np.ndarray]:
    """Refine each of the 4 edges via cross-edge gradient sampling, then
    intersect adjacent lines to recover sharp corners (the card's actual
    rounded ID-1 corners would mislead `cornerSubPix`).

    Returns (dpi, ordered_quad). `corners` is (4,2) in image pixel coords.
    Order doesn't matter — `_order_quad` reorders to (tl, tr, br, bl)
    before edge refinement runs.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    # Light blur to stabilise the gradient against sensor noise.
    gray_s = cv2.GaussianBlur(gray, (5, 5), 1.0)
    rough = _order_quad(corners)
    tl, tr, br, bl = rough

    # Edge order matches sides between consecutive ordered corners:
    #   top:    tl → tr
    #   right:  tr → br
    #   bottom: br → bl
    #   left:   bl → tl
    edges_in = [(tl, tr), (tr, br), (br, bl), (bl, tl)]
    refined_lines: list[tuple[np.ndarray, np.ndarray]] = []
    for p0, p1 in edges_in:
        result = _refine_edge(gray_s, p0, p1)
        if result is None:
            # Fallback to the user-clicked edge itself.
            d = (p1 - p0).astype(np.float32)
            d /= max(np.linalg.norm(d), 1e-6)
            refined_lines.append((p0.astype(np.float32), d))
        else:
            refined_lines.append(result)

    # Re-derive corners as line intersections (top ∩ left = tl, etc.).
    top_pt, top_dir = refined_lines[0]
    right_pt, right_dir = refined_lines[1]
    bot_pt, bot_dir = refined_lines[2]
    left_pt, left_dir = refined_lines[3]
    refined_corners = []
    for a, b in (((top_pt, top_dir), (left_pt, left_dir)),
                 ((top_pt, top_dir), (right_pt, right_dir)),
                 ((bot_pt, bot_dir), (right_pt, right_dir)),
                 ((bot_pt, bot_dir), (left_pt, left_dir))):
        pt = _line_intersection(a[0], a[1], b[0], b[1])
        refined_corners.append(pt if pt is not None else rough[len(refined_corners)])
    quad = _order_quad(np.array(refined_corners, dtype=np.float32))

    tl, tr, br, bl = quad
    top = np.linalg.norm(tr - tl)
    bot = np.linalg.norm(br - bl)
    lft = np.linalg.norm(bl - tl)
    rgt = np.linalg.norm(br - tr)
    long_px = (top + bot) / 2.0
    short_px = (lft + rgt) / 2.0
    if long_px < short_px:
        long_px, short_px = short_px, long_px
    dpi = float(long_px) * 25.4 / ID1_LONG_MM
    return dpi, quad


def _vision_candidates(bgr: np.ndarray) -> list[tuple[float, np.ndarray, float]]:
    """Apple Vision's `VNDetectRectanglesRequest` (macOS) → the same
    [(score, ordered_quad, long_px)] as the classical path.

    Empty when Vision is not available (non-macOS, missing pyobjc) or finds
    nothing; never raises. Vision's rectangles are NOT trusted on their own
    any more: on a card lying on an A4 sheet it returns the sheet. They pass
    the same card-shape filter and ranking as the contours, with Vision's
    confidence in place of the hull fit.

    Aspect-ratio convention: Vision uses `min_side / max_side` in [0, 1];
    ID-1 ≈ 53.98 / 85.60 ≈ 0.631, window ±VISION_ASPECT_HALF_WIDTH.
    """
    try:
        import io
        import objc
        import Vision
        from Foundation import NSData
        from PIL import Image
    except Exception:
        return []
    H, W = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr.ndim == 3 else bgr
    pil_img = Image.fromarray(rgb)

    target_aspect = ID1_SHORT_MM / ID1_LONG_MM
    aspect_min = target_aspect - VISION_ASPECT_HALF_WIDTH
    aspect_max = target_aspect + VISION_ASPECT_HALF_WIDTH

    raw: list[tuple[np.ndarray, float]] = []
    try:
        with objc.autorelease_pool():
            req = Vision.VNDetectRectanglesRequest.alloc().init()
            req.setMinimumAspectRatio_(float(aspect_min))
            req.setMaximumAspectRatio_(float(aspect_max))
            req.setMinimumSize_(0.05)            # 5% of the shortest image side
            req.setMaximumObservations_(8)
            req.setQuadratureTolerance_(20.0)    # degrees off square corners
            req.setMinimumConfidence_(0.55)

            b = io.BytesIO()
            pil_img.save(b, format="JPEG", quality=95)
            img_bytes = b.getvalue()
            ns_data = NSData.dataWithBytes_length_(img_bytes, len(img_bytes))
            handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(
                ns_data, None,
            )
            success, _err = handler.performRequests_error_([req], None)
            if not success:
                return []
            for obs in req.results() or []:
                # Vision corners are CGPoints with y-origin at bottom-left,
                # normalised to [0, 1]. Convert to pixel coords with the
                # OpenCV convention (origin top-left).
                def _pt(p):
                    return np.array([p.x * W, (1.0 - p.y) * H], dtype=np.float32)
                quad = np.stack([_pt(obs.topLeft()), _pt(obs.topRight()),
                                 _pt(obs.bottomRight()), _pt(obs.bottomLeft())], axis=0)
                raw.append((quad, float(obs.confidence())))
            del handler
            del req
            del ns_data
    except Exception:
        return []

    img_area = float(H * W)
    out: list[tuple[float, np.ndarray, float]] = []
    for quad, conf in raw:
        # _order_quad re-canonicalises against the edge cases where Vision's
        # labels and the geometry disagree (e.g. mirror-flipped frames).
        ordered = _order_quad(quad)
        ev = _evaluate_quad(ordered)
        if ev is None:
            continue
        long_px, short_px, aspect_err = ev
        if not (MIN_AREA_FRAC * img_area <= long_px * short_px <= MAX_AREA_FRAC * img_area):
            continue
        out.append((_shape_score(aspect_err, max(conf, 1e-6)), ordered, long_px))
    return out


def detect_card_dpi(bgr: np.ndarray) -> tuple[float | None, np.ndarray | None]:
    """Detect a credit-card-shaped rectangle and return (dpi, ordered_quad).

    Returns (None, None) if no convincing card-shaped quadrilateral found.
    The quad is in (tl, tr, br, bl) order for downstream overlay/debug.

    Candidates from Apple Vision (macOS, when available) and from the
    classical OpenCV mask sweep are pooled and ranked by card shape; the
    best one wins, wherever it came from. The DPI is the long side of the
    (unrefined) quad — `refine_and_measure` is the precise measure.
    """
    if bgr is None or bgr.size == 0:
        return None, None
    cands = _vision_candidates(bgr) + _classical_candidates(bgr)
    if not cands:
        return None, None
    _, quad, long_px = max(cands, key=lambda t: t[0])
    dpi = float(long_px) * 25.4 / ID1_LONG_MM
    return dpi, quad
