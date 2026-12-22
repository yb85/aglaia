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

In ranking order, a candidate must then show card evidence in the image
itself, with no contour (Vision's rectangles have none): rounded ID-1
corners — a book page has nearly the card's aspect, but sharp corners —
and an outline that runs unbroken round the quad, which a block of text
lined up like a card does not have (`_card_evidence`). A page's curl can
pass for rounded corners, so a candidate must also be small: at most
MAX_AREA_FRAC of the frame, which a whole page in view always exceeds.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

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
# Plausible card area range vs frame area, for every candidate (Vision's
# too). The card lies in the capture plane, and the frame must show at least
# a book page. On real captures of open books it covers 3–6 %, and up to
# 13.3 % at the highest recorded scan setting (1920×1080 at 196 dpi); a card
# at 16 % of the frame was measured and must still be found. A whole page,
# whose curl can pass for rounded corners, covers 20–54 % (Apple Vision
# returns it as a card-shaped rectangle). 18 % sits between the two, and
# allows ~228 dpi at 1080p.
MIN_AREA_FRAC = 0.003
MAX_AREA_FRAC = 0.18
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
# Confidence gate: the long and short sides give two DPI estimates; a tilt
# about either axis, a finger on an edge or a wrong outline shows up as a
# disagreement. Above this the measure is not trusted. 3.5 % ≈ a 15° tilt
# about the short axis (the long side then reads ~3 % low). 2 % rejected
# real two-tone cards measured right within 0.5 %: their short edges come
# out 2–3 % off; it held only while it was what stopped most false cards.
MAX_DISAGREEMENT = 0.035
# Contour-free card evidence, checked on EVERY candidate (Vision's too, which
# have no contour): rounded corners and a continuous outline. The candidate
# is analysed on its own crop of the frame, scaled to this short side at most.
CORNER_R_FRAC = 3.18 / ID1_SHORT_MM   # ID-1 corner radius / short side
EVIDENCE_SHORT_PX = 320
# Rounded corners: at each sharp corner, edge evidence on the ID-1 arc
# against on the two side lines just before the corner. A card gives 0.6–0.95
# (mean of the 4 corners); a page or sheet with sharp corners 0.1–0.4.
MIN_ROUNDNESS = 0.5
# Continuous outline: fraction of each side with a strong edge parallel to
# it, the weakest side counts. A card gives 0.6–1 (text abutting its edge
# eats into it); a text block's edge is broken between lines and words.
MIN_CONTINUITY = 0.5
# Candidates checked per frame, best shape first (the live tick runs this).
MAX_EVIDENCE_CANDIDATES = 12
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
            long_px, _short_px, aspect_err = ev
            out.append((_shape_score(aspect_err, fit),
                        _order_quad(quad / scale), long_px / scale))
    return out


def _gradients(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scharr gradient (gx, gy), computed once for the 4 edges, on the colour
    channel with the strongest edge at each pixel: a coloured card on paper
    can have little grey-level contrast but a strong one in one channel."""
    chans = [bgr[..., i] for i in range(3)] if bgr.ndim == 3 else [bgr]
    best_gx = best_gy = best_m = None
    for ch in chans:
        # Light blur to stabilise the gradient against sensor noise.
        ch = cv2.GaussianBlur(ch, (5, 5), 1.0)
        gx = cv2.Scharr(ch, cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(ch, cv2.CV_32F, 0, 1)
        m = gx * gx + gy * gy
        if best_m is None:
            best_gx, best_gy, best_m = gx, gy, m
        else:
            sel = m > best_m
            best_gx[sel], best_gy[sel], best_m[sel] = gx[sel], gy[sel], m[sel]
    return best_gx, best_gy


def _refine_edge(gx: np.ndarray, gy: np.ndarray, p0: np.ndarray, p1: np.ndarray,
                 *, samples: int = 48, search_px: int = 18,
                 inset_frac: float = 0.18) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit the card edge near the seed segment p0→p1; return (point, dir).

    Along the edge, `samples` cross-sections of ±`search_px`; each keeps its
    3 strongest local maxima of |∇·n| (sub-pixel by parabola). On a text
    page the single strongest one is often a text line parallel to the long
    edge, or a word end next to the short edge — so the line is chosen by
    RANSAC: candidate lines through two maxima, nearly parallel to the seed
    (≤ 3.6°), supported by the most cross-sections within 1 px. Among the
    well-supported ones (≥ 80 % of the best) the one nearest the seed wins:
    a text line is as straight as the card edge, but farther from the
    detected outline. Huber LS refit on its inliers.

    Skips the first/last `inset_frac` of the edge to avoid the rounded
    corners of an ID-1 card (≈3.2 mm radius). Returns None if too few
    cross-sections found an edge. Deterministic (fixed RANSAC seed).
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
    h, w = gx.shape[:2]

    t = inset_frac + (1.0 - 2.0 * inset_frac) * np.arange(samples) / (samples - 1)
    centres = p0[None, :] + direction[None, :] * (t * length)[:, None]       # (n, 2)
    ds = np.arange(-search_px, search_px + 1, dtype=np.float32)               # (m,)
    xs = np.rint(centres[:, None, 0] + perp[0] * ds[None, :]).astype(int)    # (n, m)
    ys = np.rint(centres[:, None, 1] + perp[1] * ds[None, :]).astype(int)
    inside = (xs >= 0) & (ys >= 0) & (xs < w) & (ys < h)
    xs_c, ys_c = np.clip(xs, 0, w - 1), np.clip(ys, 0, h - 1)
    mag = np.abs(gx[ys_c, xs_c] * perp[0] + gy[ys_c, xs_c] * perp[1])
    mag[~inside] = 0.0

    # Local maxima above the noise floor, top 3 per cross-section.
    left, mid, right = mag[:, :-2], mag[:, 1:-1], mag[:, 2:]
    peak = np.zeros_like(mag, dtype=bool)
    peak[:, 1:-1] = (mid >= left) & (mid > right) & (mid >= 8.0)
    sample_idx: list[int] = []
    points: list[np.ndarray] = []
    for i in range(samples):
        js = np.flatnonzero(peak[i])
        for j in js[np.argsort(-mag[i, js])][:3]:
            d = float(ds[j])
            den = mag[i, j - 1] - 2 * mag[i, j] + mag[i, j + 1]
            if abs(den) > 1e-6:
                delta = 0.5 * (mag[i, j - 1] - mag[i, j + 1]) / den
                if -1.0 < delta < 1.0:
                    d += float(delta)
            sample_idx.append(i)
            points.append(centres[i] + perp * d)
    if len(set(sample_idx)) < 6:
        return None
    P = np.asarray(points, dtype=np.float32)
    S = np.asarray(sample_idx)

    rng = np.random.default_rng(0)
    hyps: list[tuple[int, float, np.ndarray]] = []  # (support, offset, inliers)
    for _ in range(300):
        a, b = rng.choice(len(P), 2, replace=False)
        if S[a] == S[b]:
            continue
        d = P[b] - P[a]
        n = float(np.linalg.norm(d))
        if n < 1e-3:
            continue
        nrm = np.array([-d[1], d[0]], dtype=np.float32) / n
        if abs(float(nrm @ perp)) < 0.998:   # > 3.6° off the seed edge
            continue
        inl = np.abs((P - P[a]) @ nrm) < 1.0
        support = len(np.unique(S[inl]))
        offset = abs(float((P[a] - p0) @ nrm)) + abs(float((P[a] - p1) @ nrm))
        hyps.append((support, offset, inl))
    if not hyps:
        return None
    top = max(hh[0] for hh in hyps)
    if top < 6:
        return None
    inliers = min((hh for hh in hyps if hh[0] >= 0.8 * top), key=lambda hh: hh[1])[2]
    vx, vy, x0, y0 = cv2.fitLine(P[inliers], cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
    return (np.array([x0, y0], dtype=np.float32),
            np.array([vx, vy], dtype=np.float32))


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


def _sample(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinear samples of `img` (h, w[, c]) at `pts` (n, 2) → (n, c)."""
    pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    out = cv2.remap(img, pts[..., 0], pts[..., 1], cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(pts.shape[0], -1)


def _card_evidence(bgr: np.ndarray, quad: np.ndarray) -> tuple[float, float]:
    """(roundness, continuity) of a candidate quad, from the image alone —
    no contour, so it applies to Apple Vision's rectangles as well.

    The quad's crop is analysed at most EVIDENCE_SHORT_PX on its short side.
    Its 4 sides are re-fitted (`_refine_edge`) and intersected into sharp
    corners; r = the ID-1 corner radius at that scale.

    - roundness: at each corner, the edge response normal to the ID-1 arc
      (r, from 25° to 65°) against the one normal to the two side lines over
      the last 0.35·r before the corner: A / (A + S), mean of the 4 corners.
      A rounded card puts its edge on the arc; a page's sharp corner on the
      side lines, and the arc then lies on uniform paper.
    - continuity: per side, the fraction of 64 cross-sections (the corner
      arcs left out) with a strong edge within ±2 px of the side, oriented
      along it; the weakest side. Between two lines of a text block, or two
      words, the block's "edge" is paper on both sides.
    """
    q = _order_quad(quad)
    a = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2.0
    b = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2.0
    short = float(min(a, b))
    if short < 8.0:
        return 0.0, 0.0
    H, W = bgr.shape[:2]
    margin = 0.25 * short + 8.0
    x0, y0 = (max(0, int(np.floor(v - margin))) for v in q.min(axis=0))
    x1 = min(W, int(np.ceil(q[:, 0].max() + margin)))
    y1 = min(H, int(np.ceil(q[:, 1].max() + margin)))
    roi = bgr[y0:y1, x0:x1]
    s = min(1.0, EVIDENCE_SHORT_PX / short)
    if s < 1.0:
        roi = cv2.resize(roi, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    qr = (q - np.array([x0, y0], np.float32)) * s
    r = CORNER_R_FRAC * short * s
    gx, gy = _gradients(roi)

    lines: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(4):
        p0, p1 = qr[i], qr[(i + 1) % 4]
        fit = _refine_edge(gx, gy, p0, p1, search_px=max(4, round(0.05 * short * s)))
        if fit is None:
            d = (p1 - p0) / max(float(np.linalg.norm(p1 - p0)), 1e-6)
            fit = (p0.astype(np.float32), d.astype(np.float32))
        lines.append(fit)
    V = np.empty((4, 2), np.float32)
    for i in range(4):  # corner i = side i−1 ∩ side i
        pt = _line_intersection(*lines[i - 1], *lines[i])
        V[i] = qr[i] if pt is None else pt

    G = np.dstack([gx, gy])

    def normal_response(pts: np.ndarray, nrm: np.ndarray, reach: float) -> np.ndarray:
        """max |∇·n| over ±reach px along n, per point."""
        offs = np.linspace(-reach, reach, 5, dtype=np.float32)
        P = pts[:, None, :] + nrm[:, None, :] * offs[None, :, None]
        g = _sample(G, P.reshape(-1, 2)).reshape(len(pts), len(offs), 2)
        return np.abs(g[..., 0] * nrm[:, None, 0] + g[..., 1] * nrm[:, None, 1]).max(axis=1)

    # Continuity.
    gm = np.sqrt(gx * gx + gy * gy)
    fracs = []
    for i in range(4):
        p0, p1 = V[i], V[(i + 1) % 4]
        L = float(np.linalg.norm(p1 - p0))
        d = (p1 - p0) / max(L, 1e-6)
        n = np.array([-d[1], d[0]], np.float32)
        t = np.linspace(1.5 * r, L - 1.5 * r, 64, dtype=np.float32)
        offs = np.arange(-2, 3, dtype=np.float32)
        P = p0 + d * t[:, None, None] + n * offs[None, :, None]
        g = _sample(np.dstack([gx, gy, gm]), P.reshape(-1, 2)).reshape(len(t), len(offs), 3)
        gn = np.abs(g[..., 0] * n[0] + g[..., 1] * n[1])
        j = gn.argmax(axis=1)
        best = gn[np.arange(len(t)), j]
        along = best >= 0.8 * g[np.arange(len(t)), j, 2]   # edge parallel to the side
        strong = best >= max(40.0, 0.3 * float(np.percentile(best, 80)))
        fracs.append(float(np.mean(strong & along)))

    # Roundness.
    th = np.radians(np.linspace(25.0, 65.0, 7))
    tt = np.linspace(0.0, 0.35 * r, 5)[:, None]
    scores = []
    for i in range(4):
        v = V[i]
        e1, e2 = V[(i + 1) % 4] - v, V[i - 1] - v
        e1 = e1 / max(float(np.linalg.norm(e1)), 1e-6)
        e2 = e2 / max(float(np.linalg.norm(e2)), 1e-6)
        arc = v + (r * (1 - np.cos(th)))[:, None] * e1 + (r * (1 - np.sin(th)))[:, None] * e2
        tan = np.sin(th)[:, None] * e1 - np.cos(th)[:, None] * e2
        an = np.stack([-tan[:, 1], tan[:, 0]], axis=1)
        an /= np.linalg.norm(an, axis=1, keepdims=True)
        sp = np.vstack([v + tt * e1, v + tt * e2])
        sn = np.vstack([np.repeat([[-e1[1], e1[0]]], len(tt), 0),
                        np.repeat([[-e2[1], e2[0]]], len(tt), 0)])
        A = float(np.median(normal_response(arc.astype(np.float32), an.astype(np.float32), 1.5)))
        S = float(np.median(normal_response(sp.astype(np.float32), sn.astype(np.float32), 1.5)))
        scores.append(A / (A + S + 1e-6))
    return float(np.mean(scores)), min(fracs)


def refine_and_measure(bgr: np.ndarray,
                       corners: np.ndarray) -> tuple[float, np.ndarray]:
    """Refine each of the 4 edges via cross-edge gradient sampling, then
    intersect adjacent lines to recover sharp corners (the card's actual
    rounded ID-1 corners would mislead `cornerSubPix`).

    Returns (dpi, ordered_quad). `corners` is (4,2) in image pixel coords.
    Order doesn't matter — `_order_quad` reorders to (tl, tr, br, bl)
    before edge refinement runs.
    """
    gx, gy = _gradients(bgr)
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
        result = _refine_edge(gx, gy, p0, p1)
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

    out: list[tuple[float, np.ndarray, float]] = []
    for quad, conf in raw:
        # _order_quad re-canonicalises against the edge cases where Vision's
        # labels and the geometry disagree (e.g. mirror-flipped frames).
        ordered = _order_quad(quad)
        ev = _evaluate_quad(ordered)
        if ev is None:
            continue
        long_px, _short_px, aspect_err = ev
        out.append((_shape_score(aspect_err, max(conf, 1e-6)), ordered, long_px))
    return out


CardSource = Literal["vision", "classical", "manual"]


@dataclass(frozen=True)
class CardResult:
    """A measured card quad. `dpi_long` (from the long side) is THE estimate:
    the short edges are the weak ones on a text page. `dpi_short` serves only
    as the consistency check — `disagreement`, the confidence. `source`: the
    detector that found the quad (Apple Vision or the classical mask sweep),
    or "manual" for corners the user placed."""

    quad: np.ndarray        # (4, 2) ordered tl, tr, br, bl
    dpi_long: float
    dpi_short: float
    source: CardSource = "manual"

    @property
    def dpi(self) -> float:
        return self.dpi_long

    @property
    def disagreement(self) -> float:
        """|dpi_long − dpi_short| / dpi_long."""
        return abs(self.dpi_long - self.dpi_short) / max(self.dpi_long, 1e-9)

    @property
    def confident(self) -> bool:
        return self.disagreement <= MAX_DISAGREEMENT


def measure_quad(quad: np.ndarray, source: CardSource = "manual") -> CardResult:
    """Both side estimates of a card quad (any corner order)."""
    q = _order_quad(np.asarray(quad, dtype=np.float32))
    tl, tr, br, bl = q
    a = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2.0
    b = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2.0
    return CardResult(q, float(max(a, b)) * 25.4 / ID1_LONG_MM,
                      float(min(a, b)) * 25.4 / ID1_SHORT_MM, source)


def _best_card(bgr: np.ndarray) -> tuple[np.ndarray, float, CardSource] | None:
    """(ordered_quad, long_px, source) of the best card, or None.

    Candidates from Apple Vision (macOS, when available) and from the
    classical OpenCV mask sweep are pooled and ranked by card shape. In that
    order, the first one in the card's area range (MIN/MAX_AREA_FRAC of
    the frame) with card evidence (`_card_evidence`: rounded corners and a
    continuous outline) wins, wherever it came from."""
    if bgr is None or bgr.size == 0:
        return None
    cands: list[tuple[float, np.ndarray, float, CardSource]] = (
        [(sc, q, lp, "vision") for sc, q, lp in _vision_candidates(bgr)]
        + [(sc, q, lp, "classical") for sc, q, lp in _classical_candidates(bgr)])
    cands.sort(key=lambda t: -t[0])
    frame_area = float(bgr.shape[0] * bgr.shape[1])
    tried: list[np.ndarray] = []
    for _sc, quad, long_px, source in cands:
        if len(tried) >= MAX_EVIDENCE_CANDIDATES:
            break
        # A card is a small part of the frame; a whole page is not.
        area = cv2.contourArea(quad.astype(np.float32))
        if not (MIN_AREA_FRAC * frame_area <= area <= MAX_AREA_FRAC * frame_area):
            continue
        # The masks return the same outline several times: judge it once.
        if any(float(np.max(np.abs(quad - t))) < 0.01 * long_px for t in tried):
            continue
        tried.append(quad)
        roundness, continuity = _card_evidence(bgr, quad)
        if roundness >= MIN_ROUNDNESS and continuity >= MIN_CONTINUITY:
            return quad, long_px, source
    return None


def detect_card(bgr: np.ndarray) -> CardResult | None:
    """Detect the card; None if no convincing card-shaped quad is found.
    Unrefined (live tick): `refine_and_measure` is the precise measure."""
    best = _best_card(bgr)
    return None if best is None else measure_quad(best[0], best[2])


def detect_card_dpi(bgr: np.ndarray) -> tuple[float | None, np.ndarray | None]:
    """Detect a credit-card-shaped rectangle and return (dpi, ordered_quad).

    Returns (None, None) if no convincing card-shaped quadrilateral found.
    The quad is in (tl, tr, br, bl) order for downstream overlay/debug.
    See `_best_card`. The DPI is the long side of the (unrefined) quad —
    `refine_and_measure` is the precise measure.
    """
    best = _best_card(bgr)
    if best is None:
        return None, None
    quad, long_px, _source = best
    return float(long_px) * 25.4 / ID1_LONG_MM, quad
