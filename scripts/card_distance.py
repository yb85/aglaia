#!/usr/bin/env python3
# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Camera distance and focal length from two bank cards at two heights (#391).

PROTOTYPE, not used by the app. One ID-1 card lies on the table, another lies
level at a known height `h` above it. The raised card looks larger by
r = D / (D - h), hence D = h r / (r - 1), and the size of the table card gives
the dpi: focal length in px = D * dpi / 25.4.

That ratio is wrong by 10 to 20 % as soon as the camera is tilted by a few
degrees. So the script fits a pinhole camera on the sides of the two cards
instead: focal length, distance, camera tilt, position of each card, and a
small tilt of the raised card.

Fingers may hide a part of the raised card. The cards are searched as four
straight sides with the proportions of an ID-1 card, not as closed outlines,
and only the visible part of each side enters the fit. One side of a card may
be hidden completely.

Zoom multiplies the focal length and the dpi by the same factor, so the
distance does not depend on it: it stays valid when the zoom changes, as long
as the dpi of the capture follows the zoom.

    uv run python scripts/card_distance.py photo.jpg --height 53.98
    uv run python scripts/card_distance.py table.jpg raised.jpg --height 85.6

How to take the photograph:

- The simplest stand is a box or a closed book of known height. A third card
  standing on its long side gives 53.98 mm, on its short side 85.60 mm.
- `--height` is the difference between the TOP faces of the two cards.
- One photograph with both cards is best. With two photographs (the first with
  the card on the table), the camera, zoom and focus must not change.
- When you hold the raised card, leave at least a third of three sides visible.
- Use coloured or dark cards on a plain table, near the centre of the image.
- Do not crop the photograph: the optical centre is taken at its centre. Lens
  distortion is not modelled.
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aglaia.workers import CreditCardDPI as cc

L, S = cc.ID1_LONG_MM, cc.ID1_SHORT_MM
#: Corners in the order of `cc._order_quad` (clockwise on screen), long side first.
CARD_MM = np.array([[-L, -S, 0], [L, -S, 0], [L, S, 0], [-L, S, 0]]) / 2.0

CAMERA_TILT_SD = math.radians(10.0)   # weak priors: they only hold what
RAISED_TILT_SD = math.radians(5.0)    # the sides do not determine
MIN_POINT_SD = 0.5                    # px, floor for the reported uncertainty

WORK_W = 1280            # the search runs at this width
MAX_SEGMENTS = 90        # longest straight segments kept
MIN_SIDE_SEEN = 0.25     # visible fraction for a side to be used
MIN_SIDES = 3            # sides used per card
MIN_ROUND_CORNERS = 2    # rounded corners seen (a page has none)
MIN_GRADIENT = 30.0      # Sobel units of `cc._gradients`
MAX_SIZE_RATIO = 1.6     # raised / table: the camera at 2.7 times the height
GOOD_SIDE_SEEN = 0.4     # below, the result comes with a warning
MAX_RMS = 1.0            # px, above it one side may be a finger
MAX_REFINED = 40         # hypotheses fitted on the full-size photograph


@dataclass(frozen=True)
class CardDistance:
    focal_px: float
    distance_mm: float       # depth of the table card's centre
    distance_sd_mm: float
    dpi: float               # scale at the table card's centre
    camera_tilt_deg: float
    raised_tilt_deg: float
    rms_px: float            # distance of the visible sides to the model
    sides_used: int          # of 8
    ratio_distance_mm: float  # the plain h r / (r - 1), for comparison


@dataclass(frozen=True)
class Card:
    """A card in the photograph. `quad`: sharp corners in px, clockwise, a
    long side first. Side i runs from corner i to corner i + 1. `ends[i]`:
    the two ends of its visible part. `seen[i]`: visible fraction."""
    quad: np.ndarray    # (4, 2)
    ends: np.ndarray    # (4, 2, 2)
    seen: np.ndarray    # (4,)
    score: float

    @property
    def used(self) -> np.ndarray:
        return self.seen >= MIN_SIDE_SEEN


def _gradient(bgr: np.ndarray) -> np.ndarray:
    """(h, w, 2) image gradient, scaled down on a grainy photograph so that
    the grain of the table stays below MIN_GRADIENT."""
    g = np.dstack(cc._gradients(bgr))
    noise = float(np.median(np.linalg.norm(g[::4, ::4], axis=-1)))
    return g / max(1.0, 4.0 * noise / MIN_GRADIENT)


def _side_response(grad: np.ndarray, a: np.ndarray, b: np.ndarray, n: int,
                   reach: int, inset: float) -> tuple[np.ndarray, np.ndarray]:
    """(gradient across the side, gradient magnitude at that place), each
    (..., n): the best within ±reach px, at n points between a and b, the
    rounded corners left out. a, b: (..., 2)."""
    d = b - a
    length = np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-6)
    u = d / length
    nrm = np.stack([-u[..., 1], u[..., 0]], axis=-1)
    s = np.linspace(inset, 1.0 - inset, n)
    offs = np.arange(-reach, reach + 1)
    pts = (a[..., None, None, :] + d[..., None, None, :] * s[:, None, None]
           + nrm[..., None, None, :] * offs[None, :, None])
    h, w = grad.shape[:2]
    x = np.rint(pts[..., 0]).astype(int)
    y = np.rint(pts[..., 1]).astype(int)
    ok = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    g = grad[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]
    across = np.abs(np.einsum("...onk,...k->...on", g, nrm)) * ok
    k = across.argmax(axis=-1)[..., None]
    mag = np.linalg.norm(g, axis=-1)
    return (np.take_along_axis(across, k, -1)[..., 0],
            np.take_along_axis(mag, k, -1)[..., 0])


def _visible(grad: np.ndarray, a: np.ndarray, b: np.ndarray, n: int = 24,
             reach: int = 2) -> np.ndarray:
    """Which points of a side lie on an edge that runs along it, (..., n)."""
    across, mag = _side_response(grad, a, b, n, reach, 0.08)
    strong = np.maximum(MIN_GRADIENT, 0.3 * np.percentile(across, 80, axis=-1))
    return (across >= strong[..., None]) & (across >= 0.85 * mag)


def _overruns(grad: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """(n,) whether a side of the quad continues past a corner. The edges of
    a card stop there. Those of a wrong quad laid on a part of the card, or on
    fingers, do not."""
    a, b = quads, np.roll(quads, -1, axis=1)
    d = b - a
    out = np.zeros(len(quads), bool)
    for p, q in ((b + 0.04 * d, b + 0.22 * d), (a - 0.04 * d, a - 0.22 * d)):
        across, mag = _side_response(grad, p, q, 12, 2, 0.0)
        on = (across >= MIN_GRADIENT) & (across >= 0.85 * mag)
        out |= (on.mean(axis=-1) >= 0.7).any(axis=1)
    return out


def _segments(gray: np.ndarray) -> np.ndarray:
    """Longest straight segments, (n, 4)."""
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return np.empty((0, 4))
    lines = lines.reshape(-1, 4).astype(float)
    length = np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1])
    order = np.argsort(-length)[:MAX_SEGMENTS]
    return lines[order[length[order] >= 0.012 * gray.shape[1]]]


def _hypotheses(seg: np.ndarray, frame_area: float) -> np.ndarray:
    """Card-shaped quads (n, 4, 2) from two parallel segments, whose distance
    gives the size, and a third one across, which gives the position."""
    mid = (seg[:, :2] + seg[:, 2:]) / 2.0
    d = seg[:, 2:] - seg[:, :2]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    cosines = np.abs(d @ d.T)
    quads = []
    for i in range(len(seg)):
        for j in np.flatnonzero(cosines[i] > math.cos(math.radians(6))):
            if j <= i:
                continue
            u = d[i] + d[j] * np.sign(d[i] @ d[j])
            u /= np.linalg.norm(u)
            v = np.array([-u[1], u[0]])
            gap = float((mid[j] - mid[i]) @ v)
            if gap < 0:
                v, gap = -v, -gap
            across = np.flatnonzero(np.abs(d @ u) < math.sin(math.radians(6)))
            if not len(across) or gap < 1:
                continue
            for run in (gap * L / S, gap * S / L):    # the gap is S, or L
                if not (cc.MIN_AREA_FRAC * frame_area <= gap * run
                        <= cc.MAX_AREA_FRAC * frame_area):
                    continue
                y0 = float(mid[i] @ v)
                ends = np.concatenate([seg[[i, j], :2] @ u, seg[[i, j], 2:] @ u])
                for k in across:
                    y = (seg[k, :2] @ v - y0, seg[k, 2:] @ v - y0)
                    if max(y) < 0 or min(y) > gap:     # not between the two
                        continue
                    x = float(mid[k] @ u)
                    for x0 in (x, x - run):            # its left or right side
                        slack = 0.05 * run
                        if ends.min() < x0 - slack or ends.max() > x0 + run + slack:
                            continue
                        c = [x0 * u + y0 * v, (x0 + run) * u + y0 * v,
                             (x0 + run) * u + (y0 + gap) * v, x0 * u + (y0 + gap) * v]
                        quads.append(c)
    return np.array(quads, float).reshape(-1, 4, 2)


def _round_corners(grad: np.ndarray, quad: np.ndarray) -> int:
    """How many corners show the arc of an ID-1 card instead of a sharp
    corner. A corner under a finger shows neither."""
    r = cc.CORNER_R_FRAC * min(np.linalg.norm(quad[1] - quad[0]),
                               np.linalg.norm(quad[2] - quad[1]))
    n = 0
    for i in range(4):
        e1 = quad[(i + 1) % 4] - quad[i]
        e2 = quad[i - 1] - quad[i]
        e1, e2 = e1 / np.linalg.norm(e1), e2 / np.linalg.norm(e2)
        th = np.radians(np.linspace(20, 70, 6))[:, None]
        arc = quad[i] + r * (1 - np.cos(th)) * e1 + r * (1 - np.sin(th)) * e2
        on_arc, mag = _side_response(grad, arc[:-1], arc[1:], 5, 2, 0.0)
        tip = quad[i] + np.array([[0.0, 0.0]])
        sharp = max(float(np.median(_side_response(
            grad, tip, tip + 0.3 * r * e, 5, 1, 0.0)[0])) for e in (e1, e2))
        a = float(np.median(on_arc))
        n += a >= MIN_GRADIENT and a > 1.2 * sharp and np.median(on_arc / (mag + 1e-6)) > 0.7
    return n


def _refine(grad: np.ndarray, quad: np.ndarray) -> Card:
    """Fit each side on the full-size photograph, twice: the second pass
    starts from the corners of the first one."""
    q = quad.astype(np.float32)
    gx, gy = grad[..., 0], grad[..., 1]
    for search in (18, 8):
        lines = []
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            fitted = cc._refine_edge(gx, gy, a, b, samples=64, search_px=search,
                                     inset_frac=0.08)
            u = (b - a) / max(float(np.linalg.norm(b - a)), 1e-6)
            if fitted is not None:
                p, w = fitted
                foot = [p + w * float((c - p) @ w) for c in (a, b)]
                if _visible(grad, *foot, n=64).mean() < MIN_SIDE_SEEN:
                    fitted = None
            lines.append(fitted if fitted is not None else (a, u))
        new = [cc._line_intersection(*lines[i - 1], *lines[i]) for i in range(4)]
        if any(c is None for c in new):
            break
        q = np.array(new, np.float32)
    ends, seen = np.zeros((4, 2, 2)), np.zeros(4)
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        vis = _visible(grad, a, b, n=64)
        seen[i] = vis.mean()
        if vis.any():
            s = np.linspace(0.08, 0.92, 64)[vis]
            lo, hi = np.percentile(s, [4, 96])
            ends[i] = a + lo * (b - a), a + hi * (b - a)
    return Card(q.astype(float), ends, seen, float(seen.mean()))


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Common area / smaller area."""
    a, b = a.astype(np.float32), b.astype(np.float32)
    return cv2.intersectConvexConvex(a, b)[0] / max(
        min(cv2.contourArea(a), cv2.contourArea(b)), 1e-6)


def find_cards(bgr: np.ndarray, n: int) -> list[Card]:
    """Up to `n` separate cards, the most visible first."""
    scale = min(1.0, WORK_W / bgr.shape[1])
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    grad_s = _gradient(small)
    seg = _segments(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    if len(seg) < 3:
        return []
    quads = _hypotheses(seg, float(small.shape[0] * small.shape[1]))
    if not len(quads):
        return []
    # Judge each hypothesis on its visible sides, one side may be hidden.
    seen = np.concatenate([
        _visible(grad_s, part, np.roll(part, -1, axis=1)).mean(axis=-1)
        for part in np.array_split(quads, len(quads) // 2000 + 1)])
    score = seen.mean(axis=1)
    enough = (seen >= MIN_SIDE_SEEN).sum(axis=1) >= MIN_SIDES
    enough[enough] = ~_overruns(grad_s, quads[enough])
    order = [k for k in np.argsort(-score) if enough[k]]

    grad = _gradient(bgr)
    cards: list[Card] = []
    tried: list[np.ndarray] = []
    for k in order:
        if len(tried) >= MAX_REFINED:
            break
        size = _size(quads[k])
        if any(min(np.abs(np.roll(quads[k], s, axis=0) - t).max() for s in range(4))
               < 0.03 * size for t in tried):
            continue
        tried.append(quads[k])
        card = _refine(grad, _long_side_first(cc._order_quad(quads[k] / scale)))
        if card.used.sum() < MIN_SIDES or cc._evaluate_quad(card.quad) is None:
            continue
        if _overruns(grad, card.quad[None])[0]:
            continue
        if _round_corners(grad, card.quad) < MIN_ROUND_CORNERS:
            continue
        cards.append(card)
    cards.sort(key=lambda c: -c.score)
    found: list[Card] = []
    for card in cards:
        if len(found) < n and all(_overlap(card.quad, f.quad) < 0.1 for f in found):
            found.append(card)
    return found


def _long_side_first(quad: np.ndarray) -> np.ndarray:
    q = np.asarray(quad, float)
    e = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    return q if e[0] + e[2] >= e[1] + e[3] else np.roll(q, -1, axis=0)


def _size(quad: np.ndarray) -> float:
    return math.sqrt(cv2.contourArea(np.asarray(quad, np.float32)))


def _rot(rx: float, ry: float, rz: float = 0.0) -> np.ndarray:
    tilt = cv2.Rodrigues(np.array([rx, ry, 0.0]))[0]
    return tilt @ cv2.Rodrigues(np.array([0.0, 0.0, rz]))[0]


def card_points(cam: np.ndarray, card: np.ndarray, height: float) -> np.ndarray:
    """Card corners in the camera frame (mm). `cam` = distance along the
    optical axis, tilt x, tilt y. `card` = x, y on the table, turn, tilt x,
    tilt y."""
    p = CARD_MM @ _rot(card[3], card[4], card[2]).T + [card[0], card[1], -height]
    return p @ _rot(cam[1], cam[2]).T + [0.0, 0.0, cam[0]]


def fit(table: Card, raised: Card, height: float,
        size: tuple[int, int]) -> CardDistance:
    """Camera from the visible sides of the two cards. `size` = (w, h) of
    the photograph."""
    centre = np.array(size, float) / 2.0
    qt, qr = table.quad - centre, raised.quad - centre
    r = _size(raised.quad) / _size(table.quad)
    if r < 1.01:
        raise ValueError("the raised card does not look larger than the table card")
    d_ratio = height * r / (r - 1.0)
    px_mm = _size(table.quad) / math.sqrt(L * S)
    ends = np.concatenate([table.ends, raised.ends]) - centre     # (8, 2, 2)

    # x: ln f and ln D relative to the start, camera tilt, the table card
    # (x, y in units of 100 mm, turn), the raised card (the same + its tilt).
    def unpack(x: np.ndarray, d0: float):
        cam = np.array([d0 * math.exp(x[1]), x[2], x[3]])
        a = np.array([100 * x[4], 100 * x[5], x[6], 0.0, 0.0])
        b = np.array([100 * x[7], 100 * x[8], x[9], x[10], x[11]])
        return d0 * px_mm * math.exp(x[0]), cam, a, b

    def residuals(x: np.ndarray, d0: float, used: np.ndarray) -> np.ndarray:
        """px from the ends of each visible side to the side of the model."""
        f, cam, a, b = unpack(x, d0)
        out = []
        for card, h in ((a, 0.0), (b, height)):
            p = card_points(cam, card, h)
            q = f * p[:, :2] / p[:, 2:]
            u = np.roll(q, -1, axis=0) - q
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            out.append(np.stack([-u[:, 1], u[:, 0]], axis=1))
            out.append(q)
        nrm = np.concatenate([out[0], out[2]])[:, None, :]
        q = np.concatenate([out[1], out[3]])[:, None, :]
        dist = ((ends - q) * nrm).sum(axis=-1)[used]
        return np.concatenate([dist.ravel(), x[2:4] / CAMERA_TILT_SD,
                               x[10:12] / RAISED_TILT_SD])

    def turn(q: np.ndarray) -> float:
        d = q[1] - q[0]
        return math.atan2(d[1], d[0])

    starts = (float(np.clip(d_ratio, 2.0 * height, 20.0 * height)), 400.0 + height)
    tilts = ((0.0, 0.0), (0.1, 0.1), (0.1, -0.1), (-0.1, 0.1), (-0.1, -0.1))

    def solve(used: np.ndarray, tilts=tilts):
        best = None
        for d0 in starts:
            for tilt in tilts:
                x0 = np.zeros(12)
                x0[2:4] = tilt
                x0[4:6], x0[6] = qt.mean(axis=0) / px_mm / 100, turn(qt)
                x0[7:9], x0[9] = qr.mean(axis=0) / px_mm / 100, turn(qr)
                s = least_squares(residuals, x0, x_scale="jac", args=(d0, used))
                if best is None or s.cost < best[0].cost:
                    best = s, d0
        return best

    def rms(s) -> float:
        return float(np.sqrt(np.mean(s.fun[:-4] ** 2)))

    used = np.concatenate([table.used, raised.used])
    best, d0 = solve(used)
    # A finger can pass for a side. When the sides disagree, leave out the one
    # whose absence explains it.
    if rms(best) > MAX_RMS:
        options = []
        for k in np.flatnonzero(used):
            u = used.copy()
            u[k] = False
            if min(u[:4].sum(), u[4:].sum()) >= MIN_SIDES:
                options.append((*solve(u, tilts[:1]), u))
        if options:
            other = min(options, key=lambda o: o[0].cost)
            if rms(other[0]) < 0.4 * rms(best):
                best, d0, used = other

    f, cam, a, b = unpack(best.x, d0)
    z = float(card_points(cam, a, 0.0)[:, 2].mean())
    n = 2 * int(used.sum())
    # The unknowns take most of the noise: judge it on what is left.
    sd = max(MIN_POINT_SD, rms(best) * math.sqrt(n / max(n + 4 - 12, 1)))
    w = np.r_[np.full(n, 1.0 / sd), np.ones(4)][:, None]
    cov = np.linalg.pinv((best.jac * w).T @ (best.jac * w))
    return CardDistance(
        focal_px=f, distance_mm=z, distance_sd_mm=z * math.sqrt(cov[1, 1]),
        dpi=f * 25.4 / z,
        camera_tilt_deg=math.degrees(math.hypot(cam[1], cam[2])),
        raised_tilt_deg=math.degrees(math.hypot(b[3], b[4])),
        rms_px=rms(best), sides_used=n // 2, ratio_distance_mm=d_ratio)


def measure(images: list[np.ndarray], height: float
            ) -> tuple[CardDistance, Card, Card]:
    """(result, table card, raised card) from one photograph with both cards,
    or from two photographs, the table card first."""
    if len(images) == 1:
        cards = find_cards(images[0], 4)
        if len(cards) < 2:
            raise ValueError(f"{len(cards)} card found, 2 needed")
        pairs = [(a.score + b.score, a, b) for a in cards for b in cards
                 if 1.01 <= _size(b.quad) / _size(a.quad) <= MAX_SIZE_RATIO]
        if not pairs:
            raise ValueError("no two cards with possible sizes: is one of them raised?")
        _score, table, raised = max(pairs, key=lambda p: p[0])
    else:
        if images[0].shape != images[1].shape:
            raise ValueError("the two photographs have different sizes")
        found = [find_cards(im, 1) for im in images]
        for i, c in enumerate(found, 1):
            if not c:
                raise ValueError(f"no card found in photograph {i}")
        table, raised = found[0][0], found[1][0]
    h, w = images[0].shape[:2]
    return fit(table, raised, height, (w, h)), table, raised


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="+", type=Path)
    ap.add_argument("--height", type=float, default=S,
                    help="height of the raised card above the table card, in mm "
                         "(default: a card standing on its long side, %(default)s)")
    ap.add_argument("--dpi", type=float,
                    help="dpi set in Aglaïa, when it differs from the measured one")
    ap.add_argument("--overlay", type=Path, default=Path("card_distance.jpg"),
                    help="picture with the wireframe of the cards found, to check "
                         "before you use the result (default: %(default)s)")
    args = ap.parse_args(argv)
    if len(args.photos) > 2:
        ap.error("one or two photographs")
    if args.height <= 0:
        ap.error("--height must be positive")
    images = []
    for p in args.photos:
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            ap.error(f"cannot read {p}")
        images.append(im)
    try:
        r, table, raised = measure(images, args.height)
    except ValueError as e:
        print(f"Error: {e}.", file=sys.stderr)
        return 1

    # With two photographs, the wireframe goes on both, side by side.
    pictures = [im.copy() for im in images]
    for out, cards in ((pictures[0], ((table, (0, 160, 0)),)),
                       (pictures[-1], ((raised, (0, 0, 220)),))):
        width = max(2, out.shape[1] // 600)
        for card, colour in cards:
            cv2.polylines(out, [np.round(card.quad).astype(np.int32)], True, colour, 1)
            for (p, q), ok in zip(np.round(card.ends).astype(int), card.used):
                if ok:   # thick: the visible part, used in the fit
                    cv2.line(out, p.tolist(), q.tolist(), colour, 2 * width)
    if not cv2.imwrite(str(args.overlay), np.hstack(pictures)):
        print(f"Error: cannot write {args.overlay}.", file=sys.stderr)
        return 1

    print(f"Wireframe to check: {args.overlay}\n")
    print(f"Distance to the table   {r.distance_mm:7.0f} mm  ± {2 * r.distance_sd_mm:.0f} (95 %)")
    print(f"Focal length            {r.focal_px:7.0f} px")
    print(f"Scale at the table      {r.dpi:7.1f} dpi")
    print(f"Camera tilt             {r.camera_tilt_deg:7.1f}°")
    print(f"Raised card tilt        {r.raised_tilt_deg:7.1f}°")
    print(f"Side residual (RMS)     {r.rms_px:7.2f} px, {r.sides_used} sides of 8")
    print(f"Plain size ratio gives  {r.ratio_distance_mm:7.0f} mm")
    hidden = [n for n, c in (("table", table), ("raised", raised))
              if c.seen.min() < GOOD_SIDE_SEEN]
    if hidden:
        print(f"Warning: a side of the {' and the '.join(hidden)} card is mostly hidden. "
              "Check the overlay, or take the photograph again.")
    if r.rms_px > 3.0:
        print("Warning: the cards do not fit the model. Check --height, the overlay "
              "and the lens distortion.")
    dpi = args.dpi or r.dpi
    print(f"\nPage rectifier step, for a capture at {dpi:.0f} dpi:\n"
          f"  camera_distance_mm: {r.focal_px * 25.4 / dpi:.0f}\n"
          f"  focal_prior_sd: 0.05\n"
          f"The distance stays valid when the zoom changes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
