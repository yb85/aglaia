# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Levenberg-Marquardt sheet-fit solver for the cylindrical dewarp model.

Backport of the iOS port's `LMSolver.swift` (issue #59, validated in
yb85/aglaia-ios#20) plus the camera/objective upgrades from the on-device
research in #60: principal-point DOF, spine-zone residual weights and a
spine-localized directrix term.

Why it is fast — the page_dewarp objective is a NLLS problem with bipartite
sparsity:

- **global** params: rvec, tvec, α, β (8), optionally + (cx, cy) (10)
- **local** nuisance params: one span height `y_i` per span (S) and one
  abscissa `x_ij` per keypoint (N)

Points inside a span share only `y_i`, and `x_ij ⟂ x_ik` across residuals, so
each local Hessian block `V_i` is an **arrowhead** matrix — eliminated in
O(n_i) by Sherman-Morrison instead of O(n_i³). The Schur complement then
reduces every LM iteration to one O(N) assembly pass, S arrowhead
eliminations, one `n_cam × n_cam` solve and an O(N) back-substitution.
~10-60 LM iterations replace the ~10⁵–10⁶ objective evaluations Powell needs.

Measured on iOS (M4, release, aglaia test_data fixtures): 7.4 ms/page vs
539 ms for Powell and 3.0 s for MLX L-BFGS, at an equal-or-better final
objective on every fixture page.

Same variables, clip semantics and rvec (axis-angle) parameterisation as the
Powell path, so the curl seeds and replay params are untouched. The Rodrigues
derivative is the Gallego-Yezzi closed form; the α/β clip is handled like
autodiff-of-clamp (zero derivative when railed).

Robust loss: the desktop objective is pseudo-Huber by default (unlike the iOS
port's plain L2). Gauss-Newton on a robust loss is IRLS — the per-residual
weight `dρ/d(r²) = 1/√(1 + r²/δ²)` is recomputed at each Jacobian assembly,
while the accept/reject check evaluates the true robust cost.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# page-dewarp's runaway-stretch guard on the cubic slopes.
CURL_CLIP = 0.5


@dataclass(frozen=True)
class SpineCurl:
    """Spine-localized directrix term added to the cubic height profile:

        z += γ · exp(−|x − x₀| / s)

    x₀ is the binding edge in model page-x, s the decay length. Rejected as
    unidentifiable under the 8-param camera (#60, first pass); with the
    principal-point DOF it becomes strongly identifiable and supplies the
    surface slope the arc-length grid needs at the fold (#60, comment 3).
    γ is NOT a free parameter — the caller grid-searches it and keeps the
    best objective, exactly as the iOS port does."""

    gamma: float
    s_x: float
    x0: float

    def z(self, x):
        return self.gamma * np.exp(-np.abs(np.asarray(x, dtype=np.float64)
                                           - self.x0) / self.s_x)

    def dz(self, x):
        x = np.asarray(x, dtype=np.float64)
        return np.where(x >= self.x0, -1.0, 1.0) * self.z(x) / self.s_x

    def as_dict(self) -> dict:
        return {"gamma": float(self.gamma), "s_x": float(self.s_x),
                "x0": float(self.x0)}

    @staticmethod
    def from_dict(d):
        if not d:
            return None
        return SpineCurl(float(d["gamma"]), float(d["s_x"]), float(d["x0"]))


@dataclass(frozen=True)
class SpineFree:
    """The spine term with γ and its decay s FITTED (#256), not grid-searched:
    two extra globals after the camera block (and the margins), γ and
    σ = ln s (s stays positive). x₀, the binding, is fixed.

    `sign_cost` is the sign prior, an L2 hinge λ·min(0, sign·γ)²: the
    disfavoured sign is not forbidden, only made to pay (sign 0: no prior).
    `s_cost` is a weak L2 prior on ln(s / s₀), which keeps the decay from
    collapsing into a fold the data cannot carry (the sharp-spine grid that
    broke G6 in the review). The caller scales both to the data cost."""

    x0: float
    s0: float
    sign_cost: float = 0.0
    s_cost: float = 0.0
    sign: float = 1.0

    @property
    def ln_s0(self) -> float:
        return float(np.log(self.s0))


@dataclass(frozen=True)
class MarginAnchors:
    """Justified-margin constraints (#254). Each anchor says: the observed
    END of text line `span[k]` (image point `dst[k]`, pix2norm) lies on the
    vertical page line x = x_m of margin `margin[k]`. x_m is a global
    unknown, one per margin (a column's left or right edge), so an anchor
    ties a span height y_i to a global — the arrowhead structure is kept.

    Without them the objective only says "each text line is an iso-y
    curve": every keypoint has a free page-x, so the horizontal
    foreshortening (yaw, pitch, the x-scale along the page) is weakly
    observable. A justified margin is a straight ruling of the sheet; the
    line ends on it pin those down. `weight` multiplies the anchor's
    squared residual (one anchor stands against a whole line of keypoints);
    a scalar, or one per anchor when detected margins and traced edges (#280)
    are fitted together."""

    span: np.ndarray        # (M,) int: span index of each anchor
    margin: np.ndarray      # (M,) int: margin index of each anchor
    dst: np.ndarray         # (M, 2) observed line end, pix2norm
    n_margin: int
    weight: float | np.ndarray = 1.0

    @property
    def n(self) -> int:
        return len(self.span)


@dataclass(frozen=True)
class FocalFree:
    """The focal length FITTED (#257), as one more global after the camera
    block, the margins and a free spine: σ = ln f (f stays positive), under
    the L2 prior `cost`·(σ − ln f₀)². Without it the focal is a constant of
    the objective (`Objective.focal`).

    Only meaningful in a true pinhole frame — the page as the camera saw it,
    up to similarity transforms (PageRectifier). After a keystone homography
    the camera is general projective and no single f fits it (review W2).
    With justified margins a curled page pins f to ~1 %, a flat tilted page
    roughly; the prior carries the rest (a centred page has no margins)."""

    f0: float
    cost: float = 0.0

    @property
    def ln_f0(self) -> float:
        return float(np.log(self.f0))


@dataclass(frozen=True)
class GlyphScale:
    """Letter sizes as evidence (#321). Cell k of the image, at `pts[k]`
    (pix2norm), holds letters of ln width `width[k]` and ln height
    `height[k]`, known up to a constant per font-size block; the fitted
    camera + sheet predicts both (`Objective.glyph_residuals`). They see
    what the text lines cannot: pitch, and the scale along page-x.

    A term of the globals only — the page point under a fixed image point
    follows from the camera and the sheet — so the arrowhead structure is
    untouched. `weight` turns its noise-variance units into cost."""

    pts: np.ndarray         # (K, 2)
    width: np.ndarray       # (K,)
    height: np.ndarray
    root_w: np.ndarray      # (K, K) square root of the precision
    root_h: np.ndarray
    weight: float = 1.0


def keypoint_index(span_counts, n_cam: int = 8) -> np.ndarray:
    """`page_dewarp.keypoints.make_keypoint_index` with the camera block size
    made explicit — the library hardcodes 8, which the principal-point layout
    (10) shifts. Column 0 = index of `x_ij` in pvec, column 1 = index of the
    span height `y_i`; row 0 is the page origin (both zeroed by the caller)."""
    span_counts = [int(c) for c in span_counts]
    nspans, npts = len(span_counts), sum(span_counts)
    idx = np.zeros((npts + 1, 2), dtype=int)
    start = 1
    for i, count in enumerate(span_counts):
        idx[start:start + count, 1] = n_cam + i
        start += count
    idx[1:, 0] = np.arange(npts) + n_cam + nspans
    return idx


def spine_weights(dst_x, boost: float, zone_frac: float,
                  spine_right: bool) -> np.ndarray | None:
    """Per-keypoint residual weights, ramped from `boost` AT the binding to 1
    at the far edge of the spine-side `zone_frac` of the x-range (#60).

    The spine tail is a small minority of the least-squares sum, so an
    unweighted fit systematically under-curls there (measured 2-4 px at
    300 dpi). Boost 4 over the spine-side 25% drops the by-third spine bias
    from (−2.9, −3.8, −1.7) px to (−0.1, −0.7, +0.2) at ~1 px mid-page cost."""
    if not boost or boost <= 1.0:
        return None
    x = np.asarray(dst_x, dtype=np.float64).ravel()
    x_min, x_max = float(x.min()), float(x.max())
    rng = max(x_max - x_min, 1e-9)
    u = (x - x_min) / rng                      # 0 at left edge, 1 at right
    d = (1.0 - u) if spine_right else u        # 0 AT the spine
    t = np.maximum(0.0, 1.0 - d / max(float(zone_frac), 1e-9))
    return 1.0 + (float(boost) - 1.0) * t


class Objective:
    """Weighted (optionally pseudo-Huber) reprojection cost of the cylindrical
    sheet, evaluated straight off the parameter vector.

    Mirrors what the LM assembly linearises, so the trust-region accept/reject
    test and the Gauss-Newton step never disagree about what is being
    minimised."""

    def __init__(self, span_counts, dstpoints, *, focal: float,
                 shear_cost: float = 0.0, cubic_cost: float = 0.0,
                 huber_delta: float = 0.0, weights=None,
                 spine: SpineCurl | None = None, n_cam: int = 8,
                 yaw_roll_cost: float = 0.0, anchors: MarginAnchors | None = None,
                 spine_free: SpineFree | None = None, cubic_w=None,
                 soft_clip: bool = False, focal_free: FocalFree | None = None,
                 fixed_pp: bool = False, glyphs: GlyphScale | None = None):
        self.glyphs = glyphs if glyphs is not None and glyphs.weight > 0 else None
        self.focal = float(focal)
        # A KNOWN principal point (#257): with n_cam = 10 the caller puts it
        # in pvec[8:10] and the solver holds it there (its Jacobian columns
        # zeroed, its step pinned at 0) — the pinhole of a page the keystone
        # step has not touched, whose optical axis PageDetector stamped.
        self.fixed_pp = bool(fixed_pp) and int(n_cam) > 8
        # The page-width cubic and the soft clip (#259, see sheet_models).
        self.cubic_w = float(cubic_w) if cubic_w else None
        self.soft_clip = bool(soft_clip)
        self.shear_cost = float(shear_cost)
        # L2 prior on rvec[1]² + rvec[2]² (yaw, roll) — the companion of
        # `shear_cost`, which pins only rvec[0] (pitch). 0 on a normal page;
        # PageDewarper sets it on a weak page (#248), where a few short lines
        # leave yaw free to trade against curl and the fit squeezes a column.
        self.yaw_roll_cost = float(yaw_roll_cost)
        self.cubic_cost = float(cubic_cost)
        self.huber_delta = float(huber_delta)
        self.spine = spine
        self.n_cam = int(n_cam)
        # Justified-margin anchors (#254): one extra global per margin, the
        # page-x of that vertical page line, placed right after the camera
        # block. `n_glob` is the size of the whole global block.
        self.anchors = anchors if anchors is not None and anchors.n else None
        self.n_margin = self.anchors.n_margin if self.anchors is not None else 0
        # Free spine term (#256): γ and ln s, after the margins. Replaces any
        # fixed `spine`.
        self.spine_free = spine_free
        if spine_free is not None:
            self.spine = None
        self.i_gamma = self.n_cam + self.n_margin
        self.n_glob = self.i_gamma + (2 if spine_free is not None else 0)
        # Free focal (#257): ln f, the last global.
        self.focal_free = focal_free
        self.i_focal = self.n_glob
        if focal_free is not None:
            self.n_glob += 1
        self.span_counts = [int(c) for c in span_counts]
        idx = keypoint_index(self.span_counts, self.n_glob)
        self.xi = idx[:, 0].copy()
        self.yi = idx[:, 1].copy()
        self.xi[0] = -1                       # origin row: x = y = 0
        self.yi[0] = -1
        dst = np.asarray(dstpoints, dtype=np.float64).reshape((-1, 2))
        self.dst_x = dst[:, 0].copy()
        self.dst_y = dst[:, 1].copy()
        self.n = dst.shape[0]
        if weights is None:
            self.weights = None
        else:
            w = np.asarray(weights, dtype=np.float64).ravel().copy()
            w[0] = 1.0                        # the origin row is not a span pt
            self.weights = w

    # -- shared geometry ---------------------------------------------------

    def unpack(self, pvec):
        """(x, y, α, β, cx, cy) with the clips applied and the origin row
        pinned to (0, 0)."""
        p = np.asarray(pvec, dtype=np.float64)
        x = np.where(self.xi >= 0, p[np.maximum(self.xi, 0)], 0.0)
        y = np.where(self.yi >= 0, p[np.maximum(self.yi, 0)], 0.0)
        alpha, beta, cx, cy = self.unpack_shape(p)
        return x, y, alpha, beta, cx, cy

    def unpack_shape(self, p):
        """(α, β, cx, cy) with the clips applied."""
        if self.soft_clip:
            alpha = float(CURL_CLIP * np.tanh(p[6] / CURL_CLIP))
            beta = float(CURL_CLIP * np.tanh(p[7] / CURL_CLIP))
        else:
            alpha = float(np.clip(p[6], -CURL_CLIP, CURL_CLIP))
            beta = float(np.clip(p[7], -CURL_CLIP, CURL_CLIP))
        cx = float(p[8]) if self.n_cam > 8 else 0.0
        cy = float(p[9]) if self.n_cam > 9 else 0.0
        return alpha, beta, cx, cy

    def focal_of(self, pvec) -> float:
        """The focal at `pvec`: the constant, or the free one's exp(σ)."""
        if self.focal_free is None:
            return self.focal
        return float(np.exp(np.asarray(pvec, dtype=np.float64)[self.i_focal]))

    def spine_of(self, pvec) -> SpineCurl | None:
        """The spine term at `pvec`: the fixed one, or the free one's
        current (γ, s)."""
        if self.spine_free is None:
            return self.spine
        p = np.asarray(pvec, dtype=np.float64)
        return SpineCurl(float(p[self.i_gamma]),
                         float(np.exp(p[self.i_gamma + 1])), self.spine_free.x0)

    def height(self, x, alpha: float, beta: float, spine=None):
        """z(x) and z′(x) for the cubic sheet (+ the spine term: `spine`,
        else the fixed one)."""
        c3 = alpha + beta
        c2 = -2.0 * alpha - beta
        if self.cubic_w is not None:
            w = self.cubic_w
            u = x / w
            z = w * ((c3 * u + c2) * u + alpha) * u
            zp = 3.0 * c3 * u * u + 2.0 * c2 * u + alpha
        else:
            z = ((c3 * x + c2) * x + alpha) * x
            zp = 3.0 * c3 * x * x + 2.0 * c2 * x + alpha
        spine = spine if spine is not None else self.spine
        if spine is not None:
            z = z + spine.z(x)
            zp = zp + spine.dz(x)
        return z, zp

    def residuals(self, pvec):
        """Unweighted (ex, ey) = projection − target, plus the geometry the
        Jacobian assembly reuses."""
        p = np.asarray(pvec, dtype=np.float64)
        x, y, alpha, beta, cx, cy = self.unpack(p)
        z, zp = self.height(x, alpha, beta, self.spine_of(p))
        R = _rodrigues(p[0:3])
        t = p[3:6]
        pc0 = R[0, 0] * x + R[0, 1] * y + R[0, 2] * z + t[0]
        pc1 = R[1, 0] * x + R[1, 1] * y + R[1, 2] * z + t[1]
        pc2 = R[2, 0] * x + R[2, 1] * y + R[2, 2] * z + t[2]
        inv_z = 1.0 / pc2
        fz = self.focal_of(p) * inv_z
        ex = fz * pc0 + cx - self.dst_x
        ey = fz * pc1 + cy - self.dst_y
        return ex, ey, (x, y, z, zp, alpha, beta, R, pc0, pc1, inv_z, fz)

    def anchor_residuals(self, pvec):
        """(ex, ey) of the margin anchors: the page point (x_m, y_i, z(x_m))
        — margin m's page-x, the anchored span's height — projected, minus
        the observed line end. Plus the geometry the Jacobian reuses."""
        a = self.anchors
        p = np.asarray(pvec, dtype=np.float64)
        _x, _y, alpha, beta, cx, cy = self.unpack(p)
        xm = p[self.n_cam + a.margin]
        ym = p[self.n_glob + a.span]
        z, zp = self.height(xm, alpha, beta, self.spine_of(p))
        R = _rodrigues(p[0:3])
        t = p[3:6]
        pc0 = R[0, 0] * xm + R[0, 1] * ym + R[0, 2] * z + t[0]
        pc1 = R[1, 0] * xm + R[1, 1] * ym + R[1, 2] * z + t[1]
        pc2 = R[2, 0] * xm + R[2, 1] * ym + R[2, 2] * z + t[2]
        inv_z = 1.0 / pc2
        fz = self.focal_of(p) * inv_z
        ex = fz * pc0 + cx - a.dst[:, 0]
        ey = fz * pc1 + cy - a.dst[:, 1]
        return ex, ey, (xm, ym, z, zp, R, pc0, pc1, inv_z, fz)

    def glyph_residuals(self, pvec):
        """Letter-size residuals (2K,), weighted (#321)."""
        return self._glyph_batch(np.asarray(pvec, dtype=np.float64)[None])[0][0]

    def _glyph_batch(self, P, start=None):
        """Letter-size residuals (B, 2K) at B parameter vectors, and the
        page-x (B, K) of the cells. The page point under each cell is found
        by Newton, from the flat page or from the page-x of a nearby solution
        (`start`); there, a letter's width lies along the sheet (arc length)
        and its height along page-y. B > 1 is one Jacobian (finite
        differences) at about the price of one evaluation."""
        g = self.glyphs
        R = np.stack([_rodrigues(p[0:3]) for p in P])[:, :, :, None]   # B,3,3,1
        t = P[:, 3:6, None]
        geo = [self.unpack_shape(p) for p in P]
        alpha, beta, cx, cy = (np.array(c)[:, None] for c in zip(*geo))
        f = np.array([self.focal_of(p) for p in P])[:, None]
        spine = self.spine
        if self.spine_free is not None:
            spine = SpineCurl(P[:, self.i_gamma, None],
                              np.exp(P[:, self.i_gamma + 1, None]),
                              self.spine_free.x0)
        a = (g.pts[None, :, 0] - cx) / f
        b = (g.pts[None, :, 1] - cy) / f
        # rows of the 2×2 system (R₀ − a·R₂)·X = a·t₂ − t₀, same for b
        ra = [R[:, 0, k] - a * R[:, 2, k] for k in range(3)]
        rb = [R[:, 1, k] - b * R[:, 2, k] for k in range(3)]
        ca, cb = a * t[:, 2] - t[:, 0], b * t[:, 2] - t[:, 1]
        x = y = z = zp = np.zeros_like(a)
        if start is not None:
            x = np.broadcast_to(start, a.shape)
            z, zp = self.height(x, alpha, beta, spine)
        for _ in range(6 if start is None else 2):
            # the sheet linearised at x: z(x') = k₀ + z′·x'
            k0 = z - zp * x
            m00, m10 = ra[0] + ra[2] * zp, rb[0] + rb[2] * zp
            q0, q1 = ca - ra[2] * k0, cb - rb[2] * k0
            det = m00 * rb[1] - ra[1] * m10
            x = (q0 * rb[1] - ra[1] * q1) / det
            y = (m00 * q1 - m10 * q0) / det
            z, zp = self.height(x, alpha, beta, spine)
        pc2 = R[:, 2, 0] * x + R[:, 2, 1] * y + R[:, 2, 2] * z + t[:, 2]
        sx = (ra[0] + ra[2] * zp) / (pc2 * np.sqrt(1.0 + zp * zp))
        sy = rb[1] / pc2
        eps = 1e-9                       # a cell seen edge-on: finite, costly
        w = np.log(np.maximum(sx, eps)) - g.width
        h = np.log(np.maximum(sy, eps)) - g.height
        r = np.concatenate([w @ g.root_w.T, h @ g.root_h.T], axis=1)
        return np.sqrt(g.weight) * r, x

    def glyph_jacobian(self, pvec, frozen=()):
        """(residuals, d residuals / d globals)."""
        p = np.asarray(pvec, dtype=np.float64)
        r, x = self._glyph_batch(p[None])
        skip = set(frozen) | set(range(self.n_cam, self.n_cam + self.n_margin))
        if self.fixed_pp:
            skip |= {8, 9}
        free = [c for c in range(self.n_glob) if c not in skip]
        e = 1e-6
        # the first row is the base point again: same start, same Newton error
        P = np.repeat(p[None, :self.n_glob], len(free) + 1, axis=0)
        P[np.arange(1, len(free) + 1), free] += e
        rows, _ = self._glyph_batch(P, x)
        J = np.zeros((self.n_glob, r.shape[1]))
        J[free] = (rows[1:] - rows[0]) / e
        return r[0], J

    def _robust(self, r2) -> float:
        if self.huber_delta > 0.0:
            d2 = self.huber_delta * self.huber_delta
            return float(np.sum(2.0 * d2 * (np.sqrt(1.0 + r2 / d2) - 1.0)))
        return float(np.sum(r2))

    # -- cost --------------------------------------------------------------

    def __call__(self, pvec) -> float:
        ex, ey, _ = self.residuals(pvec)
        r2 = ex * ex + ey * ey
        if self.weights is not None:
            r2 = self.weights * r2
        if self.huber_delta > 0.0:
            d2 = self.huber_delta * self.huber_delta
            err = float(np.sum(2.0 * d2 * (np.sqrt(1.0 + r2 / d2) - 1.0)))
        else:
            err = float(np.sum(r2))
        if self.anchors is not None:
            ax, ay, _ = self.anchor_residuals(pvec)
            err += self._robust(self.anchors.weight * (ax * ax + ay * ay))
        if self.glyphs is not None:
            r = self.glyph_residuals(pvec)
            err += float(r @ r)
        p = np.asarray(pvec, dtype=np.float64)
        if self.shear_cost > 0.0:
            err += self.shear_cost * float(p[0]) ** 2
        if self.yaw_roll_cost > 0.0:
            err += self.yaw_roll_cost * (float(p[1]) ** 2 + float(p[2]) ** 2)
        if self.cubic_cost > 0.0:
            err += self.cubic_cost * (float(p[6]) ** 2 + float(p[7]) ** 2)
        sf = self.spine_free
        if sf is not None:
            g = sf.sign * float(p[self.i_gamma])
            err += sf.sign_cost * min(0.0, g) ** 2
            err += sf.s_cost * (float(p[self.i_gamma + 1]) - sf.ln_s0) ** 2
        ff = self.focal_free
        if ff is not None:
            err += ff.cost * (float(p[self.i_focal]) - ff.ln_f0) ** 2
        return err


@dataclass
class LMResult:
    x: np.ndarray
    fun: float
    iterations: int
    evaluations: int


def _dz_dalpha(x, cubic_w=None):
    """∂z/∂α of the cubic (effective α), plain or on u = x / W."""
    if cubic_w is None:
        return x ** 3 - 2.0 * x ** 2 + x
    u = x / cubic_w
    return cubic_w * (u ** 3 - 2.0 * u ** 2 + u)


def _dz_dbeta(x, cubic_w=None):
    if cubic_w is None:
        return x ** 3 - x ** 2
    u = x / cubic_w
    return cubic_w * (u ** 3 - u ** 2)


def _rodrigues(rvec) -> np.ndarray:
    """Axis-angle → 3×3 rotation (same convention as cv2.Rodrigues)."""
    r = np.asarray(rvec, dtype=np.float64).ravel()
    theta = float(np.linalg.norm(r))
    if theta < 1e-12:
        return np.eye(3)
    k = r / theta
    K = np.array([[0.0, -k[2], k[1]],
                  [k[2], 0.0, -k[0]],
                  [-k[1], k[0], 0.0]])
    return (np.eye(3) + np.sin(theta) * K
            + (1.0 - np.cos(theta)) * (K @ K))


def _rodrigues_derivatives(rvec, R: np.ndarray) -> np.ndarray:
    """∂R/∂rᵢ for the axis-angle vector (Gallego & Yezzi 2015, eq. 10):

        ∂R/∂rᵢ = ( rᵢ[r]ₓ + [ r × ((I−R)eᵢ) ]ₓ ) / ‖r‖² · R

    with the θ→0 limit [eᵢ]ₓ. Returns a (3, 3, 3) array indexed [i, row, col]."""
    r = np.asarray(rvec, dtype=np.float64).ravel()
    theta2 = float(r @ r)

    def skew(v):
        return np.array([[0.0, -v[2], v[1]],
                         [v[2], 0.0, -v[0]],
                         [-v[1], v[0], 0.0]])

    if theta2 < 1e-14:
        return np.stack([skew(e) for e in np.eye(3)])
    rx = skew(r)
    out = np.empty((3, 3, 3))
    for i in range(3):
        imr = np.eye(3)[i] - R[:, i]           # (I − R)·eᵢ
        m = (r[i] * rx + skew(np.cross(r, imr))) / theta2
        out[i] = m @ R
    return out


# Accelerate's vectorised matmul raises SPURIOUS FPE warnings (divide-by-zero /
# invalid) on perfectly finite operands — reproducible with a bare random
# (8, N) @ (N, 8) product. Correctness here is guarded by the explicit isfinite
# checks on the step, not by the flags, so silence them for the solver.
@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def minimize(objective: Objective, x0, *, max_iterations: int = 60,
             initial_lambda: float = 1e-3, cost_tolerance: float = 1e-6,
             freeze_curl: bool = False) -> LMResult:
    """Damped Gauss-Newton (Levenberg-Marquardt) on `objective`, exploiting
    the arrowhead/Schur sparsity described in the module docstring.

    `freeze_curl` zeroes the α/β Jacobian columns and pins their step, so the
    solver fits pose (and the page dims that follow) around a caller-fixed
    curl — used by the divergence retry and by manual-curl overrides."""
    n_cam = objective.n_cam
    # The global block: camera (n_cam) + one page-x per margin (#254).
    n_glob = objective.n_glob
    anc = objective.anchors
    span_counts = np.asarray(objective.span_counts, dtype=int)
    nspans = span_counts.size
    # Row 0 is the page origin (globals only); local rows start at 1 and are
    # contiguous per span, so every per-span reduction is one reduceat.
    if nspans == 0 or np.any(span_counts <= 0):
        raise ValueError(f"LM needs >= 1 keypoint per span, got {span_counts}")
    starts = np.concatenate([[0], np.cumsum(span_counts)[:-1]])
    sid = np.repeat(np.arange(nspans), span_counts)

    p = np.asarray(x0, dtype=np.float64).copy()
    dim = p.size
    cost = objective(p)
    lam = float(initial_lambda)
    rejects = 0
    evals = 1
    iters = 0
    stall = 0
    delta = np.zeros(dim)

    # Accelerate's vectorised matmul raises SPURIOUS FPE flags (divide-by-zero
    # / invalid) on perfectly finite operands — reproducible with a random
    # (8, N) @ (N, 8) product. Correctness is guarded by the explicit isfinite
    # checks below, not by the flags, so silence them for the numeric core.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
      while iters < max_iterations:
          iters += 1
          # ---- Jacobian + normal-equation assembly (one O(N) pass) ----------
          ex, ey, geo = objective.residuals(p)
          x, y, z, zp, _alpha, _beta, R, pc0, pc1, inv_z, fz = geo

          # IRLS: Gauss-Newton on the pseudo-Huber loss is plain least squares
          # with weight dρ/d(r²); the accept test still uses the robust cost.
          w = (objective.weights if objective.weights is not None
               else np.ones_like(ex))
          if objective.huber_delta > 0.0:
              d2 = objective.huber_delta ** 2
              r2 = w * (ex * ex + ey * ey)
              w = w / np.sqrt(1.0 + r2 / d2)
          s_w = np.sqrt(w)

          dR = _rodrigues_derivatives(p[0:3], R)
          alpha_raw, beta_raw = float(p[6]), float(p[7])
          # Clip handled like autodiff-of-clamp: zero derivative when railed.
          if objective.soft_clip:
              # d(C·tanh(r/C))/dr = 1 − tanh²: never exactly zero (#259).
              a_active = 0.0 if freeze_curl else 1.0 - np.tanh(alpha_raw / CURL_CLIP) ** 2
              b_active = 0.0 if freeze_curl else 1.0 - np.tanh(beta_raw / CURL_CLIP) ** 2
          else:
              a_active = 0.0 if (freeze_curl or not (-CURL_CLIP < alpha_raw < CURL_CLIP)) else 1.0
              b_active = 0.0 if (freeze_curl or not (-CURL_CLIP < beta_raw < CURL_CLIP)) else 1.0
          cw = objective.cubic_w

          ex = s_w * ex
          ey = s_w * ey
          jx3 = -fz * pc0 * inv_z
          jy3 = -fz * pc1 * inv_z

          def proj(v):
              """(N,3) world-space column → weighted image-space Jacobian pair."""
              return (s_w * (fz * v[..., 0] + jx3 * v[..., 2]),
                      s_w * (fz * v[..., 1] + jy3 * v[..., 2]))

          p3 = np.stack([x, y, z], axis=-1)                    # (N, 3)
          JG = np.zeros((n_glob, 2, objective.n))
          for a in range(3):
              JG[a] = proj(p3 @ dR[a].T)
          JG[3, 0] = s_w * fz
          JG[4, 1] = s_w * fz
          JG[5, 0] = s_w * jx3
          JG[5, 1] = s_w * jy3
          dz_a = _dz_dalpha(x, cw) * a_active
          dz_b = _dz_dbeta(x, cw) * b_active
          rz = R[:, 2]
          JG[6] = proj(dz_a[:, None] * rz)
          JG[7] = proj(dz_b[:, None] * rz)
          if n_cam > 8:
              JG[8, 0] = s_w
              JG[9, 1] = s_w
          sf = objective.spine_free
          if sf is not None:
              # ∂z/∂γ = e, ∂z/∂ln s = γ·e·|x − x₀|/s, e = exp(−|x − x₀|/s)
              ig = objective.i_gamma
              sp = objective.spine_of(p)
              dx = np.abs(x - sp.x0)
              e = np.exp(-dx / sp.s_x)
              JG[ig] = proj((e)[:, None] * rz)
              JG[ig + 1] = proj((sp.gamma * e * dx / sp.s_x)[:, None] * rz)
          ff = objective.focal_free
          if ff is not None:
              # u = f·pc/z + c  →  ∂u/∂ln f = f·pc/z
              JG[objective.i_focal, 0] = s_w * fz * pc0
              JG[objective.i_focal, 1] = s_w * fz * pc1
          if objective.fixed_pp:
              JG[8] = 0.0
              JG[9] = 0.0

          # local columns: ∂X/∂y_i = R·e₂, ∂X/∂x_ij = R·(1, 0, z′)
          jy_x, jy_y = proj(np.broadcast_to(R[:, 1], (objective.n, 3)))
          jx_vec = R[:, 0] + zp[:, None] * R[:, 2]
          jx_x, jx_y = proj(jx_vec)

          U = np.einsum("aci,bci->ab", JG, JG)
          gg = np.einsum("aci,ci->a", JG, np.stack([ex, ey]))
          if anc is not None:
              # Margin anchors (#254): globals + the anchored span's y_i, no
              # x_ij — they add to U/g, to the span blocks a_i/g_y and to the
              # global↔span coupling WY, and nothing else.
              aex, aey, ageo = objective.anchor_residuals(p)
              axm, aym, az, azp, _R, apc0, apc1, ainv, afz = ageo
              aw = anc.weight * np.ones_like(aex)
              if objective.huber_delta > 0.0:
                  d2 = objective.huber_delta ** 2
                  aw = aw / np.sqrt(1.0 + aw * (aex * aex + aey * aey) / d2)
              a_sw = np.sqrt(aw)
              ajx3 = -afz * apc0 * ainv
              ajy3 = -afz * apc1 * ainv

              def aproj(v, sw=a_sw, f=afz, jx=ajx3, jy=ajy3):
                  return (sw * (f * v[..., 0] + jx * v[..., 2]),
                          sw * (f * v[..., 1] + jy * v[..., 2]))

              ap3 = np.stack([axm, aym, az], axis=-1)
              JA = np.zeros((n_glob, 2, anc.n))
              for a in range(3):
                  JA[a] = aproj(ap3 @ dR[a].T)
              JA[3, 0] = a_sw * afz
              JA[4, 1] = a_sw * afz
              JA[5, 0] = a_sw * ajx3
              JA[5, 1] = a_sw * ajy3
              JA[6] = aproj((_dz_dalpha(axm, cw) * a_active)[:, None] * rz)
              JA[7] = aproj((_dz_dbeta(axm, cw) * b_active)[:, None] * rz)
              if n_cam > 8:
                  JA[8, 0] = a_sw
                  JA[9, 1] = a_sw
              if sf is not None:
                  adx = np.abs(axm - sp.x0)
                  ae = np.exp(-adx / sp.s_x)
                  JA[ig] = aproj(ae[:, None] * rz)
                  JA[ig + 1] = aproj((sp.gamma * ae * adx / sp.s_x)[:, None] * rz)
              if ff is not None:
                  JA[objective.i_focal, 0] = a_sw * afz * apc0
                  JA[objective.i_focal, 1] = a_sw * afz * apc1
              if objective.fixed_pp:
                  JA[8] = 0.0
                  JA[9] = 0.0
              # ∂/∂x_m: R·(1, 0, z′(x_m)) on that anchor's margin column.
              axv = aproj(R[:, 0] + azp[:, None] * R[:, 2])
              cols = n_cam + anc.margin
              JA[cols, 0, np.arange(anc.n)] = axv[0]
              JA[cols, 1, np.arange(anc.n)] = axv[1]
              aJy = aproj(np.broadcast_to(R[:, 1], (anc.n, 3)))
              aE = np.stack([a_sw * aex, a_sw * aey])
              U += np.einsum("aci,bci->ab", JA, JA)
              gg += np.einsum("aci,ci->a", JA, aE)
          if objective.glyphs is not None:
              # Letter sizes (#321): a term of the globals alone.
              gr, gJ = objective.glyph_jacobian(p, (6, 7) if freeze_curl else ())
              U += gJ @ gJ.T
              gg += gJ @ gr
          # shear penalty: E += λs·p₀² → U₀₀ += λs, g₀ += λs·p₀
          U[0, 0] += objective.shear_cost
          gg[0] += objective.shear_cost * float(p[0])
          # yaw/roll prior, same form on rvec[1], rvec[2]
          for c in (1, 2):
              U[c, c] += objective.yaw_roll_cost
              gg[c] += objective.yaw_roll_cost * float(p[c])
          if sf is not None:
              # sign hinge on γ and the ln-s prior (see SpineFree)
              g = float(p[ig])
              if sf.sign * g < 0.0:
                  U[ig, ig] += sf.sign_cost * sf.sign * sf.sign
                  gg[ig] += sf.sign_cost * sf.sign * sf.sign * g
              U[ig + 1, ig + 1] += sf.s_cost
              gg[ig + 1] += sf.s_cost * (float(p[ig + 1]) - sf.ln_s0)
          if ff is not None:
              i_f = objective.i_focal
              U[i_f, i_f] += ff.cost
              gg[i_f] += ff.cost * (float(p[i_f]) - ff.ln_f0)
          if objective.cubic_cost > 0.0 and not freeze_curl:
              # L2 on the RAW slopes — the clamp does not gate this penalty
              # (it is what pulls a railed coefficient back inside).
              for c in (6, 7):
                  U[c, c] += objective.cubic_cost
                  gg[c] += objective.cubic_cost * float(p[c])

          # ---- per-span arrowhead blocks (origin row carries no locals) -----
          JGl = JG[:, :, 1:]
          jyx, jyy = jy_x[1:], jy_y[1:]
          jxx, jxy = jx_x[1:], jx_y[1:]
          exl, eyl = ex[1:], ey[1:]
          a_i = np.add.reduceat(jyx * jyx + jyy * jyy, starts)
          g_y = np.add.reduceat(jyx * exl + jyy * eyl, starts)
          WY = np.add.reduceat(JGl[:, 0] * jyx + JGl[:, 1] * jyy, starts, axis=1)
          if anc is not None:
              np.add.at(a_i, anc.span, aJy[0] * aJy[0] + aJy[1] * aJy[1])
              np.add.at(g_y, anc.span, aJy[0] * aE[0] + aJy[1] * aE[1])
              WYa = JA[:, 0] * aJy[0] + JA[:, 1] * aJy[1]       # (n_glob, M)
              for k in range(anc.n):
                  WY[:, anc.span[k]] += WYa[:, k]
          b_j = jyx * jxx + jyy * jxy
          c_j = jxx * jxx + jxy * jxy
          g_x = jxx * exl + jxy * eyl
          WX = JGl[:, 0] * jxx + JGl[:, 1] * jxy          # (n_cam, N_local)

          while True:
              # ---- damped arrowhead elimination (Sherman-Morrison) ----------
              c_d = c_j * (1.0 + lam) + 1e-15
              f_j = b_j / c_d
              s_i = a_i * (1.0 + lam) + 1e-15 - np.add.reduceat(b_j * f_j, starts)
              hat_g = g_y - np.add.reduceat(f_j * g_x, starts)
              HW = WY - np.add.reduceat(f_j * WX, starts, axis=1)

              # ---- Schur complement: S = U − Σ WxWxᵀ/c̃ − Σ ŴŴᵀ/s ----------
              Sc = U.copy()
              # Multiplicative Marquardt damping + a relative ridge: a railed
              # α/β has a structurally ZERO row (autodiff-of-clamp), which
              # scaling alone leaves singular. The ridge makes that row solve
              # to a zero step instead — exactly the clamp semantics.
              d_u = np.diag(Sc).copy()
              ridge = 1e-12 * max(1.0, float(np.max(np.abs(d_u))))
              np.fill_diagonal(Sc, d_u * (1.0 + lam) + ridge)
              Sc -= (WX / c_d) @ WX.T
              Sc -= (HW / s_i) @ HW.T
              rhs = -gg + WX @ (g_x / c_d) + HW @ (hat_g / s_i)
              pinned = ((6, 7) if freeze_curl else ()) + (
                  (8, 9) if objective.fixed_pp else ())
              if pinned:
                  # Zeroed columns (curl, a known principal point) would
                  # leave the system singular.
                  for f in pinned:
                      Sc[f, :] = 0.0
                      Sc[:, f] = 0.0
                      Sc[f, f] = 1.0
                      rhs[f] = 0.0
              try:
                  dg = np.linalg.solve(Sc, rhs)
              except np.linalg.LinAlgError:
                  dg = None
              if dg is not None and np.all(np.isfinite(dg)):
                  break
              # A singular system will not heal by damping alone — count it
              # like a rejection (measured on iOS: 53/60 iterations spun here
              # on one page) but retry the cheap elimination at higher λ before
              # paying for another Jacobian pass.
              lam *= 4.0
              rejects += 1
              if rejects >= 6 or lam > 1e10:
                  dg = None
                  break
          if dg is None:
              break

          # ---- back-substitution -------------------------------------------
          delta[:] = 0.0
          delta[:n_glob] = dg
          d_y = -(hat_g + HW.T @ dg) / s_i
          delta[n_glob:n_glob + nspans] = d_y
          delta[n_glob + nspans:] = -(g_x + b_j * d_y[sid] + WX.T @ dg) / c_d

          # ---- trust region -------------------------------------------------
          p_new = p + delta
          if not np.all(np.isfinite(p_new)):
              lam *= 4.0
              rejects += 1
              if rejects >= 6 or lam > 1e10:
                  break
              continue
          new_cost = objective(p_new)
          evals += 1
          if new_cost < cost:
              rel = (cost - new_cost) / max(cost, 1e-300)
              p = p_new
              cost = new_cost
              lam = max(lam / 3.0, 1e-12)
              rejects = 0
              if rel < cost_tolerance:
                  stall += 1
                  if stall >= 2:
                      break
              else:
                  stall = 0
          else:
              lam *= 2.5
              # `stall` only counts ACCEPTED steps, so a rejection-dominated
              # solve would otherwise thrash to max_iterations: six consecutive
              # rejections (λ grown ×244) means the direction is dead.
              rejects += 1
              if rejects >= 6 or lam > 1e10:
                  break

    return LMResult(x=p, fun=float(cost), iterations=iters, evaluations=evals)
