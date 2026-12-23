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

A linearisation belongs to a point, not to an iteration: a rejected step
(nearly half of them, see below) tries again from the blocks it already has,
and an accepted one linearises the geometry its cost was computed from.

The iteration cap is part of the model. The objective has a long curved
valley (focal, pitch and page scale trade against each other), and most
fits stop on the cap inside it, not at its end. Run to convergence, the joint
fit gets worse: focals run off, 48 of 177 real pages fall back instead of 13.
So a faster iteration is a free gain, and a step rule that travels further
per iteration is a change of results: measure it as one (docs/lessons.md).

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

import math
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
        # Per-span reductions: keypoint rows start at 1 and are contiguous per
        # span (one reduceat); an anchor belongs to a span through `on_span`.
        self.starts = np.r_[0, np.cumsum(self.span_counts)[:-1]].astype(int)
        self.on_span = None
        if self.anchors is not None:
            self.on_span = np.zeros((self.anchors.n, len(self.span_counts)))
            self.on_span[np.arange(self.anchors.n), self.anchors.span] = 1.0

    # -- shared geometry ---------------------------------------------------

    def unpack(self, pvec):
        """(x, y, α, β, cx, cy) with the clips applied and the origin row
        pinned to (0, 0)."""
        p = np.asarray(pvec, dtype=np.float64)
        x, y = np.zeros(self.n), np.zeros(self.n)
        x[1:] = p[self.xi[1:]]
        y[1:] = p[self.yi[1:]]
        return (x, y, *self.unpack_shape(p))

    def unpack_shape(self, p):
        """(α, β, cx, cy) with the clips applied."""
        a, b = float(p[6]), float(p[7])
        if self.soft_clip:
            alpha = CURL_CLIP * math.tanh(a / CURL_CLIP)
            beta = CURL_CLIP * math.tanh(b / CURL_CLIP)
        else:
            alpha = min(max(a, -CURL_CLIP), CURL_CLIP)
            beta = min(max(b, -CURL_CLIP), CURL_CLIP)
        cx = float(p[8]) if self.n_cam > 8 else 0.0
        cy = float(p[9]) if self.n_cam > 9 else 0.0
        return alpha, beta, cx, cy

    def focal_of(self, pvec) -> float:
        """The focal at `pvec`: the constant, or the free one's exp(σ)."""
        if self.focal_free is None:
            return self.focal
        return math.exp(float(pvec[self.i_focal]))

    def spine_of(self, pvec) -> SpineCurl | None:
        """The spine term at `pvec`: the fixed one, or the free one's
        current (γ, s)."""
        if self.spine_free is None:
            return self.spine
        return SpineCurl(float(pvec[self.i_gamma]),
                         math.exp(float(pvec[self.i_gamma + 1])),
                         self.spine_free.x0)

    def height(self, x, alpha: float, beta: float, spine=None):
        """z(x) and z′(x) for the cubic sheet (+ the spine term: `spine`,
        else the fixed one)."""
        c3 = alpha + beta
        c2 = -2.0 * alpha - beta
        w = self.cubic_w
        u = x if w is None else x / w
        z = ((c3 * u + c2) * u + alpha) * u
        if w is not None:
            z = w * z
        zp = (3.0 * c3 * u + 2.0 * c2) * u + alpha
        spine = spine if spine is not None else self.spine
        if spine is not None:
            e = spine.z(x)
            z = z + e
            zp = zp + np.where(x >= spine.x0, -e, e) / spine.s_x
        return z, zp

    def _project(self, view: _View, x, y, dst_x, dst_y):
        """(ex, ey, geo): the page points (x, y, z(x)) projected, minus the
        observed points, and the geometry the Jacobian reuses."""
        z, zp = self.height(x, view.alpha, view.beta, view.spine)
        X = np.stack([x, y, z])
        pc0, pc1, pc2 = view.R @ X + view.t[:, None]
        inv_z = 1.0 / pc2
        fz = view.f * inv_z
        ex = fz * pc0 + view.cx - dst_x
        ey = fz * pc1 + view.cy - dst_y
        return ex, ey, (X, zp, pc0, pc1, inv_z, fz)

    def residuals(self, pvec):
        """Unweighted (ex, ey) = projection − target of the keypoints, plus
        the geometry the Jacobian assembly reuses."""
        view = _View(self, pvec)
        x, y = np.zeros(self.n), np.zeros(self.n)
        x[1:] = view.p[self.xi[1:]]
        y[1:] = view.p[self.yi[1:]]
        return self._project(view, x, y, self.dst_x, self.dst_y)

    def anchor_residuals(self, pvec):
        """(ex, ey) of the margin anchors: the page point (x_m, y_i, z(x_m))
        — margin m's page-x, the anchored span's height — projected, minus
        the observed line end. Plus the geometry the Jacobian reuses."""
        a = self.anchors
        view = _View(self, pvec)
        return self._project(view, view.p[self.n_cam + a.margin],
                             view.p[self.n_glob + a.span],
                             a.dst[:, 0], a.dst[:, 1])

    def global_columns(self, view: _View, geo, s_w, dR, active):
        """∂(ex, ey)/∂globals of projected points, scaled by `s_w`, as an
        (n_glob, 2N) array (the N ex columns, then the N ey ones); and the
        2N columns ∂/∂x and ∂/∂y of the points themselves.

        `active` is dα/d(raw α), dβ/d(raw β): 0 where the curl is frozen or
        railed. The margins' own columns stay zero."""
        X, zp, pc0, pc1, inv_z, fz = geo
        n = len(zp)
        # an image column is A·v₀ + B·v₂ for a displacement v of the point
        A = s_w * fz
        Bx, By = -A * pc0 * inv_z, -A * pc1 * inv_z

        def image(v0, v1, v2):
            return np.concatenate([A * v0 + Bx * v2, A * v1 + By * v2])

        R = view.R
        J = np.zeros((self.n_glob, 2 * n))
        for i in range(3):
            J[i] = image(*(dR[i] @ X))
        J[3, :n] = A
        J[4, n:] = A
        J[5, :n] = Bx
        J[5, n:] = By
        along_z = image(R[0, 2], R[1, 2], R[2, 2])
        x = X[0]
        z_cols = _dz_dshape(x, self.cubic_w)
        if active[0]:
            J[6] = active[0] * np.tile(z_cols[0], 2) * along_z
        if active[1]:
            J[7] = active[1] * np.tile(z_cols[1], 2) * along_z
        if self.n_cam > 8 and not self.fixed_pp:
            J[8, :n] = s_w
            J[9, n:] = s_w
        if self.spine_free is not None:
            # ∂z/∂γ = e, ∂z/∂ln s = γ·e·|x − x₀|/s, e = exp(−|x − x₀|/s)
            sp = view.spine
            d = np.abs(x - sp.x0) / sp.s_x
            e = np.exp(-d)
            J[self.i_gamma] = np.tile(e, 2) * along_z
            J[self.i_gamma + 1] = np.tile(sp.gamma * e * d, 2) * along_z
        if self.focal_free is not None:
            # u = f·pc/z + c  →  ∂u/∂ln f = f·pc/z
            J[self.i_focal, :n] = A * pc0
            J[self.i_focal, n:] = A * pc1
        # ∂X/∂x = R·(1, 0, z′), ∂X/∂y = R·e₂
        j_x = image(R[0, 0], R[1, 0], R[2, 0]) + np.tile(zp, 2) * along_z
        j_y = image(R[0, 1], R[1, 1], R[2, 1])
        return J, j_x, j_y

    def glyph_residuals(self, pvec):
        """Letter-size residuals (2K,), weighted (#321)."""
        return self._glyph(_View(self, pvec))[0]

    def _glyph(self, view: _View, start=None):
        """(letter-size residuals (2K,), the geometry their Jacobian reuses).
        The page point under each cell is found by Newton, from the flat page
        or from the page-x of a nearby solution (`start`); there, a letter's
        width lies along the sheet (arc length) and its height along page-y."""
        g = self.glyphs
        R, t = view.R, view.t
        a = (g.pts[:, 0] - view.cx) / view.f
        b = (g.pts[:, 1] - view.cy) / view.f
        # rows of the 2×2 system (R₀ − a·R₂)·X = a·t₂ − t₀, same for b
        ra = R[0][:, None] - a * R[2][:, None]
        rb = R[1][:, None] - b * R[2][:, None]
        ca, cb = a * t[2] - t[0], b * t[2] - t[1]
        x = np.zeros(len(a)) if start is None else start
        z, zp = self.height(x, view.alpha, view.beta, view.spine)
        for _ in range(8):
            # the sheet linearised at x: z(x') = k₀ + z′·x'
            k0 = z - zp * x
            m00, m10 = ra[0] + ra[2] * zp, rb[0] + rb[2] * zp
            q0, q1 = ca - ra[2] * k0, cb - rb[2] * k0
            det = m00 * rb[1] - ra[1] * m10
            x0, x = x, (q0 * rb[1] - ra[1] * q1) / det
            y = (m00 * q1 - m10 * q0) / det
            z, zp = self.height(x, view.alpha, view.beta, view.spine)
            # quadratic: the step after one of 1e-7 is below rounding
            if not float(np.abs(x - x0).max()) > 1e-7:
                break
        pc2 = R[2, 0] * x + R[2, 1] * y + R[2, 2] * z + t[2]
        nx = ra[0] + ra[2] * zp
        sx = nx / (pc2 * np.sqrt(1.0 + zp * zp))
        sy = rb[1] / pc2
        eps = 1e-9                       # a cell seen edge-on: finite, costly
        w = np.log(np.maximum(sx, eps)) - g.width
        h = np.log(np.maximum(sy, eps)) - g.height
        r = math.sqrt(g.weight) * np.concatenate([g.root_w @ w, g.root_h @ h])
        return r, (a, b, ra, rb, x, y, z, zp, nx, pc2, sx > eps, sy > eps)

    def glyph_jacobian(self, pvec, frozen=()):
        """(residuals, d residuals / d globals)."""
        view = _View(self, pvec)
        r, geo = self._glyph(view)
        return r, self._glyph_columns(view, geo, view.dR(), tuple(
            0.0 if c in frozen else s for c, s in zip((6, 7), view.active())))

    def _glyph_columns(self, view: _View, geo, dR, active):
        """d (letter-size residuals) / d globals, (n_glob, 2K).

        A global moves the page point under a cell too: the point stays on
        the cell's ray, which gives its (dx, dy) by the implicit function
        theorem on the 2×2 system of `_glyph`."""
        g = self.glyphs
        a, b, ra, rb, x, y, z, zp, nx, pc2, on_x, on_y = geo
        R, R2 = view.R, view.R[2]
        G = self.n_glob
        K = len(a)
        # partial derivatives at a fixed page point: of the two ray equations
        # (g1, g2), of the depth, of nx and rb₁, and of z and z′
        g1, g2, dpc, dnx, drb, dz, dzp = np.zeros((7, G, K))
        X = np.stack([x, y, z])
        for i in range(3):
            d = dR[i] @ X
            g1[i], g2[i], dpc[i] = d[0] - a * d[2], d[1] - b * d[2], d[2]
            dnx[i] = (dR[i][0, 0] - a * dR[i][2, 0]
                      + (dR[i][0, 2] - a * dR[i][2, 2]) * zp)
            drb[i] = dR[i][1, 1] - b * dR[i][2, 1]
        g1[3], g2[4] = 1.0, 1.0
        g1[5], g2[5], dpc[5] = -a, -b, 1.0
        z_cols, zp_cols = _dz_dshape(x, self.cubic_w), _dzp_dshape(x, self.cubic_w)
        for k in (0, 1):
            dz[6 + k], dzp[6 + k] = active[k] * z_cols[k], active[k] * zp_cols[k]
        nr2 = R2[0] + R2[2] * zp
        if self.n_cam > 8 and not self.fixed_pp:
            g1[8], dnx[8] = pc2 / view.f, nr2 / view.f
            g2[9], drb[9] = pc2 / view.f, R2[1] / view.f
        if self.focal_free is not None:
            i = self.i_focal
            g1[i], g2[i] = a * pc2, b * pc2
            dnx[i], drb[i] = a * nr2, b * R2[1]
        sp = view.spine
        w = self.cubic_w or 1.0
        zpp = (6.0 * (view.alpha + view.beta) * (x / w)
               - 2.0 * (2.0 * view.alpha + view.beta)) / w
        if sp is not None:
            d = np.abs(x - sp.x0) / sp.s_x
            e = np.exp(-d)
            zpp = zpp + sp.gamma * e / sp.s_x ** 2
            if self.spine_free is not None:
                sg = np.where(x >= sp.x0, -1.0, 1.0)
                i = self.i_gamma
                dz[i], dzp[i] = e, sg * e / sp.s_x
                dz[i + 1] = sp.gamma * e * d
                dzp[i + 1] = sg * sp.gamma * e * (d - 1.0) / sp.s_x
        g1 += ra[2] * dz
        g2 += rb[2] * dz
        m10 = rb[0] + rb[2] * zp
        det = nx * rb[1] - ra[1] * m10
        dx = (ra[1] * g2 - rb[1] * g1) / det
        dy = (m10 * g1 - nx * g2) / det
        dz += zp * dx
        dzp += zpp * dx
        dpc += R2[0] * dx + R2[1] * dy + R2[2] * dz
        dpc /= pc2
        dw = (dnx + ra[2] * dzp) / nx - dpc - zp * dzp / (1.0 + zp * zp)
        dh = drb / rb[1] - dpc
        return math.sqrt(g.weight) * np.concatenate(
            [(dw * on_x) @ g.root_w.T, (dh * on_y) @ g.root_h.T], axis=1)

    def _robust(self, r2) -> float:
        if self.huber_delta > 0.0:
            d2 = self.huber_delta * self.huber_delta
            return float(np.sum(2.0 * d2 * (np.sqrt(1.0 + r2 / d2) - 1.0)))
        return float(np.sum(r2))

    # -- cost --------------------------------------------------------------

    def __call__(self, pvec) -> float:
        return self.evaluate(pvec).cost

    def evaluate(self, pvec, near: _View | None = None) -> _View:
        """The cost at `pvec`, with all the geometry it took — which the
        Jacobian at the same point starts from. `near`: an evaluated point
        close by, where the letter cells' page points are looked for."""
        v = _View(self, pvec)
        p = v.p
        x, y = np.zeros(self.n), np.zeros(self.n)
        x[1:] = p[self.xi[1:]]
        y[1:] = p[self.yi[1:]]
        v.lines = self._project(v, x, y, self.dst_x, self.dst_y)
        r2 = v.lines[0] ** 2 + v.lines[1] ** 2
        if self.weights is not None:
            r2 = self.weights * r2
        v.lines_r2 = r2
        err = self._robust(r2)
        a = self.anchors
        if a is not None:
            v.margins = self._project(v, p[self.n_cam + a.margin],
                                      p[self.n_glob + a.span],
                                      a.dst[:, 0], a.dst[:, 1])
            v.margins_r2 = a.weight * (v.margins[0] ** 2 + v.margins[1] ** 2)
            err += self._robust(v.margins_r2)
        if self.glyphs is not None:
            v.glyphs = self._glyph(v, near.glyphs[1][4] if near is not None
                                   else None)
            r = v.glyphs[0]
            err += float(r @ r)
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
        v.cost = float(err)
        return v

    # -- normal equations --------------------------------------------------

    def linearise(self, at: _View, freeze_curl: bool = False):
        """The normal equations at the evaluated point `at`, as the blocks
        (U, g, a_i, g_y, W_Y, b_j, c_j, g_x, W_X) of the module docstring:
        one O(N) pass, valid for every step tried from there."""
        anc, starts, on_span = self.anchors, self.starts, self.on_span
        dR = at.dR()
        active = (0.0, 0.0) if freeze_curl else at.active()
        d2 = self.huber_delta ** 2
        # IRLS: Gauss-Newton on the pseudo-Huber loss is plain least squares
        # with weight dρ/d(r²); the accept test still uses the robust cost.
        w = (self.weights if self.weights is not None
             else np.ones(self.n))
        if d2 > 0.0:
            w = w / np.sqrt(1.0 + at.lines_r2 / d2)
        s_w = np.sqrt(w)
        ex, ey, geo = at.lines
        E = np.concatenate([s_w * ex, s_w * ey])
        JG, jx, jy = self.global_columns(at, geo, s_w, dR, active)
        U = JG @ JG.T
        gg = JG @ E

        # ---- per-span arrowhead blocks (origin row carries no locals) -----
        n = self.n

        def dot(u, v):
            """Per keypoint: the two image components of u·v summed."""
            uv = u * v
            return uv[..., 1:n] + uv[..., n + 1:]

        a_i = np.add.reduceat(dot(jy, jy), starts)
        g_y = np.add.reduceat(dot(jy, E), starts)
        WY = np.add.reduceat(dot(JG, jy), starts, axis=1)
        if anc is not None:
            # Margin anchors (#254): globals + the anchored span's y_i, no
            # x_ij — they add to U/g, to the span blocks a_i/g_y and to the
            # global↔span coupling WY, and nothing else.
            aex, aey, ageo = at.margins
            aw = anc.weight * np.ones(anc.n)
            if d2 > 0.0:
                aw = aw / np.sqrt(1.0 + at.margins_r2 / d2)
            a_sw = np.sqrt(aw)
            JA, ajx, ajy = self.global_columns(at, ageo, a_sw, dR, active)
            # ∂/∂x_m on that anchor's margin column.
            m, k = anc.n, np.arange(anc.n)
            JA[self.n_cam + anc.margin, k] = ajx[:m]
            JA[self.n_cam + anc.margin, m + k] = ajx[m:]
            aE = np.concatenate([a_sw * aex, a_sw * aey])
            U += JA @ JA.T
            gg += JA @ aE

            def adot(u, v):
                uv = u * v
                return (uv[..., :m] + uv[..., m:]) @ on_span

            a_i = a_i + adot(ajy, ajy)
            g_y = g_y + adot(ajy, aE)
            WY = WY + adot(JA, ajy)
        if self.glyphs is not None:
            # Letter sizes (#321): a term of the globals alone.
            gr, ggeo = at.glyphs
            gJ = self._glyph_columns(at, ggeo, dR, active)
            U += gJ @ gJ.T
            gg += gJ @ gr
        p = at.p
        # shear penalty: E += λs·p₀² → U₀₀ += λs, g₀ += λs·p₀
        U[0, 0] += self.shear_cost
        gg[0] += self.shear_cost * float(p[0])
        # yaw/roll prior, same form on rvec[1], rvec[2]
        for c in (1, 2):
            U[c, c] += self.yaw_roll_cost
            gg[c] += self.yaw_roll_cost * float(p[c])
        sf = self.spine_free
        if sf is not None:
            # sign hinge on γ and the ln-s prior (see SpineFree)
            ig = self.i_gamma
            g = float(p[ig])
            if sf.sign * g < 0.0:
                U[ig, ig] += sf.sign_cost * sf.sign * sf.sign
                gg[ig] += sf.sign_cost * sf.sign * sf.sign * g
            U[ig + 1, ig + 1] += sf.s_cost
            gg[ig + 1] += sf.s_cost * (float(p[ig + 1]) - sf.ln_s0)
        ff = self.focal_free
        if ff is not None:
            i_f = self.i_focal
            U[i_f, i_f] += ff.cost
            gg[i_f] += ff.cost * (float(p[i_f]) - ff.ln_f0)
        if self.cubic_cost > 0.0 and not freeze_curl:
            # L2 on the RAW slopes — the clamp does not gate this penalty
            # (it is what pulls a railed coefficient back inside).
            for c in (6, 7):
                U[c, c] += self.cubic_cost
                gg[c] += self.cubic_cost * float(p[c])
        return (U, gg, a_i, g_y, WY, dot(jy, jx), dot(jx, jx), dot(jx, E),
                dot(JG, jx))


class _View:
    """One parameter vector: its camera and sheet unpacked, and (after
    `Objective.evaluate`) the residuals and geometry computed there."""

    __slots__ = ("p", "obj", "R", "t", "alpha", "beta", "cx", "cy", "f",
                 "spine", "cost", "lines", "lines_r2", "margins",
                 "margins_r2", "glyphs")

    def __init__(self, obj: Objective, pvec):
        p = np.asarray(pvec, dtype=np.float64)
        self.p, self.obj = p, obj
        self.R, self.t = _rodrigues(p[0:3]), p[3:6]
        self.alpha, self.beta, self.cx, self.cy = obj.unpack_shape(p)
        self.f = obj.focal_of(p)
        self.spine = obj.spine_of(p)

    def dR(self) -> np.ndarray:
        return _rodrigues_derivatives(self.p[0:3], self.R)

    def active(self) -> tuple[float, float]:
        """dα/d(raw α), dβ/d(raw β). The clip is handled like
        autodiff-of-clamp: zero when railed. The soft one (#259),
        d(C·tanh(r/C))/dr = 1 − tanh², never is."""
        out = []
        for raw in (float(self.p[6]), float(self.p[7])):
            if self.obj.soft_clip:
                out.append(1.0 - math.tanh(raw / CURL_CLIP) ** 2)
            else:
                out.append(1.0 if -CURL_CLIP < raw < CURL_CLIP else 0.0)
        return out[0], out[1]


@dataclass
class LMResult:
    x: np.ndarray
    fun: float
    iterations: int
    evaluations: int


def _dz_dshape(x, cubic_w=None):
    """(∂z/∂α, ∂z/∂β) of the cubic (effective α, β), on x or u = x / W."""
    w = cubic_w or 1.0
    u = x / w
    u2 = u * u
    return w * ((u2 - 2.0 * u + 1.0) * u), w * (u2 * (u - 1.0))


def _dzp_dshape(x, cubic_w=None):
    """(∂z′/∂α, ∂z′/∂β) of the cubic."""
    u = x / (cubic_w or 1.0)
    return (3.0 * u - 4.0) * u + 1.0, (3.0 * u - 2.0) * u


def _skew(v) -> np.ndarray:
    a, b, c = v
    return np.array([[0.0, -c, b], [c, 0.0, -a], [-b, a, 0.0]])


def _rodrigues(rvec) -> np.ndarray:
    """Axis-angle → 3×3 rotation (same convention as cv2.Rodrigues)."""
    a, b, c = (float(v) for v in np.asarray(rvec).ravel())
    theta = math.sqrt(a * a + b * b + c * c)
    if theta < 1e-12:
        return np.eye(3)
    a, b, c = a / theta, b / theta, c / theta
    s, k = math.sin(theta), 1.0 - math.cos(theta)
    return np.array([
        [1.0 - k * (b * b + c * c), k * a * b - s * c, k * a * c + s * b],
        [k * a * b + s * c, 1.0 - k * (a * a + c * c), k * b * c - s * a],
        [k * a * c - s * b, k * b * c + s * a, 1.0 - k * (a * a + b * b)]])


def _rodrigues_derivatives(rvec, R: np.ndarray) -> np.ndarray:
    """∂R/∂rᵢ for the axis-angle vector (Gallego & Yezzi 2015, eq. 10):

        ∂R/∂rᵢ = ( rᵢ[r]ₓ + [ r × ((I−R)eᵢ) ]ₓ ) / ‖r‖² · R

    with the θ→0 limit [eᵢ]ₓ. Returns a (3, 3, 3) array indexed [i, row, col]."""
    r = [float(v) for v in np.asarray(rvec).ravel()]
    theta2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2]
    if theta2 < 1e-14:
        return np.stack([_skew(e) for e in np.eye(3)])
    M = []
    for i in range(3):
        a, b, c = (float(i == k) - float(R[k, i]) for k in range(3))   # (I − R)·eᵢ
        cr = (r[1] * c - r[2] * b, r[2] * a - r[0] * c, r[0] * b - r[1] * a)
        M.append(_skew([r[i] * r[k] + cr[k] for k in range(3)]))
    return np.stack(M) @ R / theta2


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
    # The global block: camera (n_cam) + one page-x per margin (#254).
    n_glob = objective.n_glob
    span_counts = np.asarray(objective.span_counts, dtype=int)
    nspans = span_counts.size
    if nspans == 0 or np.any(span_counts <= 0):
        raise ValueError(f"LM needs >= 1 keypoint per span, got {span_counts}")
    starts = objective.starts
    sid = np.repeat(np.arange(nspans), span_counts)

    p = np.asarray(x0, dtype=np.float64).copy()
    dim = p.size
    at = objective.evaluate(p)
    cost = at.cost
    lam = float(initial_lambda)
    rejects = 0
    evals = 1
    iters = 0
    stall = 0
    delta = np.zeros(dim)
    system = None
    # Zeroed columns (curl, a known principal point) would leave the reduced
    # system singular: these are pinned.
    pinned = ((6, 7) if freeze_curl else ()) + (
        (8, 9) if objective.fixed_pp else ())
    # Accelerate's vectorised matmul raises SPURIOUS FPE flags (divide-by-zero
    # / invalid) on perfectly finite operands — reproducible with a random
    # (8, N) @ (N, 8) product. Correctness is guarded by the explicit isfinite
    # checks below, not by the flags, so silence them for the numeric core.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
      while iters < max_iterations:
          iters += 1
          if system is None:
              system = objective.linearise(at, freeze_curl)
          U, gg, a_i, g_y, WY, b_j, c_j, g_x, WX = system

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
          tried = objective.evaluate(p_new, near=at)
          new_cost = tried.cost
          evals += 1
          if new_cost < cost:
              rel = (cost - new_cost) / max(cost, 1e-300)
              p, at, system = p_new, tried, None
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
