# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The residual straightening mesh (#276): a smooth y-only correction applied
after the sheet fit.

The sheet model (a cubic in x plus the spine term) cannot represent a lifted
corner or a bend that changes down the page, and what it cannot represent
stays bent in the output (D12: the last words before the gutter still rise).
The fit leaves that bend in its keypoints: each keypoint, traced back through
the fitted surface onto the page, sits at a page-y `y` a little off its
line's height `Y`. The mesh is a smooth field D(x, Y) fitted to those offsets
`d = y − Y`, and the remap samples the page at (X, Y + D(X, Y)) instead of
(X, Y) — so row Y of the output reads the page where line Y really lies.

It is y-only on purpose: the per-keypoint page-x is a free parameter of the
fit, so the x residual is absorbed already; the y residual is the bend.

D is a tensor cubic B-spline on a clamped knot grid over the lines' own box,
with a second-difference roughness penalty and a robust (Huber, by IRLS) fit,
and is CONSTANT outside the box (bounded extrapolation, as #252 does for the
sheet): nothing is invented above the first line or past the line ends.

It is applied only where it helps on lines it was not fitted to (`gate`):
fitted on every other line, scored on the rest, both ways. On a page the
sheet already fits, or a multi-column index whose residual is noise, it does
not pass and the stamp carries no mesh.
"""

from __future__ import annotations

import numpy as np

#: Stamp format of `ResidualMesh.as_dict`. Replay reads `replay_params
#: ["residual"]`; a stamp without the key (every stamp before #276, and every
#: page the gate refused) replays exactly as before.
STAMP_VERSION = 1


class ResidualMesh:
    """D(x, Y), page units → page-y offset. Build with `fit` or `from_dict`."""

    K = 3  # cubic

    def __init__(self, box, tx, ty, coeffs):
        self.box = tuple(float(v) for v in box)           # x0, x1, y0, y1
        self.tx = np.asarray(tx, dtype=np.float64)
        self.ty = np.asarray(ty, dtype=np.float64)
        self.nbx = len(self.tx) - self.K - 1
        self.nby = len(self.ty) - self.K - 1
        # coeffs[ix, iy]: the basis Bx_ix(x) · By_iy(Y).
        self.c = np.asarray(coeffs, dtype=np.float64).reshape(self.nbx, self.nby)

    # ── fit ──────────────────────────────────────────────────────────────
    @classmethod
    def fit(cls, x, Y, d, *, box, n=6, lam=1e-3, w=None, huber_iters=4):
        """Robust penalised least squares of D(x, Y) ≈ d.

        `n` knot intervals per axis (n + 3 basis functions), `lam` the
        roughness weight per data point (the "strength": larger = stiffer,
        a smaller correction), `w` optional per-point weights. A point
        weighted above 1 is a pin (#277): the user's target, exempt from the
        robust down-weighting the keypoints get."""
        x = np.asarray(x, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        d = np.asarray(d, dtype=np.float64)
        x0, x1, y0, y1 = (float(v) for v in box)
        k = cls.K
        tx = np.r_[[x0] * k, np.linspace(x0, x1, n + 1), [x1] * k]
        ty = np.r_[[y0] * k, np.linspace(y0, y1, n + 1), [y1] * k]
        mesh = cls((x0, x1, y0, y1), tx, ty, np.zeros((n + k) ** 2))
        A = mesh._design(x, Y)
        nb = mesh.nbx * mesh.nby
        Dx = np.diff(np.eye(mesh.nbx), 2, axis=0)
        Dy = np.diff(np.eye(mesh.nby), 2, axis=0)
        P = (np.kron(Dx.T @ Dx, np.eye(mesh.nby))
             + np.kron(np.eye(mesh.nbx), Dy.T @ Dy) + 1e-6 * np.eye(nb))
        w = np.ones_like(d) if w is None else np.asarray(w, dtype=np.float64)
        robust = w <= 1.0
        n_data = max(int(robust.sum()), 1)
        # Huber scale from the data: 3 × the median |offset|.
        delta = 3.0 * float(np.median(np.abs(d[robust]))
                            if robust.any() else 0.0) + 1e-9
        c = np.zeros(nb)
        for _ in range(huber_iters):
            r = np.abs(d - A @ c)
            W = w * np.where(robust,
                             np.minimum(1.0, delta / np.maximum(r, 1e-12)), 1.0)
            M = A.T @ (A * W[:, None]) + lam * n_data * P
            c = np.linalg.solve(M, A.T @ (W * d))
        mesh.c = c.reshape(mesh.nbx, mesh.nby)
        return mesh

    # ── evaluation ───────────────────────────────────────────────────────
    def _basis(self, v, t, lo, hi):
        from scipy.interpolate import BSpline
        v = np.clip(np.asarray(v, dtype=np.float64).ravel(), lo, hi)
        return BSpline.design_matrix(v, t, self.K).toarray()

    def _design(self, x, Y):
        x0, x1, y0, y1 = self.box
        Bx = self._basis(x, self.tx, x0, x1)
        By = self._basis(Y, self.ty, y0, y1)
        return (Bx[:, :, None] * By[:, None, :]).reshape(len(Bx), -1)

    def __call__(self, x, Y) -> np.ndarray:
        """D at scattered points (any matching shapes) → flat array."""
        x0, x1, y0, y1 = self.box
        Bx = self._basis(x, self.tx, x0, x1)
        By = self._basis(Y, self.ty, y0, y1)
        return np.einsum("ni,ij,nj->n", Bx, self.c, By)

    def grid(self, xs, ys) -> np.ndarray:
        """D on the lattice ys × xs → (len(ys), len(xs)). Separable, so a
        full remap grid costs two small basis matrices."""
        x0, x1, y0, y1 = self.box
        Bx = self._basis(xs, self.tx, x0, x1)
        By = self._basis(ys, self.ty, y0, y1)
        return By @ self.c.T @ Bx.T

    def rows(self, x, y, iters: int = 8) -> np.ndarray:
        """The output row Y (page units) where page point (x, y) lands:
        the fixed point of Y + D(x, Y) = y."""
        y = np.asarray(y, dtype=np.float64).ravel()
        Y = y.copy()
        for _ in range(iters):
            Y = y - self(x, Y)
        return Y

    # ── stamp ────────────────────────────────────────────────────────────
    def as_dict(self) -> dict:
        return {"version": STAMP_VERSION, "box": list(self.box),
                "tx": self.tx.tolist(), "ty": self.ty.tolist(),
                "coeffs": self.c.ravel().tolist()}

    @classmethod
    def from_dict(cls, d):
        """The stamped mesh, or None (no key, or a format this build does not
        know — replayed without, rather than misread)."""
        if not isinstance(d, dict) or int(d.get("version", 0)) != STAMP_VERSION:
            return None
        return cls(d["box"], d["tx"], d["ty"], d["coeffs"])


# ── the data: keypoints on the fitted page ───────────────────────────────────
def keypoints_on_page(params, dstpoints, span_counts, *, n_cam, focal,
                      spine=None, x_support=None, cubic_w=None,
                      soft_clip=False, iters: int = 8):
    """Each span keypoint traced back onto the fitted page.

    Returns `(x, y, sid)`: the page point whose projection IS the observed
    keypoint (Newton on the projection, started at the fit's own x_ij, y_i),
    and the keypoint's span index."""
    from aglaia.processors import lm_solver
    from aglaia.processors.sheet_models import project_xy_model

    p = np.asarray(params, dtype=np.float64)
    ki = lm_solver.keypoint_index(span_counts, n_cam)[1:]
    u = np.asarray(dstpoints, dtype=np.float64).reshape(-1, 2)[1:]
    x = p[ki[:, 0]].copy()
    y = p[ki[:, 1]].copy()

    def proj(x, y):
        return project_xy_model(
            np.column_stack([x, y]), p, focal_length=focal, n_cam=n_cam,
            spine=spine, x_support=x_support, cubic_w=cubic_w,
            soft_clip=soft_clip).reshape(-1, 2)

    h = 1e-5
    for _ in range(iters):
        q = proj(x, y)
        r = q - u
        jx = (proj(x + h, y) - q) / h
        jy = (proj(x, y + h) - q) / h
        det = jx[:, 0] * jy[:, 1] - jx[:, 1] * jy[:, 0]
        det = np.where(np.abs(det) > 1e-12, det, 1e-12)
        x -= (jy[:, 1] * r[:, 0] - jy[:, 0] * r[:, 1]) / det
        y -= (-jx[:, 1] * r[:, 0] + jx[:, 0] * r[:, 1]) / det
    sid = np.repeat(np.arange(len(span_counts)), [int(c) for c in span_counts])
    return x, y, sid


def _dev_rms(Y, sid) -> float:
    """RMS distance of each keypoint's output row from its line's median."""
    dev = np.empty_like(Y)
    for i in np.unique(sid):
        m = sid == i
        dev[m] = Y[m] - np.median(Y[m])
    return float(np.sqrt(np.mean(dev ** 2))) if dev.size else 0.0


def line_heights(y, sid, n_spans):
    return np.array([np.median(y[sid == i]) for i in range(n_spans)])


def gate(x, y, sid, *, lam=1e-3, n=6, min_spans=6):
    """Two-fold held-out test of the mesh → `(heldout_before,
    heldout_after)`, page-y units, or None when there are too few lines.

    The mesh is fitted on the even lines and scored on the odd ones, then
    the other way round; `before` is the same lines with no mesh. A mesh that
    only bends to the lines it was given (noise, a second column at another
    height) does not lower `after`."""
    n_spans = int(sid.max()) + 1 if sid.size else 0
    if n_spans < min_spans:
        return None
    Yi = line_heights(y, sid, n_spans)
    box = (float(x.min()), float(x.max()), float(Yi.min()), float(Yi.max()))
    if not (box[1] > box[0] and box[3] > box[2]):
        return None
    after = np.empty_like(y)
    for fold in (0, 1):
        train = sid % 2 == fold
        mesh = ResidualMesh.fit(x[train], Yi[sid][train],
                                (y - Yi[sid])[train], box=box, n=n, lam=lam)
        test = ~train
        after[test] = mesh.rows(x[test], y[test])
    return _dev_rms(y, sid), _dev_rms(after, sid)


def fit_residual(x, y, sid, *, lam=1e-3, n=6, w_pins=None, pins=None):
    """The mesh over all lines, plus optional pins: `pins` = (xp, Yp, dp)
    page-unit arrays of extra targets D(xp, Yp) = dp, weighted `w_pins`
    each. The box covers the pins too, so a pin outside the lines counts."""
    n_spans = int(sid.max()) + 1
    Yi = line_heights(y, sid, n_spans)
    X, Ys, D = x, Yi[sid], y - Yi[sid]
    W = np.ones_like(D)
    if pins is not None and len(pins[0]):
        xp, Yp, dp = (np.asarray(v, dtype=np.float64) for v in pins)
        X, Ys, D = np.r_[X, xp], np.r_[Ys, Yp], np.r_[D, dp]
        W = np.r_[W, np.full(len(xp), float(w_pins or 1.0))]
    box = (float(X.min()), float(X.max()), float(Ys.min()), float(Ys.max()))
    if not (box[1] > box[0] and box[3] > box[2]):
        return None
    return ResidualMesh.fit(X, Ys, D, box=box, n=n, lam=lam, w=W)


# ── the output frame (#277: pins are drawn on the output) ────────────────────
def output_axes(rp: dict):
    """Page x of each output column and page y of each output row of the
    dewarp a stamp describes, the mesh left out: `(page_x, page_y)`.

    The remap builds a decimated grid (`PageDewarper._sample_grid`) and
    resizes it to the output; this applies the same resize mapping to the
    grid's own page coordinates, so output pixel (u, v) shows page point
    (page_x[u], page_y[v] + D) — to well under a pixel."""
    from page_dewarp.dewarp import round_nearest_multiple

    from aglaia.processors.lm_solver import SpineCurl
    from aglaia.processors.PageDewarper import PageDewarper
    from aglaia.processors.sheet_models import arclength_x

    pw, ph = float(rp["page_dims"][0]), float(rp["page_dims"][1])
    dec = int(rp["decimate"])
    ref_h, ref_w = (int(v) for v in rp["src_shape"])
    target_h = round_nearest_multiple(
        0.5 * ph * float(rp["zoom"]) * max(ref_h, ref_w), dec)
    arc_xs, arc_s = arclength_x(
        np.asarray(rp["params"], dtype=np.float64), pw,
        spine=SpineCurl.from_dict(rp.get("spine")),
        x_support=rp.get("x_support"), cubic_w=rp.get("cubic_w"),
        soft_clip=bool(rp.get("soft_clip", False)))
    arc_s = PageDewarper._emphasise(
        arc_xs, arc_s, float(rp.get("slope_emphasis", 0.0) or 0.0))
    target_w = round_nearest_multiple(target_h * float(arc_s[-1]) / ph, dec)
    h_small, w_small = int(target_h / dec), int(target_w / dec)

    def resized(n_small, n_out):     # cv2.resize's source coordinate
        u = (np.arange(n_out) + 0.5) * n_small / n_out - 0.5
        return np.clip(u, 0.0, n_small - 1) / max(n_small - 1, 1)

    page_x = np.interp(resized(w_small, target_w) * float(arc_s[-1]),
                       arc_s, arc_xs)
    page_y = resized(h_small, target_h) * ph
    return page_x, page_y


def pins_on_page(rp: dict, pins, out_wh):
    """Pins `[[u, v_from, v_to], …]` (output px of the mesh-free dewarp:
    the content at (u, v_from) must land on row v_to) → `(x, Y, d)` targets
    D(x, Y) = d, or None when the stamp's output is not `out_wh` (the pins
    were drawn on another fit)."""
    page_x, page_y = output_axes(rp)
    if [len(page_x), len(page_y)] != [int(v) for v in out_wh]:
        return None
    p = np.asarray(pins, dtype=np.float64).reshape(-1, 3)
    cols = np.arange(len(page_x), dtype=np.float64)
    rows = np.arange(len(page_y), dtype=np.float64)
    x = np.interp(p[:, 0], cols, page_x)
    y_from = np.interp(p[:, 1], rows, page_y)
    y_to = np.interp(p[:, 2], rows, page_y)
    return x, y_to, y_from - y_to


def mesh_free_row(rp: dict, u: float, v: float) -> float:
    """The row of the mesh-free output showing what row `v` (column `u`) of
    this stamp's output shows: `v` itself without a stamped mesh. What the
    debug view turns a drag on the displayed output into (#277)."""
    mesh = ResidualMesh.from_dict(rp.get("residual"))
    if mesh is None:
        return float(v)
    page_x, page_y = output_axes(rp)
    rows = np.arange(len(page_y), dtype=np.float64)
    x = float(np.interp(u, np.arange(len(page_x), dtype=np.float64), page_x))
    Y = float(np.interp(v, rows, page_y))
    y = Y + float(mesh(np.array([x]), np.array([Y]))[0])
    return float(np.interp(y, page_y, rows))
