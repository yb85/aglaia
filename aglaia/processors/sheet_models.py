# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Sheet-surface model for PageDewarper: the cylindrical sheet.

    z(x) = (α+β)x³ − (2α+β)x² + αx        (+ an optional spine-curl term)

A generalised cylinder — every horizontal slice shares one height profile,
roots pinned at x = 0 and x = 1 — as in page-dewarp, projected through an
explicit focal length and an optional principal point (`n_cam` = 10).

The `spine` term (`lm_solver.SpineCurl`, `z += γ·exp(−|x−x₀|/s)`) puts extra
curvature exactly where a book fold puts it, with one grid-searched parameter.
It is fitted by the LM solver and must be reconstructed identically here, by
the remap and by replay.

## Retired: the twist/spline family

`sine_twist`, `bspline_twist` and `flat_spline` — Fourier-sine and clamped
cubic B-spline height profiles modulated by a linear-in-y twist gain — were
removed 2026-08. They were strictly more expressive on parameter count and
strictly worse on results. Measured over the fixture corpus (3 books, 12
pages), mean deviation of the output baselines from straight:

    cylindrical + spine curl   0.923 px      <- wins on all 12 pages
    flat_spline                1.679 px
    bspline_twist              1.648 px
    sine_twist                 1.645 px

That is consistent with their design: a fold concentrates curvature at the
spine, which one localized term captures robustly, while the global spline
families spread degrees of freedom where there is no curvature, overfit noisy
spans more easily, and are harder to optimise. Do not reintroduce them without
beating the number above on the same corpus.

This is a HARD break: a `.agl` node stamped with one of those models can no
longer be replayed (`replay_transform` raises); re-process it from source.
"""
from __future__ import annotations

import numpy as np

MODEL_CYLINDRICAL = "cylindrical"

#: Names of the retired twist/spline models, kept ONLY so that replaying an
#: old node fails with an explanation instead of silently rebuilding the page
#: against the wrong surface.
RETIRED_MODELS = ("sine_twist", "bspline_twist", "flat_spline", "spline_twist",
                  "flat-spline")

# page-dewarp's runaway-stretch guard on the cubic slopes.
CURL_CLIP = 0.5


def canonical_model(model: str | None) -> str:
    """Normalise a sheet-model name, rejecting the retired ones."""
    name = str(model or MODEL_CYLINDRICAL).lower()
    if name in RETIRED_MODELS:
        raise ValueError(
            f"sheet model {name!r} was retired in 2026-08 (it lost to the "
            f"cylindrical + spine-curl model on every page of the fixture "
            f"corpus — see the module docstring). A node stamped with it "
            f"cannot be replayed; re-process the page from source.")
    if name != MODEL_CYLINDRICAL:
        raise ValueError(f"unknown sheet model {name!r}")
    return name


def curl_slopes(alpha: float, beta: float, soft_clip: bool = False
                ) -> tuple[float, float]:
    """The cubic's effective slopes from the fitted (raw) α, β: clipped at
    ±CURL_CLIP — or, with `soft_clip` (#259), C·tanh(raw / C), which reaches
    the same bound smoothly, so a fit near it keeps a gradient instead of
    freezing on the rail. Stamps without `curl_clip: "soft"` keep the hard
    clip they were fitted with."""
    if soft_clip:
        return (float(CURL_CLIP * np.tanh(float(alpha) / CURL_CLIP)),
                float(CURL_CLIP * np.tanh(float(beta) / CURL_CLIP)))
    return (float(np.clip(alpha, -CURL_CLIP, CURL_CLIP)),
            float(np.clip(beta, -CURL_CLIP, CURL_CLIP)))


def raw_curl_slopes(alpha: float, beta: float) -> tuple[float, float]:
    """Inverse of the soft `curl_slopes`: the raw α, β whose effective slopes
    are these. The bound itself is only reached at infinity, so it maps to
    99.95 % of it."""
    def raw(v: float) -> float:
        r = float(np.clip(float(v) / CURL_CLIP, -0.9995, 0.9995))
        return float(CURL_CLIP * np.arctanh(r))
    return raw(alpha), raw(beta)


def _cubic_z(x, alpha: float, beta: float, spine=None, cubic_w=None):
    """The cubic profile. `cubic_w` (#259): the cubic in u = x / W, scaled
    by W — its zeros and its slopes α, β sit at the page edges x = 0 and
    x = W instead of at x = 0 and 1 (with W ≈ 1.2 the outer ~18 % of the page
    was extrapolated past the second root). None = the pre-#259 cubic."""
    if cubic_w:
        w = float(cubic_w)
        u = np.asarray(x, dtype=np.float64) / w
        z = w * (((alpha + beta) * u - 2.0 * alpha - beta) * u + alpha) * u
    else:
        z = ((alpha + beta) * x ** 3
             + (-2.0 * alpha - beta) * x ** 2 + alpha * x)
    if spine is not None:
        z = z + spine.z(x)
    return z


def cubic_dz(x, alpha: float, beta: float, cubic_w=None):
    """Slope of `_cubic_z` (effective α, β; no spine term)."""
    x = np.asarray(x, dtype=np.float64)
    u = x / float(cubic_w) if cubic_w else x
    return 3.0 * (alpha + beta) * u ** 2 - 2.0 * (2.0 * alpha + beta) * u + alpha


def cylindrical_dz(x, alpha: float, beta: float, spine=None,
                   x_support=None, cubic_w=None, soft_clip: bool = False):
    """Sheet slope z′(x), consistent with `cylindrical_z` (same clip, same
    spine term, same bounded continuation: constant past the support)."""
    x = np.asarray(x, dtype=np.float64)
    alpha, beta = curl_slopes(alpha, beta, soft_clip)
    if x_support is not None:
        x = np.clip(x, float(x_support[0]), float(x_support[1]))
    zp = cubic_dz(x, alpha, beta, cubic_w)
    if spine is not None:
        zp = zp + spine.dz(x)
    return zp


def cylindrical_z(x, alpha: float, beta: float, spine=None, x_support=None,
                  cubic_w=None, soft_clip: bool = False):
    """Sheet height z(x) — the cubic, plus the spine-curl term when fitted.

    `x_support = (x_lo, x_hi)` bounds the extrapolation (#252): the fitted
    profile is only trusted over the page-x range the text lines actually
    cover. Beyond it the cubic (and the spine term) extrapolate freely — a
    side column of short lines (dates, marginalia: dropped by the span-width
    filter) or a folio outside the lines gets squeezed or moved by curvature
    no line ever measured. Past each end the sheet continues along its
    TANGENT there, so the surface stays C0 and C1 at the support boundary
    (no seam in the remap) and becomes a plane outside. None = the plain
    cubic everywhere, exactly the surface pre-#252 stamps were built on."""
    x = np.asarray(x, dtype=np.float64)
    alpha, beta = curl_slopes(alpha, beta, soft_clip)
    if x_support is None:
        return _cubic_z(x, alpha, beta, spine, cubic_w)
    lo, hi = float(x_support[0]), float(x_support[1])
    xc = np.clip(x, lo, hi)
    # z(xc) + z′(xc)·(x − xc): the cubic inside (x − xc = 0), its tangent
    # line at the nearer support end outside. (α, β are already effective:
    # the slope adds the spine term without re-clipping.)
    zp = cubic_dz(xc, alpha, beta, cubic_w)
    if spine is not None:
        zp = zp + spine.dz(xc)
    return _cubic_z(xc, alpha, beta, spine, cubic_w) + zp * (x - xc)


def project_xy_model(xy_coords: np.ndarray, pvec: np.ndarray, *,
                     model: str = MODEL_CYLINDRICAL,
                     focal_length: float = 1.2,
                     n_cam: int = 8, spine=None, x_support=None,
                     cubic_w=None, soft_clip: bool = False,
                     **_legacy) -> np.ndarray:
    """Model-aware replacement for page_dewarp.projection.project_xy.

    Returns an (N, 1, 2) array of projected image points (pix2norm units).
    Focal length is explicit; cx = cy = 0 as in the library K matrix unless
    `n_cam` = 10, which reads the principal point from pvec[8:10] (#60 — it
    absorbs the projective camera the keystone homography composes).
    `spine` is the fitted `lm_solver.SpineCurl`, or None. `x_support`
    bounds the extrapolation (see `cylindrical_z`); remap / replay only.

    `**_legacy` swallows the twist-model keywords (`support`, `grading`, …)
    that pre-retirement replay stamps still carry; they described a surface
    this model does not have, and `canonical_model` has already rejected the
    stamps where they meant anything.
    """
    canonical_model(model)
    xy_coords = np.asarray(xy_coords, dtype=np.float64).reshape((-1, 2))
    x, y = xy_coords[:, 0], xy_coords[:, 1]
    z = cylindrical_z(x, pvec[6], pvec[7], spine, x_support, cubic_w=cubic_w,
                      soft_clip=soft_clip)
    return np.stack(_pinhole(x, y, z, pvec, focal_length, n_cam),
                    axis=-1).reshape((-1, 1, 2))


def project_grid_model(page_x: np.ndarray, page_y: np.ndarray,
                       pvec: np.ndarray, *, focal_length: float,
                       n_cam: int = 8, spine=None, x_support=None,
                       cubic_w=None, soft_clip: bool = False
                       ) -> tuple[np.ndarray, np.ndarray]:
    """`project_xy_model` on a lattice: columns at `page_x` (W,), rows at
    `page_y` (H, 1), or (H, W) where the rows bend. Returns the image x and y,
    (H, W) each — the same floats as point by point, but the sheet's height is
    computed once per column."""
    x = np.asarray(page_x, dtype=np.float64)
    z = cylindrical_z(x, pvec[6], pvec[7], spine, x_support, cubic_w=cubic_w,
                      soft_clip=soft_clip)
    return _pinhole(x, np.asarray(page_y, dtype=np.float64), z, pvec,
                    focal_length, n_cam)


def _pinhole(x, y, z, pvec, focal_length: float, n_cam: int):
    """The image of page points under the camera of `pvec`.

    The arithmetic of `cv2.projectPoints` without distortion, in its order —
    a stamped page must replay to the same floats. The OpenCV function also
    builds the (2N, 15) derivatives on every call, ten times the work."""
    from cv2 import Rodrigues
    R, _ = Rodrigues(np.asarray(pvec[0:3], dtype=np.float64))
    t = np.asarray(pvec[3:6], dtype=np.float64)
    # float32: the precision the camera matrix always had here
    f = float(np.float32(focal_length))
    c = [float(np.float32(pvec[8 + k])) if int(n_cam) > 8 + k else 0.0
         for k in (0, 1)]

    def axis(k):
        v = R[k, 0] * x + R[k, 1] * y
        v += R[k, 2] * z
        v += t[k]
        return v

    inv = axis(2)
    np.divide(1.0, inv, out=inv, where=inv != 0.0)
    inv[inv == 0.0] = 1.0
    out = []
    for k in (0, 1):
        v = axis(k)
        v *= inv
        v *= f
        v += c[k]
        out.append(v)
    return out[0], out[1]


def project_keypoints_model(pvec: np.ndarray, keypoint_index: np.ndarray, *,
                            model: str = MODEL_CYLINDRICAL,
                            focal_length: float = 1.2,
                            n_cam: int = 8, spine=None, cubic_w=None,
                            soft_clip: bool = False, **_legacy
                            ) -> np.ndarray:
    """Model-aware replacement for page_dewarp.keypoints.project_keypoints.

    `keypoint_index` must be built for the same `n_cam` (see
    `lm_solver.keypoint_index` — the library's helper hardcodes 8)."""
    xy_coords = np.asarray(pvec)[np.asarray(keypoint_index)]
    xy_coords[0, :] = 0
    return project_xy_model(xy_coords, pvec, model=model,
                            focal_length=focal_length, n_cam=n_cam,
                            spine=spine, cubic_w=cubic_w, soft_clip=soft_clip)


def arclength_x(params: np.ndarray, page_w: float, *,
                model: str = MODEL_CYLINDRICAL, n: int = 4096,
                spine=None, x_support=None, cubic_w=None,
                soft_clip: bool = False, **_legacy
                ) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative mid-row arc length of the sheet over x ∈ [0, page_w].

    Used to build an arc-length-uniform output x grid (paper is inextensible —
    a uniform-x remap stretches text by √(1+z′²) where the sheet is steep).
    `x_support`: the bounded surface of `cylindrical_z` (constant slope
    outside the support).
    """
    canonical_model(model)
    from aglaia.processors.geometry import dewarp_arclength_x
    return dewarp_arclength_x(params, page_w, n=n, spine=spine,
                              x_support=x_support, cubic_w=cubic_w,
                              soft_clip=soft_clip)


def get_page_dims_model(corners: np.ndarray, rough_dims, params: np.ndarray, *,
                        model: str = MODEL_CYLINDRICAL,
                        focal_length: float = 1.2,
                        n_cam: int = 8, spine=None, x_support=None,
                        cubic_w=None, soft_clip: bool = False,
                        **_legacy) -> np.ndarray:
    """Model-aware replacement for page_dewarp.image.get_page_dims.

    The library version projects the bottom-right corner through its own
    project_xy, which reads the global cfg focal and knows nothing about the
    principal point or the spine term — it would fit the output dims against
    a different surface than the one that was fitted. `x_support`: the
    bounded surface the remap will sample (`cylindrical_z`), so the output
    frame ends where THAT surface meets the crop corner."""
    from scipy.optimize import minimize

    dst_br = np.asarray(corners[2]).flatten()

    def objective(dims):
        proj = project_xy_model(
            np.asarray(dims, dtype=np.float64).reshape(1, 2), params,
            model=model, focal_length=focal_length, n_cam=n_cam, spine=spine,
            x_support=x_support, cubic_w=cubic_w, soft_clip=soft_clip)
        return float(np.sum((dst_br - proj.flatten()) ** 2))

    res = minimize(objective, np.array(rough_dims, dtype=np.float64),
                   method="Powell")
    return res.x
