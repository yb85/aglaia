# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

import os
import sys
import threading
import cv2
import numpy as np
import math
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Any, ClassVar, Dict

# CRITICAL: must be set BEFORE `import jax`. XLA reads these at backend init;
# without `platform` allocator, the worker leaks past 30 GB across distinct
# input shapes (each shape allocates its own unreleased pool buffer).
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
os.environ.setdefault("ENABLE_PJRT_COMPATIBILITY", "1")
# The slim-CUDA Linux AppImage ships only the CUDA libs the L-BFGS-B dewarp
# actually loads (cuBLAS/nvrtc/nvjitlink/cupti/nvcc/cudart) and DROPS the
# ~2.6 GB of dead weight (cuDNN/NCCL/nvshmem/cuFFT/cuSPARSE/cuSOLVER) to fit
# GitHub's 2 GiB release cap. JAX's CUDA plugin version-probes EVERY lib at
# init and, finding one absent, hard-raises and silently falls back to CPU —
# so the GPU bundle would secretly run on CPU. This bypasses that probe; the
# bundled libs are the exact pinned wheels JAX was built against, so the
# version check it skips would always have passed anyway. Source `--extra cuda`
# installs (full CUDA present) are unaffected. setdefault → user-overridable.
os.environ.setdefault("JAX_SKIP_CUDA_CONSTRAINTS_CHECK", "1")

from aglaia.tr_noop import QT_TRANSLATE_NOOP
from aglaia.processors import text_metrics as _tm
from aglaia.ImageBuffer import ImageBuffer, ImageType
from aglaia.meta_schema import MetaKind
from aglaia.processors.abstraction import AbstractImageProcessor, AbstractProcessorOption, ReplayTrait
from aglaia.processors.batching import BatchableTrait, BatchItem
from aglaia.processors import utils
from aglaia.processors.manual import manual_value, stamp_manual
from aglaia.Status import Status, flag_for_review

# Global JAX status
HAS_JAX = False
try:
    import jax
    import jax.numpy as jnp
    HAS_JAX = True
except ImportError:
    pass

def setup_jax():
    if not HAS_JAX:
        return

    # Persistent Cache Setup
    cache_dir = os.path.join(os.getcwd(), ".jax_cache")
    try:
        os.makedirs(cache_dir, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", cache_dir)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.5)
    except:
        pass  # Fallback to no-cache if dir creation fails

    # Platform allocator: buffers freed by jax.clear_caches() actually return
    # to the OS. Must be set before backend init.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
    os.environ["ENABLE_PJRT_COMPATIBILITY"] = "1"
    jax.config.update("jax_enable_x64", False)
    # NVIDIA GPUs run float32 matmuls as TF32 (19-bit mantissa) by default.
    # That reduced precision makes the L-BFGS sheet optimiser converge to a
    # different — and visibly worse — dewarp than the CPU backend, so output
    # geometry mismatches across CPU/GPU. Pin highest precision for parity.
    jax.config.update("jax_default_matmul_precision", "highest")
    # JAX Metal bindings incomplete on macOS; CUDA / CPU picked automatically.

# Import page-dewarp library components
try:
    from page_dewarp.options import Config
    from page_dewarp.optimise import optimise_params
    from page_dewarp.spans import assemble_spans, keypoints_from_samples, sample_spans
    from page_dewarp.solve import get_default_params
    from page_dewarp.mask import Mask
    from page_dewarp.options import cfg as pd_cfg
    from page_dewarp.dewarp import round_nearest_multiple, norm2pix
    from page_dewarp.keypoints import make_keypoint_index, project_keypoints
    from page_dewarp.normalisation import pix2norm
    HAS_LIBRARY = True
except ImportError:
    HAS_LIBRARY = False


from aglaia.processors.geometry import (xband_baseline_per_col, line_contours,
                                     span_bottom_series, fit_span_baseline)


def _span_step_points(span, poly, step: int) -> list[tuple[float, float]]:
    """Sample `poly` (or the legacy per-contour fallback when None) at
    the step grid over every contour of `span`. Pixel coords."""
    pts: list[tuple[float, float]] = []
    for cinfo in span:
        xmin, ymin = cinfo.rect[:2]
        ncols = cinfo.mask.shape[1] if cinfo.mask is not None else 0
        if ncols == 0:
            continue
        start = int(np.floor_divide(np.mod((ncols - 1), step), 2))
        if poly is not None:
            for x in range(start, ncols, step):
                gx = x + xmin
                pts.append((gx, float(poly(gx))))
        else:
            means = xband_baseline_per_col(cinfo.mask)
            for x in range(start, ncols, step):
                m = means[x]
                if not np.isfinite(m):
                    continue  # column was outside the x-height band
                pts.append((x + xmin, float(m) + ymin))
    return pts


def _sample_spans_xband(shape: tuple[int, int],
                        spans: list,
                        baseline_source: str = "bottom",
                        ends: list | None = None) -> list[np.ndarray]:
    """Drop-in replacement for `page_dewarp.spans.sample_spans` feeding
    robust span-level baselines instead of raw per-column ink-mass means.

    Per span: gather every contour's per-column bottom-ink y, fit one
    IRLS-Tukey cubic (`fit_span_baseline`) and sample IT at the step
    grid — descender / dash / apostrophe columns no longer drop
    keypoints, so the baseline reaches the true line ends where page
    curl is strongest. Spans too small for a robust fit fall back to
    the legacy per-contour x-height-band filter
    (`xband_baseline_per_col`), which discards outlier columns.

    `baseline_source` selects which fitted curve(s) feed the model:
      - "bottom"  — baseline only (bottom-ink fit; legacy behaviour).
      - "top"     — x-height topline only (top-ink fit; ascenders /
                    capitals rejected by the robust loss). Falls back to
                    the baseline when the topline fit fails validation.
      - "average" — midline (baseline + topline) / 2: one curve per text
                    line with both descender and ascender noise averaged
                    out. Falls back to the baseline without a topline.
      - "both"    — baseline AND topline as separate model spans —
                    doubles the vertical constraints on the sheet.

    A topline is used only if its fitted curve sits 0.3–2.5 x-heights
    above the baseline along the whole span (rejects capital-heavy lines
    where the fit locks onto cap-height).

    Output: list of `(N, 1, 2)` float32 arrays in [-1, +1] normalised
    coords, ordered top-to-bottom by mean y. When `ends` is a list it
    receives, in the same order, each line's two ends ON its fitted curve,
    in pixels: `(x_left, y_left, x_right, y_right)` — the ink extent, not
    the outermost step sample, which sits up to half a step inside (#254).
    """
    step = pd_cfg.SPAN_PX_PER_STEP
    entries: list[tuple[float, list[tuple[float, float]]]] = []
    n_top = n_fit_fail = n_sep_low = n_sep_high = 0
    for span in spans:
        xs, ys, hs = span_bottom_series(span)
        bpoly = fit_span_baseline(xs, ys, hs)
        tpoly = None
        if baseline_source != "bottom" and bpoly is not None and xs.size:
            xt, yt, ht = span_bottom_series(span, side="top")
            cand = fit_span_baseline(xt, yt, ht)
            if cand is None:
                n_fit_fail += 1
            else:
                h_med = float(np.median(hs))
                x_chk = np.linspace(float(xs.min()), float(xs.max()), 32)
                sep = bpoly(x_chk) - cand(x_chk)
                if not np.all(sep > 0.3 * h_med):
                    n_sep_low += 1
                elif not np.all(sep < 2.5 * h_med):
                    n_sep_high += 1
                else:
                    tpoly = cand
                    n_top += 1
        if baseline_source == "top":
            polys = [tpoly if tpoly is not None else bpoly]
        elif baseline_source == "average":
            if tpoly is not None:
                bp, tp = bpoly, tpoly
                polys = [lambda gx, bp=bp, tp=tp: 0.5 * (bp(gx) + tp(gx))]
            else:
                polys = [bpoly]
        elif baseline_source == "both":
            polys = [bpoly] + ([tpoly] if tpoly is not None else [])
        else:  # "bottom"
            polys = [bpoly]
        for poly in polys:
            pts = _span_step_points(span, poly, step)
            if pts:
                entries.append((float(np.mean([p[1] for p in pts])), pts,
                                _span_ends(span, poly, pts)))
    if baseline_source != "bottom":
        print(f"[PageDewarper] toplines kept={n_top}/{len(spans)} "
              f"(fit_fail={n_fit_fail} sep_low={n_sep_low} "
              f"sep_high={n_sep_high})", flush=True)
    # page_dewarp's initial-params solve assumes top-to-bottom span order.
    entries.sort(key=lambda e: e[0])
    span_points = []
    for _, pts, end in entries:
        arr = np.array(pts, dtype=np.float32).reshape((-1, 1, 2))
        span_points.append(pix2norm(shape, arr))
        if ends is not None:
            ends.append(end)
    return span_points


def _span_ends(span, poly, pts) -> tuple[float, float, float, float]:
    """The two ends of a text line on its fitted curve, pixels: the ink
    extent of the span's contours, its y read off `poly` (the outermost
    step samples when the span had no robust fit)."""
    x0 = min(float(c.rect[0]) for c in span)
    x1 = max(float(c.rect[0] + c.rect[2] - 1) for c in span)
    if poly is not None:
        return x0, float(poly(x0)), x1, float(poly(x1))
    return x0, float(pts[0][1]), x1, float(pts[-1][1])


def _margin_members(ends, tol: float, min_lines: int, min_full: int,
                    min_extent: float, min_frac: float = 0.0):
    """Which line ends sit on a justified margin (#254), as
    ``[(side, [span indices]), …]`` with side 0 = left, 1 = right.

    Per side, line ends are grouped by x (a gap > 2·tol starts a new
    group — two columns, or a hanging indent, give two groups), and each
    group is refined to the ends within `tol` of a straight line fitted
    through it: a margin is a ruling of the sheet, straight in the image.
    A group is a margin when it holds ≥ `min_lines` lines, and ≥ `min_frac`
    of all the page's lines, spanning ≥ `min_extent` px vertically (a few
    ragged ends that happen to line up, or a paragraph indent, do not). Centred and ragged ends scatter and form
    none. Then the justified-support test (the trap's full-width rule,
    #247): a margin is kept only if ≥ `min_full` of its lines also end on a
    margin of the OTHER side, so a ragged-right block contributes nothing."""
    if len(ends) < max(min_lines, 2):
        return []
    E = np.asarray(ends, dtype=np.float64)
    need = max(int(min_lines), int(np.ceil(float(min_frac) * len(E))))
    groups = []
    for side, (cx, cy) in enumerate(((0, 1), (2, 3))):
        x, y = E[:, cx], E[:, cy]
        order = np.argsort(x)
        cut = np.flatnonzero(np.diff(x[order]) > 2.0 * tol) + 1
        for g in np.split(order, cut):
            if g.size < need:
                continue
            sel = g
            for _ in range(3):
                if sel.size < 2 or np.ptp(y[sel]) <= 0:
                    break
                a, b = np.polyfit(y[sel], x[sel], 1)
                sel = g[np.abs(x[g] - (a * y[g] + b)) <= tol]
            if sel.size >= need and np.ptp(y[sel]) >= min_extent:
                groups.append((side, {int(i) for i in sel}))
    out = []
    for side, mem in groups:
        other = set().union(*[m for sd, m in groups if sd != side]) if groups else set()
        if len(mem & other) >= min_full:
            out.append((side, sorted(mem)))
    return out


def _text_mask_dpi(small_rgb: np.ndarray, pagemask: np.ndarray,
                   analysis_dpi: float, line_join_mm: float,
                   is_bw: bool = False,
                   kernel_char_mult: float = 1.5,
                   large_blob_limit: float = 0.0,
                   h_med_hint: Optional[float] = None,
                   ) -> tuple[np.ndarray, float]:
    """Build a text mask using mm-sized MORPH_CLOSE.

    Mirrors TrapezoidalCorrection's connectivity strategy: a single horizontal
    kernel for dilate + erode bridges intra-word gaps without growing blob
    bounds. Kernel width is mm × analysis DPI.

    is_bw: already binarised — just invert (text=255). Grayscale uses Otsu
    (bimodal). MEAN_C adaptive thresholding is avoided: it welds
    ascender/descender clusters into 130-px-tall blobs which TEXT_MAX_THICKNESS
    then drops wholesale.
    """
    sgray = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY)
    if is_bw:
        mask = cv2.bitwise_not(sgray)
    else:
        _, mask = cv2.threshold(sgray, 0, 255,
                                cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = np.minimum(mask, pagemask)

    # Kernel width tracks observed text scale (median char-like CC height).
    # DPI alone is brittle: a wrong-DPI input grows row-wide stripes that
    # vertically weld adjacent lines.
    #
    # The estimate comes from meta when an upstream step (the keystone
    # correction) already made it — `h_med_hint` — and from the SAME shared
    # estimator otherwise. Meta is a cache, not the only source: the pipeline
    # works without the keystone step, and the two steps cannot disagree
    # because there is one function.
    n, cc_labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    h_med = float(h_med_hint) if (h_med_hint or 0) > 0 \
        else _tm.median_char_height(stats, analysis_dpi)
    if h_med > 0:
        kw = max(9, int(round(kernel_char_mult * h_med)))
    else:
        kw = max(9, int(round(line_join_mm * analysis_dpi / 25.4)))
    # Wipe oversized blobs (table-grid lines / borders) before the morphology
    # + span detection, so they don't get chained into spurious spans. Uses
    # the cheap bounding-box area (w·h) vs (large_blob_limit × char h)².
    if large_blob_limit > 0 and h_med > 0:
        areas = (stats[:, cv2.CC_STAT_WIDTH].astype(np.int64)
                 * stats[:, cv2.CC_STAT_HEIGHT].astype(np.int64))
        thr = (large_blob_limit * h_med) ** 2
        large_ids = np.nonzero(areas > thr)[0]
        large_ids = large_ids[large_ids != 0]  # never the background label
        if large_ids.size:
            mask[np.isin(cc_labels, large_ids)] = 0

    # Break thin vertical bridges before the horizontal close — otherwise
    # adjacent text lines weld into multi-row blobs.
    vbreak = max(3, int(round(h_med / 6))) if h_med > 0 else 3
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vbreak))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, vk)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    return np.minimum(mask, pagemask), h_med

@dataclass
class DewarpOption(AbstractProcessorOption):
    max_oob: float = 400.0
    # Mask outside this margin (mm) when searching for text spans.
    page_margin_mm: float = 5.0
    dewarp_margin: float = 5.0 # margin_mm for padding
    remap_decimate: int = 4
    shear_cost: float = 40.0
    # L2 penalty λ on cubic-sheet slopes (α, β in pvec[6:8]). Default 0.0 (no
    # penalty) to match the OPTIONS spec + pipeline YAMLs — a non-zero λ
    # suppresses *real* curl on genuinely-warped pages. Phantom-curl on flat
    # inputs is handled by the divergence guard + bspline fallback instead.
    cubic_cost: float = 0.0
    focal_length: float = 1.3
    # Backend switch:
    #   auto   – LM for cylindrical; MLX (Apple Metal) → padded JAX → SciPy
    #            Powell for the spline models (LM is cylindrical-only).
    #   lm     – Levenberg-Marquardt with analytic Jacobians + Schur/arrowhead
    #            sparsity (aglaia/processors/lm_solver.py, issue #59). CPU,
    #            ~70x faster than Powell at an equal-or-better objective, and
    #            the only backend carrying the principal-point / spine-curl
    #            camera upgrades of #60. Cylindrical model only.
    #   mlx    – force MLX value+grad over JAX padded path; falls back to Powell on install error.
    #   jax    – padded JAX L-BFGS-B.
    #   powell – SciPy Powell only (safest, slowest).
    # Env overrides: AGLAIA_MLX=0 disables MLX, AGLAIA_JAX_PAD=0 disables
    # padded JAX, AGLAIA_DEWARP_LM=0 disables LM in `auto`.
    backend: str = "auto"
    # --- LM-backend camera / objective upgrades (issue #60) ----------------
    # Principal-point DOF: fit (cx, cy) alongside the pose, camera block
    # 8 -> 10. A homography composed with a perspective view of a CURLED page
    # is a general projective camera, which the centred square-pixel pinhole
    # cannot represent — measured post-TrapezoidalCorrection, this cut output
    # line curvature 7.27 -> 3.12 px with a consistent cy ~ +0.145.
    principal_point: bool = True
    # Spine-zone residual weight: ramp from `spine_weight_boost` AT the
    # binding to 1 at the far edge of the spine-side `spine_weight_zone`
    # fraction of the x-range. The spine tail is a least-squares minority, so
    # an unweighted fit under-curls there (measured 2-4 px @300dpi).
    # 1.0 (or an unresolved binding side) disables it.
    spine_weight_boost: float = 4.0
    spine_weight_zone: float = 0.25
    # Spine-localized directrix term z += gamma*exp(-|x - x_binding|/s), grid-
    # searched per page (best objective wins; 0 is always in the grid, so the
    # plain cubic can never lose). Only identifiable WITH the principal point
    # (#60: the 8-param camera absorbs the composed-camera offset into curl
    # and masks the basis term). Supplies the surface slope the arc-length
    # grid needs at the fold — the fix for horizontal compression there.
    # Empty string / "0" disables the search.
    spine_gammas: str = "0.02, 0.05, 0.10"
    spine_gamma_scale: float = 0.15
    # How γ is chosen (#256). "continuous": γ and the decay s are LM
    # parameters, fitted in ONE solve from the plain cubic's optimum and kept
    # only if they win by BIC; `spine_sign_cost` is a prior against the
    # non-physical sign (γ < 0: the gutter bulging toward the camera) and
    # `spine_s_cost` a weak prior holding ln s near ln(spine_gamma_scale·W).
    # "grid": the pre-#256 search over `spine_gammas` (fixed s, raw
    # objective wins). An empty `spine_gammas` disables both.
    spine_search: str = "continuous"
    spine_sign: float = 1.0
    spine_sign_cost: float = 4.0
    spine_s_cost: float = 1.0
    spine_gamma_max: float = 0.1
    processing_dpi: Optional[float] = 150.0
    camera_matrix: Optional[np.ndarray] = None
    camera_matrix_resolution: Optional[tuple] = None
    # DPI of the capture frame the calibration describes (px per inch on the
    # page plane). Injected with the calibration — never a user option.
    camera_dpi: float | None = None
    # Focal length from the calibration (#255), in the units the dewarp uses.
    # `focal_length` is in pix2norm units of the PADDED ANALYSIS crop
    # (2 / max(h, w)): a calibrated focal f_px of the capture frame becomes
    # 2·f_px·(analysis_dpi / camera_dpi) / max(h, w) — the crop's position does
    # not enter (a focal is a scale), the resampling and the crop size do.
    # The pre-#255 conversion used the FRAME size, 2·f_px / max(frame), ≈ 2.7×
    # too short for a one-page crop. Off by default, because the dewarp does
    # NOT see the camera: it runs after TrapezoidalCorrection, whose
    # homography leaves a general projective camera, and in that frame the
    # true focal measured WORSE than the tuned 1.3 (harness: mean 0.496 →
    # 0.58 mm at f = 3.7; glyph widths on G1–G6 too). It becomes the right
    # model once the fit runs in the camera frame (joint step, #257). LM only.
    focal_from_calibration: bool = False
    # Horizontal MORPH_CLOSE kernel for line bridging, in mm on the page.
    # Used as a fallback when text-scale auto-estimation gathers < 30
    # char-like CCs. Pixel size = mm * dpi / 25.4.
    line_join_mm: float = 4.0
    # Adaptive kernel width = kernel_char_mult × median char height.
    # Bridges intra-word + word-gap pixels into full-line spans without
    # widening so much that horizontal dilation creates row-wide stripes
    # that vertically merge adjacent lines. 1.5 (was 2.0): the kernel is sized
    # off the BODY char height, but tight smaller-text blocks (footnotes) then
    # welded into multi-line spans → their curvature was never modelled and
    # the dewarp left them bent. 1.5 separates them; welding returns ≥~1.7.
    kernel_char_mult: float = 1.5
    # Drop connected components whose bounding-box area (w×h) exceeds
    # (large_blob_limit × median char height)² before span detection — strips
    # connected table-grid lines / borders that would otherwise chain into
    # bogus spans. 0 disables.
    large_blob_limit: float = 10.0
    # TEXT_MAX_THICKNESS = thickness_char_mult × median char height.
    # ≈ ascender + x-height + descender. Single text line column-sum
    # max stays under that bound; multi-line bridged blobs exceed it
    # and get dropped at the contour-filter stage.
    thickness_char_mult: float = 3.0
    # EDGE_MAX_LENGTH = edge_max_length_char_mult × median char height.
    # Bounds the Euclidean gap between right-endpoint of cinfo A and
    # left-endpoint of cinfo B that the span-builder will link. 3 ≈
    # one wide justified word gap + safety margin. Lower = stricter
    # spans (more fragments), higher = risk of cross-line linking.
    edge_max_length_char_mult: float = 3.0
    # Floor on the span count before the sheet fit is allowed to run.
    # The number this guard was tuned for belongs to the retired Powell
    # optimizer, which wandered for OPT_MAX_ITER iterations on a noisy
    # 2-3-baseline problem, ballooned MLX/JAX memory, and usually returned
    # something worse than its input. `lm_solver` (#59/#60) does not: with
    # analytic Jacobians and the arrowhead/Schur structure it converges from
    # far fewer baselines, so the old floor was refusing pages it fits well.
    # 3 is where the cubic still has redundancy; below it a title page or a
    # figure-only spread would be fitted on nothing.
    min_spans: int = 3
    # Evidence-scaled priors (#248). `min_spans` lets 3-9 short lines fit an
    # 8-plus-DOF camera and sheet, and nothing in the objective scales with
    # how much data there is: the γ grid, `slope_emphasis` and an unpenalised
    # curl add freedom regardless, and yaw/roll are unregularised (only pitch
    # has `shear_cost`). On a sparse page (short index, title page) the fit
    # then runs away — glyphs magnified ~2×, a column squeezed to ~60 %, a
    # title arched — at a remap the OOB gate passes. A page is WEAK when it has
    # fewer than `weak_min_spans` spans, or when its spans are short: mean span
    # width below `weak_min_cover` of the keypoint x-range (two index columns,
    # centred titles). A weak page gets no γ grid, `slope_emphasis` 0,
    # `cubic_cost` = `weak_cubic_cost` and an L2 prior `weak_pose_cost` on yaw
    # and roll (the weight `shear_cost` puts on pitch). Below `flat_below_spans`
    # spans the curl is frozen at 0: the page is fitted as a flat sheet. The
    # review measured it on the prototype: horizontal scale ratio 2.65 → 1.20
    # (D09), 1.43 → 1.00 (D10), 1.63 → 1.00 (D11); no dense page is weak.
    # The priors live in the LM objective; on mlx / jax / powell only the
    # flag and the slope-emphasis switch apply. 0 / 0.0 disable each test.
    weak_min_spans: int = 10
    weak_min_cover: float = 0.45
    weak_cubic_cost: float = 2e-3
    weak_pose_cost: float = 40.0
    flat_below_spans: int = 6
    # Review flags (#249). The fit only fails on OOB, so a runaway sheet that
    # stays in bounds was reported SUCCESS. Three signals, from data the step
    # already holds, set Status.REVIEW and add a `dewarp:<check>` reason to
    # `review_reasons` (the output is unchanged):
    #   curl_railed     — |α| or |β| ≥ review_curl_rail on a WEAK page: a
    #                     few short lines drove the curl to the clip (±0.5);
    #   stretch_weak    — horizontal scale ratio jx > review_weak_stretch on
    #                     a weak page;
    #   stretch_extreme — jx > review_max_stretch on any page.
    # jx = p98 / p2 of the remap's local horizontal scale (source px per
    # output px) over the central 90 % of the output grid: ~1.0-1.15 for a
    # uniform rectification, > 1.4 for a local bulge or a squeezed column.
    # Measured on the Dec 2026 review set (cur code): with the trap gate the
    # union catches 10 of 12 real failures and none of the 6 good pages; jx
    # alone is noisy (gutter decompression and extrapolated margins inflate
    # it), hence the high threshold off weak pages. The issue also lists
    # |γ| ≥ 0.099 (γ at the grid edge) × weak; since #248 a weak page gets no
    # γ grid, so that test cannot fire and is not implemented. A hand-set
    # curl is the user's model: never flagged. Starting values — re-measure.
    review_flags: bool = True
    review_curl_rail: float = 0.45
    review_weak_stretch: float = 1.4
    review_max_stretch: float = 2.5
    # Drop spans whose total width is < this fraction of the widest span
    # in the scan. Partial baselines at page edges (footer + author line
    # + page number — none of which span the full text column) bias the
    # cubic fit toward false curvature; cutting them away leaves only
    # full-text-width lines, which carry the real warp signal.
    # Keep spans at least this fraction as wide as the widest. 0.2 keeps the
    # footnote block (short lines) so the fit's y-support reaches the bottom
    # of the page — at 0.5 footnotes were dropped, leaving them below the
    # support range where the sheet is extrapolated and fans them out
    # (book A p. 132 B). The absolute SPAN_MIN_WIDTH floor still drops tiny
    # page-number / running-head fragments. 0.0 disables the filter.
    min_span_width_ratio: float = 0.2
    # Which fitted curve(s) feed the sheet model: bottom (baselines),
    # top (x-height toplines), average (midlines), both (baseline +
    # topline as separate spans — doubles vertical constraints).
    # See _sample_spans_xband. Default "bottom": the bottom-ink baseline
    # fit alone removes binding curl cleanly; "both" over-constrains and
    # leaves residual curve on post-trapezoidal pages.
    baseline_source: str = "bottom"
    # Robust (pseudo-Huber) reprojection loss on/off. When off, plain
    # L2 regardless of huber_delta.
    use_huber: bool = True
    # Pseudo-Huber transition scale for the keypoint reprojection loss,
    # in pix2norm units (2/max(h,w) per analysis px → 0.005 ≈ 3-8 px).
    # Bounds the pull of any stray span that survived the width filter
    # (footers, captions). Applied by the LM backend (as IRLS weights) and
    # by MLX / padded JAX; the library's own Powell path keeps plain L2.
    huber_delta: float = 0.005
    # Slope-based x decompression (iOS #86): weight the output-grid measure
    # by (1+z'^2)^(k/2) so the steep, foreshortened gutter zone claims more
    # output width. 0 = the plain arc-length grid (exact pre-#70 geometry).
    # Default 1.0, matching the iOS port — device-validated there, and Yann's
    # call on the desktop. Note the local A/B metric (baseline straightness)
    # is structurally blind to this: it scores a VERTICAL property and this
    # changes only horizontal scale. Stamps written before this option carry
    # no key and replay at 0.0, i.e. exactly the surface they were fitted on.
    slope_emphasis: float = 1.0
    # Bounded extrapolation (#252). The sheet is fitted on the text lines
    # only, but the remap samples it over the whole crop: a side column of
    # short lines (dates, marginalia — dropped by min_span_width_ratio) or a
    # folio beside the lines sat where the cubic extrapolates freely, and
    # came out squeezed or moved. On: the remap uses the fitted profile only
    # over the page-x range of the spans (± support_margin) and continues it
    # along its tangent beyond (C1 at the boundary, a plane outside). Stamped
    # into replay_params as `x_support`; stamps without it replay unbounded.
    bound_extrapolation: bool = True
    # Grid multi-start (#275, LM only). The two curl seeds of #250 leave some
    # pages in a basin whose objective is 15-30x a reachable point (D12). On:
    # the sheet is also solved FROZEN at the candidate gallery's (α, β) grid,
    # the cheapest of those released, and that fit kept only if it at least
    # halves the objective and the page keeps its aspect.
    multistart_grid: bool = True
    # Margin added on each side of the spans' x-range before the tangent
    # continuation starts, as a fraction of the page width.
    support_margin: float = 0.0
    # Residual straightening mesh (#276, LM only). The sheet (cubic + spine
    # term) cannot represent a lifted corner or a bend that changes down the
    # page, so what is left after the fit stays bent (D12: the last words
    # before the gutter still rise). On: a smooth y-only field D(x, Y) is
    # fitted to the keypoints' remaining page-y offsets
    # (`residual_mesh.py`) and the remap samples the page at (X, Y + D).
    # Kept only if it straightens lines it was NOT fitted to: two-fold
    # held-out (even lines → odd, odd → even), the held-out RMS must drop by
    # `residual_min_gain` and by 0.02 mm. Measured on the Dec 2026 review
    # set before #275: D12 0.34 → 0.11 mm held-out, a second curled page
    # 0.25 → 0.06 (with #275's multi-start the sheet fits D12 at 0.05 mm and
    # the gate refuses it); every multi-column index page and the sparse
    # ones refuse it (held-out worse); G1, G4, G5, G6 refuse it (gain
    # < 25 %), G2 / G3 take it (max shift 0.65 / 0.56 mm). `residual_lambda` is the roughness weight
    # (larger = stiffer, smaller correction). Stamped as
    # `replay_params["residual"]`; a stamp without it replays as before.
    # Not applied over a hand-set curl (the user's model, and the live
    # curl preview could not show it).
    residual_mesh: bool = True
    residual_lambda: float = 1e-3
    residual_min_gain: float = 0.25
    # Justified-margin constraints (#254, LM only). A text line's end that
    # sits on a justified margin lies on a vertical line of the PAGE (a
    # ruling of the sheet); the fit otherwise only knows that each line is an
    # iso-y curve, which leaves the horizontal foreshortening weakly
    # observable. Line ends that are collinear to within `margin_tol_char` ×
    # the char height, on ≥ `margin_min_lines` lines and ≥ `margin_min_frac`
    # of the page's lines, form a margin — per
    # column, so a two-column page gets two pairs — and a margin is kept only
    # if ≥ `margin_min_full` of its lines also end on a margin of the other
    # side (justified support; centred and ragged text get none). Each kept
    # line end becomes a residual tying it to the margin's page-x, a new
    # global unknown. `margin_weight` scales those residuals; 0 disables.
    # With margins the pitch becomes observable, so its prior `shear_cost`
    # drops to `margin_shear_cost` on that page.
    # OFF by default: on the geometry harness margins cut the synthetic error
    # 0.496 → 0.402 mm (curl_pitch12 1.71 → 0.59), but on the review's real
    # pages the post-keystone frame gives mixed results (margin verticality
    # better on G1/G6, worse on D12; x-scale uniformity a little worse on
    # G1/G6) — see docs/processors.md. Enable with margin_weight: 64.
    margin_weight: float = 0.0
    margin_tol_char: float = 0.6
    margin_min_lines: int = 8
    margin_min_full: int = 5
    margin_min_frac: float = 0.3
    margin_shear_cost: float = 4.0
    # Traced evidence (#279): a text line the user traced on the dewarp's
    # input (`manual_overrides.lines`, kind "text") joins the fit as one more
    # span, its keypoints' residuals weighted by `trace_weight` — the user
    # looked, the detector did not find it, so it counts for more than one
    # detected line. LM only (the other backends take no weights).
    trace_weight: float = 8.0
    # A traced vertical edge (#280: a margin, a column rule, the page edge;
    # kind "vertical") is a margin anchor (#254) on every text line that
    # ends near it, whatever `margin_weight` says; `trace_edge_weight` is
    # their weight (64 is the setting measured for detected margins).
    trace_edge_weight: float = 64.0
    # Small geometric fixes (#259, LM only). `cubic_normalised`: the cubic
    # z = W·c(x / W), whose zeros and edge slopes α, β sit at the page edges
    # x = 0 and x = W (W = model page width ≈ 1.2) — the raw-x cubic put its
    # second root at x = 1, inside the page. `soft_clip`: α, β pass through
    # 0.5·tanh(·/0.5) instead of a hard ±0.5 clip, so a fit near the bound
    # keeps a gradient (on: no harness or page change). Both are stamped
    # (`cubic_w`, `soft_clip`); stamps
    # without them replay the raw cubic under the hard clip.
    cubic_normalised: bool = False
    soft_clip: bool = True
    # Which page edge carries the binding/gutter. auto = read the
    # PageDetector page_side meta (left page → binding right, and vice
    # versa); explicit left/right for single-page scans. Unresolvable auto
    # turns the LM spine features off for that page.
    binding_side: str = "auto"

    # UI-surfacing flag (no runtime effect): pre-ticks the
    # "Normalize character width" checkbox to surface BlobNormalizer reliance.
    norm_width: bool = False


from aglaia.processors.option_specs import _b, _e, _f, _i, _s


def _span_evidence(dstpoints, span_counts) -> tuple[int, float]:
    """How much text constrains the sheet fit (#248): the span count, and
    the mean span width as a fraction of the keypoint x-range ("cover").

    Row 0 of `dstpoints` is the page origin, not a span point. A page of
    full-width lines has cover ≈ 0.9; two index columns, or a centred title
    block, sit below 0.45 — their lines are too short to pin yaw against
    curl, however many there are."""
    counts = [int(c) for c in span_counts]
    if not counts:
        return 0, 0.0
    x = np.asarray(dstpoints, dtype=np.float64).reshape(-1, 2)[1:, 0]
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    widths = [float(np.ptp(x[a:a + k])) for a, k in zip(starts, counts)]
    x_range = float(np.ptp(x)) or 1.0
    return len(counts), float(np.mean(widths) / x_range)


def _stretch_ratio(im_x, im_y) -> float | None:
    """Non-uniformity of the remap's horizontal scale (#249): from the
    backward map (output grid → source px), the length of the x-derivative —
    source px per output px along a row — and its p98 / p2 over the central
    90 % of the grid. ~1.0-1.15 for a uniform rectification; a local bulge or
    a squeezed column reads > 1.4. Scale-free, so the decimated grid gives
    the same number as the full map. None when the grid is too small."""
    im_x = np.asarray(im_x, dtype=np.float64)
    im_y = np.asarray(im_y, dtype=np.float64)
    if im_x.ndim != 2 or im_x.shape[1] < 3:
        return None
    g = np.hypot(np.diff(im_x, axis=1), np.diff(im_y, axis=1))
    h, w = g.shape
    g = g[int(.05 * h):int(.95 * h) + 1, int(.05 * w):int(.95 * w) + 1]
    if g.size == 0:
        return None
    lo, hi = np.percentile(g, [2, 98])
    return round(float(hi / max(lo, 1e-6)), 3)


def _parse_gammas(spec) -> tuple[float, ...]:
    """Parse the `spine_gammas` option into a de-duplicated γ grid.

    Accepts a comma/space-separated string or an already-iterable of numbers.
    γ = 0 is dropped — the base (plain-cubic) fit is always run and always
    competes, so the grid only ever carries the non-zero candidates."""
    if spec is None:
        return ()
    items = (spec.replace(",", " ").split() if isinstance(spec, str)
             else list(spec))
    out: list[float] = []
    for it in items:
        try:
            g = float(it)
        except (TypeError, ValueError):
            print(f"[PageDewarper] ignoring non-numeric spine gamma {it!r}.",
                  flush=True)
            continue
        if g != 0.0 and g not in out:
            out.append(g)
    return tuple(out)


class SuppressOutput:
    """Silence the process's stdout / stderr. The streams are global, and the
    debug view solves on one thread while it prepares on another: the first
    one in swaps them, the last one out restores them. Each block restoring
    what IT had found left the process on a closed stream (#322)."""
    _lock = threading.Lock()
    _depth = 0
    _saved: ClassVar[tuple] = ()

    def __enter__(self):
        cls = SuppressOutput
        with cls._lock:
            if cls._depth == 0:
                cls._saved = (sys.stdout, sys.stderr)
                sys.stdout = open(os.devnull, 'w')
                sys.stderr = open(os.devnull, 'w')
            cls._depth += 1

    def __exit__(self, exc_type, exc_val, exc_tb):
        cls = SuppressOutput
        with cls._lock:
            cls._depth -= 1
            if cls._depth == 0:
                quiet = (sys.stdout, sys.stderr)
                sys.stdout, sys.stderr = cls._saved
                for stream in quiet:
                    stream.close()


@dataclass
class _DewarpCtx:
    """Everything the SOLVE + finish stages need, produced by
    _build_dewarp_problem. Lives within a single process() call (not pickled)."""
    img: Any
    small: Any
    pad_px: int
    is_bw: bool
    input_dpi: float
    char_h_frac: float
    orig_buffer: Any
    corners: Any
    rough_dims: Any
    span_counts: Any
    params: Any
    model_dims: Any
    dstpoints: Any
    spans: Any
    span_points: Any
    # LM path (issue #60). n_cam = camera block size (8, or 10 with the
    # principal-point DOF); binding_side = "left"/"right"/None, the page edge
    # carrying the gutter; weights = per-keypoint spine-zone residual weights;
    # spine = the winning SpineCurl of the γ grid search (None = plain cubic).
    n_cam: int = 8
    binding_side: Any = None
    weights: Any = None
    spine: Any = None
    # Manual curl (M9 #95): (alpha, beta, gamma) the user set. The sheet is
    # frozen there and only the pose is re-optimised — moving alpha alone
    # against a free pose makes the page swim, which is why iOS freezes too.
    manual_curl: Any = None
    # Filled in by process() after the solve, only for the spline RMS log.
    params_initial: Any = None
    # Evidence (#248): span count, mean span width / keypoint x-range, and
    # whether the page is WEAK, i.e. too little text to identify the full
    # camera + sheet. A weak page is fitted under priors (`_solve_lm`) and
    # remapped with `slope_emphasis` 0 — hence the per-page value here.
    # `flat` = the curl was frozen at 0 because there were fewer than
    # `flat_below_spans` spans. `cost` = the final robust reprojection cost.
    n_spans: int = 0
    span_cover: float = 1.0
    weak: bool = False
    flat: bool = False
    slope_emphasis: float = 0.0
    cost: Any = None
    # The page's focal, crop-normalised (#255): `focal_length`, or the
    # calibrated one under `focal_from_calibration`.
    focal: float = 1.3
    # Justified-margin anchors (#254): `lm_solver.MarginAnchors`, or None,
    # and the start value of each margin's page-x.
    anchors: Any = None
    # Letter sizes (#321): `lm_solver.GlyphScale`, set by PageRectifier only.
    glyphs: Any = None
    anchor_init: Any = None
    # The two sources of those anchors, (anchors, init) each: the detected
    # justified margins (automatic fit only) and the user's traced vertical
    # edges (#280, always). `_set_manual_curl` composes `anchors` from them.
    auto_anchors: Any = (None, None)
    traced_anchors: Any = (None, None)
    # The sheet's shape options (#259): the cubic's page width (None = raw
    # x) and the soft clip. Passed to every surface builder via `shape_kw`.
    cubic_w: Any = None
    soft_clip: bool = False
    # PageRectifier (#257): pvec[8:10] holds the KNOWN principal point and
    # the solver keeps it there (n_cam 10). False: the #60 free (cx, cy).
    fixed_pp: bool = False

    @property
    def shape_kw(self) -> dict:
        return {"cubic_w": self.cubic_w, "soft_clip": self.soft_clip}


class PageDewarper(AbstractImageProcessor, BatchableTrait):
    name: str = "PageDewarper"
    LABEL = QT_TRANSLATE_NOOP("ProcessingBlock", "Uncurl page")
    SUMMARY = QT_TRANSLATE_NOOP(
        "ProcessingBlock",
        "Flattens the curve of the page near the spine.")
    batcher_key = "dewarp"
    REPLAY_TRAIT = ReplayTrait.COORDINATE  # nonlinear sheet remap
    OPTION_CLASS = DewarpOption
    PROVIDES_META = frozenset({
        "char_h_frac", "success", "fallback_reason", "oob", "oob_forced",
        "dewarp_n_spans", "dewarp_weak", "dewarp_cost", "dewarp_spine_axis",
        # review flags (#249): the measured stretch, and the page's reasons
        "dewarp_jx", "review_reasons",
        # the residual mesh's held-out test and whether it was applied (#276)
        "dewarp_residual",
    })
    # page_side resolves binding_side=auto (unresolved → spine features off);
    # char_h_frac is a cache — recomputed when absent (#143).
    OPTIONAL_META = frozenset({"page_side", "char_h_frac"})
    # The sheet's curl (alpha/beta/gamma, edited as arch/tilt/γ), the
    # force flag that bypasses the guards, and the page's binding side when
    # nothing upstream resolved it (#272) — a γ needs one.
    EDITABLE: ClassVar[dict[str, MetaKind]] = {
        "curl": MetaKind.OPAQUE, "force": MetaKind.SCALAR,
        "binding_side": MetaKind.LABEL, "lines": MetaKind.OPAQUE,
        # "Straighten remaining bends" (#277): {on, lam, pins, out_wh}.
        "residual": MetaKind.OPAQUE}
    #: The camera frame a hand-set curl or a traced line belongs to: its
    #: `mode`. None = this step's own input, behind the keystone. "joint" =
    #: PageRectifier's camera fit (#322). An edit made in the other frame
    #: describes another surface, so it is dropped, not misread.
    EDIT_MODE: ClassVar[str | None] = None

    @classmethod
    def curl_tuner(cls, options, buf, meta: dict):
        """The live curl preview's solver for a stored node of this step:
        `options` the step's, `buf` its input, `meta` the node's own."""
        from aglaia.processors.curl_tuner import CurlTuner
        return CurlTuner(cls(options), buf)

    def _manual_curl(self, img_buf):
        """The page's hand-set curl, if it was made in this step's frame."""
        curl = manual_value(img_buf, "curl")
        if isinstance(curl, dict) and (curl.get("mode") or None) != self.EDIT_MODE:
            img_buf.meta.setdefault("manual_dropped", []).append("curl")
            return None
        return curl

    @classmethod
    def render_debug(cls, img, parent, meta, siblings=None):
        from aglaia.storage import debug_renderers as _dr
        return _dr._dewarp_renderer(img, parent, meta)
    _ESSENTIAL_PARAMS = ("backend", "focal_length", "principal_point")

    @classmethod
    def summary(cls, meta: dict) -> str:
        # Meta describes the page, so `fallback_reason` may be an upstream
        # step's (TrapezoidalCorrection's). Only the dewarp's own state counts:
        # its passthrough is success=False with status WARNING — the one path
        # that writes a reason; success=False otherwise is its ERROR fallback.
        parts = []
        if meta.get("success") is False:
            if (meta.get("status") == int(Status.WARNING)
                    and meta.get("fallback_reason")):
                parts.append(f"fallback: {meta['fallback_reason']}")
            else:
                parts.append("failed")
        if meta.get("oob_forced"):
            parts.append("OOB forced")
        return " · ".join(parts)
    # jax.clear_caches() cadence: per-process counter, flush every N
    # dewarps. Per-image clears defeat the padded fixed-shape compile
    # cache (issue #39); N=10 keeps residual XLA pool growth well under
    # the 3 GB watchdog cap.
    JAX_CLEAR_EVERY = 10
    _dewarps_since_clear = 0
    OPTIONS = {
        "slope_emphasis": _f(1.0, 0.0, 3.0, 0.25,
                             "Slope-based x decompression: weight the output "
                             "grid by (1+z'²)^(k/2) so the steep, "
                             "foreshortened gutter zone gets more output "
                             "width. The arc-length grid already corrects the "
                             "surface-length term; this addresses projective "
                             "foreshortening on top of it. 0 = off (exact "
                             "arc-length geometry). The effect scales with "
                             "z'², so it is negligible on a flat page and "
                             "large on a strongly curled one.", advanced=True),
        "bound_extrapolation": _b(True,
                                  "Use the fitted sheet only over the "
                                  "page-x range the text lines cover, and "
                                  "continue it along its tangent beyond. "
                                  "Without it a side column of short lines "
                                  "(dates, marginalia) or a folio outside "
                                  "the lines is squeezed or moved by "
                                  "curvature extrapolated from the cubic.",
                                  advanced=True),
        "multistart_grid": _b(True,
                              "LM only: also start the fit from a grid of "
                              "frozen curls and keep that fit if it halves "
                              "the objective without changing the page's "
                              "aspect — escapes the poor optimum some "
                              "curled pages stick in.", advanced=True),
        "support_margin": _f(0.0, 0.0, 0.5, 0.01,
                             "Bounded extrapolation: margin added on each "
                             "side of the lines' x-range before the tangent "
                             "continuation, as a fraction of the page width.",
                             advanced=True),
        "residual_mesh": _b(True,
                            "LM only: straighten the bends the sheet model "
                            "leaves (a lifted corner, a curl at the gutter "
                            "tip) with a smooth vertical correction fitted "
                            "to the text lines. Applied only where it also "
                            "straightens lines it was not fitted to."),
        "residual_lambda": _f(1e-3, 1e-5, 1e-1, 1e-4,
                              "Residual mesh stiffness: larger = smoother, "
                              "smaller correction.", advanced=True,
                              visible_when={"residual_mesh": [True]}),
        "residual_min_gain": _f(0.25, 0.0, 0.9, 0.05,
                                "Residual mesh gate: relative drop of the "
                                "held-out line RMS it must achieve.",
                                advanced=True,
                                visible_when={"residual_mesh": [True]}),
        "binding_side": _e("auto", ["auto", "left", "right"],
                           "Page edge carrying the binding. auto reads the "
                           "PageDetector page_side meta (left page of a spread "
                           "→ binding right, and vice versa); set explicitly "
                           "for single-page scans. Unresolved auto turns the "
                           "spine-zone weighting and spine-curl search off for "
                           "that page."),
        "backend": _e("auto", ["auto", "lm", "mlx", "jax", "powell"],
                      "Optimizer backend. auto = LM (cylindrical) or "
                      "MLX → padded JAX → Powell (spline models). "
                      "lm = Levenberg-Marquardt with analytic Jacobians and "
                      "Schur/arrowhead sparsity — CPU, ~70× faster than "
                      "Powell, cylindrical only. "
                      "WARNING: jax has unresolved issue on Apple hardware "
                      "(memory cache fills up); prefer MLX."),
        "principal_point": _b(True,
                              "LM only: fit the camera principal point "
                              "(cx, cy) as well as the pose. Absorbs the "
                              "projective camera that a keystone homography "
                              "composed with a curled page produces — "
                              "measured −57% output line curvature after "
                              "TrapezoidalCorrection."),
        "spine_weight_boost": _f(4.0, 1.0, 20.0, 0.5,
                                 "LM only: residual weight AT the binding, "
                                 "ramping to 1 at the edge of the spine zone. "
                                 "The spine tail is a least-squares minority, "
                                 "so an unweighted fit under-curls there. "
                                 "1 = off (also off when the binding side is "
                                 "unknown)."),
        "spine_weight_zone": _f(0.25, 0.05, 1.0, 0.05,
                                "LM only: width of the up-weighted spine zone "
                                "as a fraction of the keypoint x-range.",
                                advanced=True),
        "spine_gammas": _s("0.02, 0.05, 0.10",
                           "LM only: comma-separated γ grid for the "
                           "spine-localized curl term z += γ·exp(−|x−x_bind|/s). "
                           "Each value is fitted and the best objective wins "
                           "(γ = 0, the plain cubic, is always a candidate). "
                           "Needs principal_point to be identifiable. Empty "
                           "disables the search."),
        "spine_gamma_scale": _f(0.15, 0.02, 1.0, 0.01,
                                "LM only: decay length s of the spine curl "
                                "term, as a fraction of the model page width.",
                                advanced=True),
        "spine_search": _e("continuous", ["continuous", "grid"],
                           "LM only: how the spine term is chosen. continuous = γ "
                           "and s fitted, kept only if they win by BIC; grid = the "
                           "spine_gammas search at fixed s.", advanced=True),
        "spine_sign": _f(1.0, -1.0, 1.0, 1.0,
                         "Favoured sign of γ (+1: the valley deepens at the "
                         "binding; 0: no sign prior).", advanced=True),
        "spine_sign_cost": _f(4.0, 0.0, 100.0, 1.0,
                              "Sign prior, in BIC units for |γ| = 0.05 on the "
                              "disfavoured side.", advanced=True),
        "spine_s_cost": _f(1.0, 0.0, 100.0, 0.5,
                           "Prior holding the decay s near spine_gamma_scale·W, "
                           "BIC units per unit of ln(s/s0).", advanced=True),
        "spine_gamma_max": _f(0.1, 0.0, 1.0, 0.01,
                              "Refuse a fitted |γ| above this (a stronger spine "
                              "broke good pages).", advanced=True),
        "margin_weight": _f(0.0, 0.0, 1000.0, 4.0,
                            "LM only: weight of the justified-margin constraints "
                            "(line ends on a margin share one page-x). 0 = off; "
                            "64 is the measured setting.", advanced=True),
        "margin_tol_char": _f(0.6, 0.1, 3.0, 0.1,
                              "Line ends within this × char height of a straight "
                              "margin line belong to it.", advanced=True),
        "margin_min_lines": _i(8, 2, 100,
                               "Lines a margin needs (also ≥ margin_min_frac of "
                               "the page's lines).", advanced=True),
        "margin_min_full": _i(5, 0, 100,
                              "Lines of a margin that must also end on a margin "
                              "of the other side (justified support).",
                              advanced=True),
        "margin_min_frac": _f(0.3, 0.0, 1.0, 0.05,
                              "Fraction of the page's lines a margin needs.",
                              advanced=True),
        "margin_shear_cost": _f(4.0, 0.0, 1000.0, 1.0,
                                "Pitch prior on a page with margin constraints "
                                "(they make pitch observable).", advanced=True),
        "trace_weight": _f(8.0, 1.0, 100.0, 1.0,
                           "LM only: residual weight of a text line traced by "
                           "hand on the debug view (#279), against 1 for a "
                           "detected line.", advanced=True),
        "trace_edge_weight": _f(64.0, 0.0, 1000.0, 4.0,
                                "LM only: weight of a margin anchor from a "
                                "vertical edge traced by hand (#280).",
                                advanced=True),
        "cubic_normalised": _b(False,
                               "LM only: fit the cubic on x / page width, so "
                               "its zeros sit at the page edges (#259).",
                               advanced=True),
        "soft_clip": _b(True,
                        "LM only: soft (tanh) bound on the cubic's slopes "
                        "instead of a hard clip (#259).", advanced=True),
        "max_oob": _f(500.0, 0.0, 5000.0, 10.0,
                      "Reject the dewarp if remap goes more than this many "
                      "pixels out of bounds.", advanced=True),
        "min_spans": _i(3, 1, 50,
                        "Minimum span count to run the cubic fit. Below this, "
                        "the fit is under-constrained and passthrough is safer. "
                        "3 since the LM solver replaced Powell — it recovers a "
                        "sheet from far fewer baselines.",
                        advanced=True),
        "weak_min_spans": _i(10, 0, 100,
                             "A page with fewer spans than this is WEAK: no "
                             "spine-curl search, no slope emphasis, a small "
                             "curl prior and a yaw/roll prior, so a few short "
                             "lines cannot drive a runaway fit. 0 = never "
                             "weak by count.", advanced=True),
        "weak_min_cover": _f(0.45, 0.0, 1.0, 0.05,
                             "A page whose mean span width is below this "
                             "fraction of the text x-range is WEAK (two short "
                             "columns, centred lines). 0 = never weak by "
                             "width.", advanced=True),
        "weak_cubic_cost": _f(2e-3, 0.0, 1.0, 1e-3,
                              "LM only: cubic_cost used on a weak page.",
                              advanced=True),
        "weak_pose_cost": _f(40.0, 0.0, 1000.0, 1.0,
                             "LM only: penalty on yaw² + roll² on a weak page "
                             "(shear_cost does the same for pitch).",
                             advanced=True),
        "flat_below_spans": _i(6, 0, 50,
                               "LM only: a page with fewer spans than this is "
                               "fitted as a flat sheet (curl frozen at 0). "
                               "0 = off.", advanced=True),
        "review_flags": _b(True,
                           "Flag a doubtful fit for review (status REVIEW + "
                           "a reason in review_reasons) instead of reporting "
                           "success: curl at the clip on a weak page, or a "
                           "strongly non-uniform horizontal scale. The "
                           "output is unchanged.", advanced=True),
        "review_curl_rail": _f(0.45, 0.0, 0.5, 0.01,
                               "Review flag: |α| or |β| at or above this on a "
                               "weak page (the clip is 0.5).", advanced=True,
                               visible_when={"review_flags": [True]}),
        "review_weak_stretch": _f(1.4, 1.0, 10.0, 0.05,
                                  "Review flag: horizontal scale ratio "
                                  "(p98/p2 over the page) above this on a "
                                  "weak page.", advanced=True,
                                  visible_when={"review_flags": [True]}),
        "review_max_stretch": _f(2.5, 1.0, 20.0, 0.1,
                                 "Review flag: horizontal scale ratio above "
                                 "this on any page.", advanced=True,
                                 visible_when={"review_flags": [True]}),
        "min_span_width_ratio": _f(0.2, 0.0, 1.0, 0.05,
                                   "Drop spans whose width is less than this fraction "
                                   "of the widest span in the scan. 0 = disabled.",
                                   advanced=True),
        "baseline_source": _e("bottom", ["bottom", "top", "average", "both"],
                              "Which fitted text-line curve(s) constrain the sheet: "
                              "bottom = baselines, top = x-height toplines, "
                              "average = midlines, both = baseline + topline as "
                              "separate spans (doubles vertical constraints)."),
        "use_huber": _b(True,
                        "Robust pseudo-Huber reprojection loss — caps the pull "
                        "of stray spans (footers, captions). Off = plain L2."),
        "huber_delta": _f(0.005, 0.001, 0.05, 0.001,
                          "Pseudo-Huber transition scale (normalized units).",
                          advanced=True,
                          visible_when={"use_huber": [True]}),
        "page_margin_mm": _f(5.0, 0.0, 50.0, 1.0,
                             "Mask margin in mm — defines the page-extent rectangle "
                             "for span detection."),
        "dewarp_margin": _f(5.0, 0.0, 50.0, 1.0,
                            "Pre-dewarp white padding around the crop (mm)."),
        "remap_decimate": _i(4, 1, 64,
                             "Decimation factor for the remap grid. Lower = sharper but slower.",
                             advanced=True),
        "shear_cost": _f(40.0, 0.0, 1000.0, 1.0,
                         "Penalty on rvec[0]² (camera tilt).", advanced=True),
        "cubic_cost": _f(0.0, 0.0, 100.0, 0.1,
                         "L2 penalty on cubic slopes α, β. 0 = no penalty.",
                         advanced=True),
        "focal_length": _f(1.3, 0.5, 5.0, 0.1,
                           "Camera focal length, in units of half the padded crop's "
                           "longer side. Tuned for the post-keystone frame.",
                           advanced=True),
        "focal_from_calibration": _b(False,
                                     "LM only: use the calibrated focal, converted to this "
                                     "crop's units, instead of focal_length. Measured worse "
                                     "after TrapezoidalCorrection; see docs/calibration.md.",
                                     advanced=True),
        "line_join_mm": _f(4.0, 0.5, 20.0, 0.5,
                           "Horizontal MORPH_CLOSE kernel fallback (mm at analysis DPI). "
                           "Used when <30 char-like CCs available.", advanced=True),
        "kernel_char_mult": _f(1.5, 0.5, 6.0, 0.1,
                               "Adaptive MORPH_CLOSE kernel width = mult × median char height. "
                               "Bridges words into full-line spans."),
        "large_blob_limit": _f(10.0, 0.0, 40.0, 1.0,
                               "Drop connected components whose bounding-box area "
                               "exceeds (mult × median char height)² before span "
                               "detection — removes table-grid lines. Use 0 to disable."),
        "thickness_char_mult": _f(3.0, 1.0, 8.0, 0.1,
                                  "TEXT_MAX_THICKNESS = mult × median char height "
                                  "(3× ≈ ascender + x-height + descender + margin)."),
        "edge_max_length_char_mult": _f(3.0, 0.5, 12.0, 0.1,
                                        "EDGE_MAX_LENGTH = mult × median char height. "
                                        "Max gap between atoms the span-builder will link."),
        "processing_dpi": _f(150.0, 36.0, 300.0, 10.0,
                             "Downsample to this DPI for span analysis; full-res for the remap."),
        "norm_width": _b(False,
                         "Surface the 'Normalize character width' checkbox in the GUI (pre-ticked).",
                         advanced=True),
    }

    @classmethod
    def inject_step_options(cls, step_opts: dict, args) -> dict:
        """Inject calibration's camera_matrix only when real. Identity /
        placeholder matrices collapse focal_length to ~0.001 → Powell wanders → leak."""
        from aglaia.workers.Initializer import _is_real_calibration  # local import
        K = args.options.get("calibration", {}).get("camera_matrix")
        res = args.options.get("calibration", {}).get("camera_matrix_resolution")
        if _is_real_calibration(K):
            step_opts["camera_matrix"] = K
            step_opts["camera_matrix_resolution"] = res
        else:
            step_opts["camera_matrix"] = None
            step_opts["camera_matrix_resolution"] = None
        # The capture DPI turns the calibrated focal into crop units (#255).
        # Only a number is a DPI; "auto" / "force:N" are PDF-import settings.
        dpi = (args.options.get("general", {}) or {}).get("input_dpi")
        step_opts["camera_dpi"] = (float(dpi) if isinstance(dpi, (int, float))
                                   and not isinstance(dpi, bool) and dpi > 0
                                   else None)
        return step_opts

    @staticmethod
    def crop_focal(focal_px: float, camera_dpi: float, analysis_dpi: float,
                   analysis_hw) -> float:
        """A capture-frame focal (px) in the dewarp's units (#255): pix2norm
        of the padded analysis crop, whose scale is 2 / max(h, w). The crop
        was resampled from the frame by analysis_dpi / camera_dpi (DPI meta
        follows every resampling, so the chain of DPIfixer, PageDetector and
        the analysis downsample collapses to that ratio)."""
        h, w = int(analysis_hw[0]), int(analysis_hw[1])
        return (2.0 * float(focal_px) * float(analysis_dpi)
                / float(camera_dpi) / float(max(h, w)))

    @classmethod
    def replay_transform(cls, params, in_wh):
        """Nonlinear sheet remap → a backward sampling map. The map is
        analytic in the fitted sheet params, so the engine folds any upstream
        affine into its source coords for a single interpolation."""
        from aglaia.processors.replay_transform import SampleMapTransform
        return SampleMapTransform(
            lambda in_hw: cls._replay_sample_map(in_hw, params),
            make_coarse_map=lambda in_hw: cls._replay_sample_map(
                in_hw, params, coarse=True))

    @classmethod
    def forward_transform(cls, params, in_wh, out_wh):
        """A passthrough (gray fallback, too few spans, …) stamps no replay
        params but still returns the input PADDED on every side, so its
        coordinate meta moves by the padding. Any other case: the default."""
        if params is None and tuple(out_wh) != tuple(in_wh):
            from aglaia.processors.replay_transform import AffineTransform
            pad = (out_wh[0] - in_wh[0]) / 2.0
            return AffineTransform.translation(pad, pad, out_wh)
        return super().forward_transform(params, in_wh, out_wh)

    @staticmethod
    def _emphasise(arc_xs, arc_s, k: float):
        """Re-weight the arc-length measure by (1 + z′²)^(k/2) — "slope-based x
        decompression" (iOS #86).

        The arc-length grid corrects the SURFACE-LENGTH term: paper is
        inextensible, so sampling uniformly in x stretches text by √(1+z′²)
        where the sheet is steep. It does NOT correct projective
        foreshortening — where the page recedes steeply near the spine the
        camera sees those glyphs compressed however the surface is
        parameterised, and arc length alone gives them no extra output pixels.
        Weighting the measure lets steep regions claim proportionally more
        width.

        z′ is recovered per segment from the measure itself
        (ds/dx = √(1+z′²)), so this works for any sheet model without needing
        its derivative. k = 0 returns the input untouched — the parity path
        every already-stamped project replays through."""
        k = float(k or 0.0)
        if k <= 0.0:
            return arc_s
        ds = np.diff(arc_s)
        dx = np.abs(np.diff(arc_xs))
        zp2 = np.where(dx > 1e-12,
                       np.maximum(0.0, (ds / np.maximum(dx, 1e-12)) ** 2 - 1.0),
                       0.0)
        return np.concatenate([[0.0], np.cumsum(ds * (1.0 + zp2) ** (k / 2.0))])

    # Bounds on the scale-preserving zoom (#202). A fit that moved the page
    # height by more than this is not a scale error worth following.
    _ZOOM_MIN, _ZOOM_MAX = 0.5, 2.0

    @staticmethod
    def _scale_zoom(rough_dims, page_dims) -> float:
        """Zoom that keeps the remap at the input's pixel scale (#202).

        The output height is `0.5 * page_dims_h * zoom * max(h, w)`. The fit
        trades camera depth against page size, so the fitted `page_dims_h`
        drifts page to page (1.76 vs 2.13 on two facing pages of one book)
        while the page height measured in the image, `rough_dims_h`, does not
        (1.96 on both). With zoom 1.0 each page came out rescaled by its own
        arbitrary factor while still stamped at the input DPI. Scaling by
        `rough_h / page_h` sizes the output from the measured height instead.
        """
        rough_h, page_h = float(rough_dims[1]), float(page_dims[1])
        if not (rough_h > 0 and page_h > 0):
            return 1.0
        return float(np.clip(rough_h / page_h, PageDewarper._ZOOM_MIN,
                             PageDewarper._ZOOM_MAX))

    @staticmethod
    def _sample_grid(ref_h, ref_w, *, params, page_dims_w, page_dims_h,
                     decimate, zoom, focal, n_cam=8, spine=None,
                     slope_emphasis: float = 0.0, x_support=None,
                     cubic_w=None, soft_clip: bool = False, residual=None):
        """The arc-length-uniform backward sampling grid, shared by the
        forward remap and by replay so both build pixel-identical geometry.

        Returns ``(image_points, grid_shape, target_w, target_h, w_small,
        h_small)`` — the projected sample points (still at decimated grid
        resolution) plus the output sizing. Each caller does its own
        reshape/resize tail (their float dtypes differ at the LSB). ``ref_h,
        ref_w`` is the (padded) reference size for sizing + norm→pixel.
        ``x_support`` bounds the sheet's extrapolation (#252, see
        `sheet_models.cylindrical_z`); None = the unbounded cubic.
        ``residual`` is the straightening mesh (#276, a
        `residual_mesh.ResidualMesh`): row Y samples page-y Y + D(X, Y).
        None = no mesh, the grid every pre-#276 stamp was built on."""
        from page_dewarp.dewarp import round_nearest_multiple

        from aglaia.processors.sheet_models import arclength_x, project_grid_model
        # `page_dims` is in norm2pix units, whose scale is 0.5 * max(h, w) —
        # so the output height must be measured against the LONGER reference
        # side, not against ref_h. Upstream page-dewarp used img.shape[0]
        # here, which silently assumes a portrait crop; on a landscape one (a
        # chapter opening, a part-title, any short page whose text block is
        # wider than tall) it scaled the whole remap by ref_h / ref_w — a
        # 1289x533 page came out 520x224 while still stamped 300 dpi.
        target_h = round_nearest_multiple(
            0.5 * page_dims_h * zoom * max(ref_h, ref_w), decimate)
        # Arc-length-uniform x grid: width sized from the sheet's arc length,
        # x samples spaced uniformly in s (else the steep gutter side comes
        # out horizontally stretched by sqrt(1+z'^2)).
        arc_xs, arc_s = arclength_x(params, page_dims_w, spine=spine,
                                    x_support=x_support, cubic_w=cubic_w,
                                    soft_clip=soft_clip)
        # …and optionally weight that measure toward the steep zones, so the
        # gutter's foreshortened glyphs get output pixels of their own.
        arc_s = PageDewarper._emphasise(arc_xs, arc_s, slope_emphasis)
        arc_total = float(arc_s[-1])
        target_w = round_nearest_multiple(
            target_h * arc_total / page_dims_h, decimate)
        h_small, w_small = int(target_h / decimate), int(target_w / decimate)
        page_x = np.interp(np.linspace(0.0, arc_total, w_small), arc_s, arc_xs)
        page_y = np.linspace(0, page_dims_h, h_small)
        rows = page_y[:, None]
        if residual is not None:
            rows = rows + residual.grid(page_x, page_y)
        u, v = project_grid_model(
            page_x.astype(np.float32), rows.astype(np.float32),
            params.astype(np.float32), focal_length=focal,
            n_cam=n_cam, spine=spine, x_support=x_support, cubic_w=cubic_w,
            soft_clip=soft_clip)
        # norm2pix, in place
        scl = max(ref_h, ref_w) * 0.5
        image_points = np.empty((h_small, w_small, 2))
        for k, (axis, side) in enumerate(((u, ref_w), (v, ref_h))):
            axis *= scl
            axis += 0.5 * side
            image_points[:, :, k] = axis
        image_points = image_points.reshape((-1, 1, 2))
        return image_points, (h_small, w_small), target_w, target_h, w_small, h_small

    @staticmethod
    def _replay_sample_map(in_hw, params, coarse: bool = False):
        """Backward sampling map for a stamped dewarp step → ``(im_x, im_y,
        pad_px)``, sampling the input padded by ``pad_px`` white px on every
        side. Thin wrapper over the shared ``_sample_grid``.

        ``coarse=True`` returns the decimated grid the full map is resized
        from, plus the scale to the full output — ``(im_x, im_y, pad_px,
        scale_x, scale_y)``; what the meta carry needs (#139)."""
        from aglaia.processors.lm_solver import SpineCurl
        from aglaia.processors.residual_mesh import ResidualMesh
        from aglaia.processors.sheet_models import canonical_model

        # Raises for a node stamped with a retired twist/spline model: the
        # grid below would otherwise be built against a DIFFERENT surface
        # than the one that was fitted — a silently wrong page.
        canonical_model(params.get("sheet_model"))
        pad_px = int(params["pad_px"])
        in_h, in_w = int(in_hw[0]), int(in_hw[1])
        page_dims = np.array(params["page_dims"], dtype=np.float32)
        image_points, shp, target_w, target_h, w_small, h_small = PageDewarper._sample_grid(
            in_h + 2 * pad_px, in_w + 2 * pad_px,
            params=np.array(params["params"], dtype=np.float32),
            # page_dims_w float()-cast (arclength), page_dims_h kept raw —
            # mirrors the pre-extraction dtype mix exactly (byte-identical).
            page_dims_w=float(page_dims[0]), page_dims_h=page_dims[1],
            decimate=int(params["decimate"]), zoom=float(params["zoom"]),
            focal=float(params["focal_length"]),
            # Pre-#60 stamps carry neither key: default to the 8-param pinhole
            # with no spine term, i.e. exactly the surface they were fitted on.
            n_cam=int(params.get("camera_np", 8)),
            spine=SpineCurl.from_dict(params.get("spine")),
            # Absent on pre-#70 stamps → 0.0, i.e. the grid they were built on.
            slope_emphasis=float(params.get("slope_emphasis", 0.0) or 0.0),
            # Absent on pre-#252 stamps → None: the unbounded cubic they
            # were remapped with, so their replay stays bit-identical.
            x_support=params.get("x_support"),
            # Absent on pre-#259 stamps → the raw-x cubic, hard clip.
            cubic_w=params.get("cubic_w"),
            soft_clip=bool(params.get("soft_clip", False)),
            # Absent on pre-#276 stamps, and wherever the gate refused the
            # mesh → None: the grid without it.
            residual=ResidualMesh.from_dict(params.get("residual")))
        im_x = image_points[:, 0, 0].reshape(shp)
        im_y = image_points[:, 0, 1].reshape(shp)
        if coarse:
            return (im_x.astype(np.float32), im_y.astype(np.float32), pad_px,
                    target_w / float(w_small), target_h / float(h_small))
        im_x = cv2.resize(im_x, (target_w, target_h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        im_y = cv2.resize(im_y, (target_w, target_h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        return im_x, im_y, pad_px

    def __init__(self, options: DewarpOption):
        super().__init__(options)

        if not HAS_LIBRARY:
            raise ImportError("page-dewarp library not found. Install with: uv pip install 'page-dewarp[jax]'")

        self.use_huber = bool(getattr(options, "use_huber", True))
        self.huber_delta = (float(getattr(options, "huber_delta", 0.005))
                            if self.use_huber else 0.0)
        self.baseline_source = str(getattr(options, "baseline_source",
                                           "bottom") or "bottom").lower()
        if self.baseline_source not in ("bottom", "top", "average", "both"):
            print(f"[PageDewarper] unknown baseline_source="
                  f"{self.baseline_source!r}; falling back to 'bottom'.",
                  flush=True)
            self.baseline_source = "bottom"

        # LM camera/objective knobs (issue #60) — LM only, so they are
        # neutralised on the other backends below.
        self.slope_emphasis = max(
            float(getattr(options, "slope_emphasis", 1.0) or 0.0), 0.0)
        self.bound_extrapolation = bool(
            getattr(options, "bound_extrapolation", True))
        self.multistart_grid = bool(getattr(options, "multistart_grid", True))
        self.support_margin = max(
            float(getattr(options, "support_margin", 0.0) or 0.0), 0.0)
        self.residual_mesh = bool(getattr(options, "residual_mesh", True))
        self.residual_lambda = max(
            float(getattr(options, "residual_lambda", 1e-3) or 1e-3), 1e-6)
        self.residual_min_gain = float(
            getattr(options, "residual_min_gain", 0.25) or 0.0)
        self.binding_side = str(getattr(options, "binding_side", "auto")
                                or "auto").lower()
        if self.binding_side not in ("auto", "left", "right"):
            print(f"[PageDewarper] unknown binding_side="
                  f"{self.binding_side!r}; falling back to 'auto'.", flush=True)
            self.binding_side = "auto"
        self.principal_point = bool(getattr(options, "principal_point", True))
        self.spine_weight_boost = max(
            float(getattr(options, "spine_weight_boost", 4.0)), 1.0)
        self.spine_weight_zone = min(max(
            float(getattr(options, "spine_weight_zone", 0.25)), 1e-3), 1.0)
        self.spine_gamma_scale = max(
            float(getattr(options, "spine_gamma_scale", 0.15)), 1e-3)
        self.spine_gammas = _parse_gammas(
            getattr(options, "spine_gammas", "0.02, 0.05, 0.10"))
        self.spine_search = str(getattr(options, "spine_search", "continuous")
                                or "continuous").lower()
        if self.spine_search not in ("continuous", "grid"):
            self.spine_search = "continuous"
        self.spine_sign = float(getattr(options, "spine_sign", 1.0))
        self.spine_sign_cost = float(getattr(options, "spine_sign_cost", 4.0))
        self.spine_s_cost = float(getattr(options, "spine_s_cost", 1.0))
        self.spine_gamma_max = float(getattr(options, "spine_gamma_max", 0.1))
        self.margin_weight = max(float(getattr(options, "margin_weight", 0.0) or 0.0), 0.0)
        self.cubic_normalised = bool(getattr(options, "cubic_normalised", False))
        self.soft_clip = bool(getattr(options, "soft_clip", False))
        self.margin_tol_char = float(getattr(options, "margin_tol_char", 0.6))
        self.margin_min_lines = int(getattr(options, "margin_min_lines", 8))
        self.margin_min_full = int(getattr(options, "margin_min_full", 5))
        self.margin_min_frac = float(getattr(options, "margin_min_frac", 0.3))
        self.margin_shear_cost = float(getattr(options, "margin_shear_cost", 4.0))
        self.trace_weight = max(float(getattr(options, "trace_weight", 8.0)), 1.0)
        self.trace_edge_weight = max(
            float(getattr(options, "trace_edge_weight", 64.0)), 0.0)
        #: Last-resort mode, set only by `_retry_flat` for one page: fit pose
        #: and page dims around a FLAT sheet (curl frozen at 0). Never a user
        #: option — it is the bottom rung of the failure ladder, not a model.
        self._flat_fit = False

        # Resolve backend (auto / lm / mlx / jax / powell). Env overrides:
        # AGLAIA_MLX=0 disables MLX, AGLAIA_JAX_PAD=0 disables padded JAX,
        # AGLAIA_DEWARP_LM=0 keeps `auto` on the pre-#59 GPU chain.
        requested = str(getattr(options, "backend", "auto") or "auto").lower()
        if requested not in ("auto", "lm", "mlx", "jax", "powell"):
            print(f"[PageDewarper] unknown backend={requested!r}; "
                  f"falling back to 'auto'.", flush=True)
            requested = "auto"

        env_mlx = os.environ.get("AGLAIA_MLX")
        env_pad = os.environ.get("AGLAIA_JAX_PAD")
        env_lm = os.environ.get("AGLAIA_DEWARP_LM")
        mlx_allowed = (env_mlx is None
                       or env_mlx.lower() not in ("0", "false", "no", ""))
        pad_allowed = (env_pad is None
                       or env_pad.lower() not in ("0", "false", "no", ""))
        lm_allowed = (env_lm is None
                      or env_lm.lower() not in ("0", "false", "no", ""))

        # LM is the default (issue #59 — ~100x faster than Powell at a better
        # objective, and no JAX/MLX allocator pool to babysit).
        if requested == "lm" or (requested == "auto" and lm_allowed):
            requested = "lm"

        # Resolve to one of: "lm" | "mlx" | "jax" | "powell".
        active = "powell"
        if requested == "lm":
            active = "lm"
        elif requested == "powell" or not HAS_JAX:
            active = "powell"
        else:
            # Both auto and mlx try MLX first; jax explicitly skips it.
            try_mlx = requested in ("auto", "mlx") and mlx_allowed
            setup_jax()
            if try_mlx:
                try:
                    from aglaia.processors.page_dewarp_mlx import (
                        install as _install_mlx,
                        set_cubic_cost as _set_mlx_cubic,
                        set_huber_delta as _set_mlx_huber,
                    )
                    if _install_mlx():
                        active = "mlx"
                        _set_mlx_cubic(float(getattr(options, "cubic_cost", 0.0)))
                        _set_mlx_huber(self.huber_delta)
                        print("[PageDewarper] MLX backend active "
                              "(bypasses JAX-CPU host-pool leak).",
                              flush=True)
                    elif requested == "mlx":
                        print("[PageDewarper] MLX install returned False; "
                              "falling back to padded JAX.", flush=True)
                except Exception as e:
                    if requested == "mlx":
                        print(f"[PageDewarper] MLX install failed: {e}; "
                              "falling back to padded JAX.", flush=True)
            if active != "mlx":
                if pad_allowed:
                    try:
                        from aglaia.processors.page_dewarp_padded import (
                            install as _install_pad,
                            set_cubic_cost as _set_pad_cubic,
                            set_huber_delta as _set_pad_huber,
                        )
                        _install_pad()
                        _set_pad_cubic(float(getattr(options, "cubic_cost", 0.0)))
                        _set_pad_huber(self.huber_delta)
                        active = "jax"
                    except Exception as e:
                        print(f"[PageDewarper] padded JAX install failed: "
                              f"{e}; falling back to Powell.", flush=True)
                        active = "powell"
                else:
                    active = "jax"  # raw, unpadded JAX
        self.backend = active
        if active != "lm":
            # The #60 camera upgrades live in the LM assembly only — the
            # MLX/JAX/Powell objectives are the plain 8-param pinhole.
            self.margin_weight = 0.0
            self.cubic_normalised = self.soft_clip = False
            self.principal_point = False
            self.spine_weight_boost = 1.0
            self.spine_gammas = ()
        self.use_jax = active in ("mlx", "jax")
        self.uses_gpu = False
        if self.use_jax:
            try:
                self.uses_gpu = jax.default_backend() != "cpu"
            except Exception:
                self.uses_gpu = False
        
        self.max_oob = options.max_oob
        self.page_margin_mm = options.page_margin_mm
        self.dewarp_margin = options.dewarp_margin
        self.processing_dpi = options.processing_dpi
        self.line_join_mm = options.line_join_mm
        self.kernel_char_mult = float(getattr(options, "kernel_char_mult", 1.5))
        self.large_blob_limit = float(getattr(options, "large_blob_limit", 10.0))
        self.thickness_char_mult = float(getattr(options, "thickness_char_mult", 3.0))
        self.edge_max_length_char_mult = float(
            getattr(options, "edge_max_length_char_mult", 3.0))
        self.min_spans = int(getattr(options, "min_spans", 3))
        self.min_span_width_ratio = float(
            getattr(options, "min_span_width_ratio", 0.0))
        self.cubic_cost = float(getattr(options, "cubic_cost", 0.0))
        # Weak-page rule and its priors (#248) — see DewarpOption.
        self.weak_min_spans = int(getattr(options, "weak_min_spans", 10))
        self.weak_min_cover = float(getattr(options, "weak_min_cover", 0.45))
        self.weak_cubic_cost = float(getattr(options, "weak_cubic_cost", 2e-3))
        self.weak_pose_cost = float(getattr(options, "weak_pose_cost", 40.0))
        self.flat_below_spans = int(getattr(options, "flat_below_spans", 6))
        # Review flags (#249) — see DewarpOption.
        self.review_flags = bool(getattr(options, "review_flags", True))
        self.review_curl_rail = float(getattr(options, "review_curl_rail", 0.45))
        self.review_weak_stretch = float(getattr(options, "review_weak_stretch", 1.4))
        self.review_max_stretch = float(getattr(options, "review_max_stretch", 2.5))

        # page-dewarp Config: silence library prints; output sizing is driven
        # by the per-scan remap math below, not the library canvas.
        self.cfg = Config()
        self.cfg.DEBUG_LEVEL = 0
        self.cfg.OUTPUT_DPI = 300
        self.cfg.REMAP_DECIMATE = options.remap_decimate
        self.cfg.SHEAR_COST = options.shear_cost
        
        # Powell = SciPy fallback; JAX L-BFGS-B only when use_jax.
        if self.use_jax:
            self.cfg.OPT_METHOD = "L-BFGS-B"
            try:
                self.cfg.DEVICE = jax.default_backend()
            except Exception:
                self.cfg.DEVICE = "cpu"
        else:
            self.cfg.OPT_METHOD = "Powell"
        # Cap optimizer iterations — 8-param cubic sheet converges <100 iters;
        # cap only bites on a degenerate objective. (Library default: 600_000.)
        self.cfg.OPT_MAX_ITER = 2000

        # Focal length (#255). `focal_length` is the crop-normalised focal of
        # every page; with `focal_from_calibration` (LM only) a real
        # calibration replaces it per page, converted by `crop_focal` in
        # `_build_dewarp_problem`. The pre-#255 code converted it here with the
        # FRAME size — wrong units — and built a `self.K` nothing read.
        self.focal_length = float(options.focal_length)
        self.cfg.FOCAL_LENGTH = self.focal_length
        self._calib_focal_px = None
        K = options.camera_matrix
        cam_dpi = getattr(options, "camera_dpi", None)
        if (bool(getattr(options, "focal_from_calibration", False))
                and self.backend == "lm" and K is not None and cam_dpi):
            K = np.asarray(K, dtype=np.float64)
            self._calib_focal_px = float((K[0, 0] + K[1, 1]) / 2.0)
            self._camera_dpi = float(cam_dpi)

    def _page_focal(self, analysis_dpi: float, analysis_hw) -> float:
        """The page's focal, crop-normalised (#255): the option, or the
        calibrated focal in this crop's units. PageRectifier (#257) puts its
        focal prior here, so the solvePnP start already uses it."""
        if self._calib_focal_px is not None:
            return self.crop_focal(self._calib_focal_px, self._camera_dpi,
                                   analysis_dpi, analysis_hw)
        return self.focal_length

    def resize_to_analysis(self, src, current_dpi, is_bw: bool = False):
        # INTER_NEAREST on BW preserves the 0/255 histogram — INTER_AREA would
        # introduce gray values that MORPH_CLOSE bridges into welded lines.
        interp = cv2.INTER_NEAREST if is_bw else cv2.INTER_AREA
        if self.processing_dpi and self.processing_dpi < current_dpi:
            scale = self.processing_dpi / current_dpi
            new_w = int(src.shape[1] * scale)
            new_h = int(src.shape[0] * scale)
            return cv2.resize(src, (new_w, new_h), interpolation=interp)
        return src

    # Page-dims sanity bound. Normalised page dims are O(1–2); a fit that
    # diverges (e.g. cubic_cost=0 cylindrical on a strongly-curved page)
    # blows this up to 1e6+ and then crashes the arc-length remap.
    _PAGE_DIM_SANE = 50.0

    def _retry_without_spine(self, img_buf, orig_buffer):
        """An LM fit whose remap blew the OOB gate — re-run this page with the
        spine-curl grid off (plain cubic) before giving up to the gray
        fallback. Returns None when there is nothing to back off to.

        The γ grid keeps the candidate with the lowest objective, and the
        objective does not see this pathology: on one fixture page γ = −0.10
        (the grid edge) scored BELOW γ = 0 while producing a remap that blew
        the gate. Backing off to the plain cubic costs ~125 ms and recovers the
        page.

        The iOS port retries on Powell here instead, which is right on a
        platform where Powell is ~540 ms. On the desktop it is 25-80 s per
        page — 100× more — and the chain drops a page whose step outlives the
        run (see #64), so a Powell retry loses the very page it is meant to
        save. Measured: Powell retry 25.4 s, γ = 0 retry 0.125 s, both
        recovering the page."""
        if self.backend != "lm" or not self.spine_gammas:
            return None
        saved = self.spine_gammas
        print("[PageDewarper] LM fit rejected (out of bounds) — retrying this "
              "page with the spine-curl term off.", flush=True)
        self.spine_gammas = ()
        img_buf.buffer = orig_buffer
        try:
            return self.process(img_buf)
        finally:
            self.spine_gammas = saved

    def _retry_flat(self, img_buf, orig_buffer):
        """Last rung: re-run this page with the curl frozen at zero.

        The rung above (`_retry_without_spine`) fixes the failure the γ grid
        can cause. It does not fix a curl that runs away on its own — the
        objective has a near-flat curl/pose valley and LM can park a shape DOF
        on the ±0.5 clamp at a competitive objective but a wild remap (the
        iOS port reaches for Powell here; on the desktop that costs 25-80 s,
        see `_retry_without_spine`). A zero-curl surface cannot produce that
        remap at all, so this rung always has an answer.

        The page comes out perspective- and pose-corrected but NOT
        curl-corrected — worse than a good fit, much better than the grayscale
        passthrough it replaces. ~6 ms. Returns None when already flat."""
        if self.backend != "lm" or self._flat_fit:
            return None
        print("[PageDewarper] still out of bounds — falling back to a flat "
              "(zero-curl) fit for this page.", flush=True)
        self._flat_fit = True
        img_buf.buffer = orig_buffer
        try:
            return self.process(img_buf)
        finally:
            self._flat_fit = False

    def _resolve_binding_side(self, img_buf: ImageBuffer,
                              warn: bool = False) -> str | None:
        """Which page edge carries the binding/gutter: "left", "right" or
        None when it cannot be resolved.

        `binding_side=auto` reads the PageDetector `page_side` meta stamped on
        2-page spreads — the LEFT page of a spread is bound on its RIGHT edge,
        and vice versa. Single-page scans have no such meta and need the
        option set explicitly. The meta has to survive the intervening steps:
        TrapezoidalCorrection returns a fresh buffer and dropped it until
        2026-08, which silently disabled every feature gated on this."""
        # A per-page binding side the user set (#272) wins over the option
        # and the meta: on a single-page capture `page_side` is absent, and a
        # hand-set γ had nowhere to go. It moves the spine weights, the curl
        # seeds and the γ grid exactly as `binding_side=left|right` would.
        manual = str(manual_value(img_buf, "binding_side") or "").lower()
        if manual in ("left", "right"):
            stamp_manual(img_buf, "binding_side")
            return manual
        side = self.binding_side
        if side in ("left", "right"):
            return side
        ps = str(img_buf.meta.get("page_side") or "").lower()
        side = {"left": "right", "right": "left"}.get(ps)
        if side is None and warn:
            print("[PageDewarper] no page_side meta and binding_side=auto — "
                  "spine-zone weighting / spine curl off for this page (set "
                  "binding_side explicitly for single-page scans).",
                  flush=True)
        return side

    def process(self, img_buf: ImageBuffer) -> ImageBuffer:
        """
        Dewarp using JAX-accelerated cubic sheet model.
        Modifies img_buf in-place.

        Structured as build -> solve (inline) -> finish. Geometry/IO is
        byte-identical to the pre-split version (golden-hash verified); only
        the code layout changed so the optimiser SOLVE is isolated.
        """
        # Unified debug dumps go through self.debug_save (see AbstractImageProcessor).
        ctx, early_buf = self._build_dewarp_problem(img_buf)
        if early_buf is not None:
            return early_buf

        from aglaia.processors import sheet_models

        small = ctx.small
        span_counts = ctx.span_counts
        dstpoints = ctx.dstpoints
        params = ctx.params

        # DEBUG: Spans Overlay
        if self.debug_enabled():
            dbg_0 = small.copy()
            overlay = np.zeros_like(small)
            colors = [(255,0,0), (0,255,0), (0,0,255), (255,255,0), (0,255,255), (255,0,255), (200,100,0), (0,100,200)]
            for i, span in enumerate(ctx.spans):
                color = colors[i % len(colors)]
                for cinfo in span:
                    cv2.drawContours(overlay, [cinfo.contour], -1, color, -1)
            cv2.addWeighted(overlay, 0.4, dbg_0, 0.6, 0, dbg_0)
            # Every fitted model line (with baseline_source="both" a
            # span contributes baseline AND topline as separate
            # entries) — span_points are pix2norm'd, map back.
            for j, sp in enumerate(ctx.span_points):
                pts_px = norm2pix(small.shape, sp, False)
                pts_px = pts_px.reshape(-1, 2).astype(np.int32)
                cv2.polylines(dbg_0, [pts_px], False,
                              colors[j % len(colors)], 2)
            self.debug_save(dbg_0, "0_spans", img_buf)

            # Debug Points Helper
            from aglaia.processors.lm_solver import keypoint_index

            def draw_points(img, pvec):
                ki = keypoint_index(span_counts, ctx.n_cam)
                ppts = sheet_models.project_keypoints_model(
                    np.asarray(pvec, dtype=np.float64).copy(), ki,
                    focal_length=ctx.focal,
                    n_cam=ctx.n_cam, spine=ctx.spine, **ctx.shape_kw)
                res = img.copy()
                for pt in ppts:
                    cv2.circle(res, (int(pt[0,0]), int(pt[0,1])), 3, (255, 0, 0), -1)
                for pt in dstpoints:
                    cv2.circle(res, (int(pt[0,0]), int(pt[0,1])), 2, (0, 0, 255), -1)
                return res

            res_1 = np.hstack([draw_points(small, params), small])
            self.debug_save(res_1, "1_initial", img_buf)

        # 4. JAX Optimization
        params_initial = params.copy()

        try:
            with SuppressOutput():
                if self.backend == "lm":
                    params = self._solve_lm(ctx)
                else:
                    params = optimise_params("dewarp", small, dstpoints, span_counts, params, self.cfg.DEBUG_LEVEL)
        finally:
            # Drop per-shape compiled programs every N dewarps. The
            # padded backend always traces on one fixed shape, so a
            # per-image clear would force a pointless re-trace/compile
            # (~0.3-1 s) on every page; the residual XLA pool growth
            # only needs an occasional flush to stay under the 3 GB
            # watchdog cap.
            if self.use_jax:
                PageDewarper._dewarps_since_clear += 1
                if PageDewarper._dewarps_since_clear >= PageDewarper.JAX_CLEAR_EVERY:
                    PageDewarper._dewarps_since_clear = 0
                    try:
                        jax.clear_caches()
                    except Exception:
                        pass
            # MLX clings to its allocator pool across calls (unified
            # memory). After ~10 dewarps the per-worker phys_footprint
            # hits the 3 GB watchdog cap → SIGKILL → scan dropped.
            # clear_pool() frees the Metal buffers (the actual leak)
            # but keeps the compiled value_and_grad closure so the
            # next page skips re-tracing.
            if self.backend == "mlx":
                try:
                    from aglaia.processors.page_dewarp_mlx import (
                        clear_pool as _mlx_clear_pool,
                    )
                    _mlx_clear_pool()
                except Exception:
                    pass
                # Optional JAX device-memory profile dump (env-gated).
                # View with `pprof --web <file.prof>`.
                _prof_dir = os.environ.get("AGLAIA_JAX_PROFILE_DIR")
                if _prof_dir:
                    try:
                        import time as _t
                        os.makedirs(_prof_dir, exist_ok=True)
                        _path = os.path.join(
                            _prof_dir,
                            f"dewarp_pid{os.getpid()}_{int(_t.time()*1000)}.prof",
                        )
                        jax.profiler.save_device_memory_profile(_path)
                    except Exception as e:
                        print(f"[PageDewarper] jax memory profile dump failed: {e}",
                              flush=True)

        # Polish pass for Powell only — MLX/padded-JAX fold cubic_cost into
        # their main pass. For Powell we re-optimise the 8 global params
        # (rvec+tvec+α+β); per-span y/x stay frozen at lib's optimum.
        if self.cubic_cost > 0.0 and self.backend == "powell":
            from scipy.optimize import minimize
            kpidx = make_keypoint_index(span_counts)
            target_pts = dstpoints.reshape((-1, 2))
            shear_w = float(self.cfg.SHEAR_COST)
            lam = float(self.cubic_cost)
            full = np.asarray(params, dtype=np.float64).copy()
            head0 = full[:8].copy()

            def _cubic_obj(head):
                full[:8] = head
                ppts = project_keypoints(full, kpidx).reshape((-1, 2))
                err = float(np.sum((ppts - target_pts) ** 2))
                err += shear_w * float(head[0]) ** 2
                err += lam * (float(head[6]) ** 2 + float(head[7]) ** 2)
                return err

            try:
                with SuppressOutput():
                    polish = minimize(
                        _cubic_obj, head0, method="Powell",
                        options={"maxiter": 2000,
                                 "xtol": 1e-6, "ftol": 1e-7},
                    )
                full[:8] = polish.x
                params = full.astype(np.float32)
            except Exception as e:
                print(f"[PageDewarper] cubic polish failed: {e}; "
                      "keeping lib params.", flush=True)

        if self.debug_enabled():
            res_2 = np.hstack([draw_points(small, params_initial), draw_points(small, params)])
            self.debug_save(res_2, "2_optimized", img_buf)

        ctx.params_initial = params_initial
        return self._finish_dewarp(img_buf, params, ctx)

    # ── BatchableTrait: split the SOLVE out so the chain can batch it on the
    # GPU (see aglaia/processors/batching.py + dewarp_batcher.py). to_request ==
    # the build half, apply_result == the finish half; in between, the chain
    # (or a test) runs the optimiser via the DewarpBatcher. The inline process()
    # above is unchanged — this is a parallel entry for the batched path.
    def make_batcher(self):
        from aglaia.processors.dewarp_batcher import DewarpBatcher
        return DewarpBatcher(cubic_cost=self.cubic_cost,
                             huber=self.huber_delta)

    def to_request(self, img_buf: ImageBuffer):
        """Build the dewarp problem and return a BatchItem, or None when this
        page isn't batchable (non-JAX backend, a build short-circuit, or over
        the largest bucket) — the caller then solves it inline. The build
        context is stashed on the buffer for apply_result to finish from."""
        # Only the padded-JAX path has a batched solver; Powell/MLX solve inline.
        if self.backend != "jax":
            return None
        import time as _t
        _t0 = _t.perf_counter()
        # This path bypasses run(), so it takes the meta-carry snapshot itself
        # (#139) and applies it to whatever it finally hands back.
        snap = self.carry_snapshot(img_buf)
        ctx, early_buf = self._build_dewarp_problem(img_buf)
        # Build (CPU) is one of the three parts of a batched dewarp's time; the
        # chain sums build + solve (GPU) + remap (CPU) for the step's timing.
        img_buf.meta["_dewarp_build_ms"] = (_t.perf_counter() - _t0) * 1000.0
        if early_buf is not None:
            # Passthrough / degenerate page: nothing to optimise. Stash the
            # finished buffer so apply_result can hand it straight back.
            img_buf.meta["_dewarp_early"] = self.carry_meta(snap, early_buf)
            return None
        payload = {
            "dstpoints": ctx.dstpoints,
            "keypoint_index": make_keypoint_index(ctx.span_counts),
            "params": ctx.params,
            "model_dims": ctx.model_dims,
        }
        bucket = self.make_batcher().bucket_key_for(payload)
        if bucket is None:
            # Over the largest bucket → the chain solves it inline through
            # run(), which builds again: hand it back unpadded, or it is
            # padded twice and its coordinate meta lands one pad off.
            img_buf.buffer = ctx.orig_buffer
            return None
        img_buf.meta["_dewarp_ctx"] = ctx     # local resume state (never sent)
        img_buf.meta["_dewarp_carry"] = snap  # likewise, for apply_result
        return BatchItem(bucket_key=bucket, payload=payload)

    def apply_result(self, img_buf: ImageBuffer, result):
        """Finish the dewarp from the solved param vector (the remap half),
        returning the output ImageBuffer exactly as inline process() would."""
        ctx = img_buf.meta.pop("_dewarp_ctx")
        snap = img_buf.meta.pop("_dewarp_carry", None)
        result = np.asarray(result)
        return self.carry_meta(snap, self._finish_dewarp(img_buf, result, ctx))

    # Deterministic curl seeds (#250), keyed by the binding side (the page
    # edge carrying the gutter). The cold seed cubic_slopes = [0, 0] is a flat
    # local optimum some pages early-exit at (morales-slim 163b, Powell era:
    # branch A fitted curl ≈ 0.18, branch B stayed flat), so a second start
    # "curled toward the spine" lifts the optimiser into the curled basin.
    # This replaces a worker-local ring of recent same-side fits (June 2026),
    # whose seed depended on which worker had solved which pages before and in
    # what order: re-running one page alone (#211 reprocess), with another
    # worker count or in another order could change its curl (D12: γ 0.05 in
    # the run, none alone). The values are the corpus medians of the solved
    # (α, β) per page side (7,516 pages, Dec 2026 review), i.e. what that
    # ring's median converged to on a typical book — fixed, so the output of a
    # page depends on the page alone.
    _CURL_SEEDS = {
        "right": (0.04, 0.16),    # left page of a spread, gutter on its right
        "left": (-0.25, 0.08),    # right page, gutter on its left
    }

    def _curl_seeds(self, params, binding_side) -> list:
        """The initial states of the solve, in a fixed order: the flat seed
        (`params` as built, curl 0), then — when the binding side is known —
        the same pose and keypoints with the curl seeded toward the spine.
        Only the global shape (params[6:8]) differs; pose and per-span
        keypoints stay page-specific. The LM path solves from each and keeps
        the lowest robust cost (a tie keeps the earlier, i.e. flat); the
        single-start backends take the last one."""
        seeds = [params]
        curl = self._CURL_SEEDS.get(binding_side)
        if curl is not None:
            curled = params.copy()
            curled[6:8] = np.asarray(curl, dtype=params.dtype)
            seeds.append(curled)
        return seeds

    def _build_dewarp_problem(self, img_buf: ImageBuffer):
        """Build the dewarp optimisation problem: padding, page mask, text
        mask, span assembly/filtering, default params, support ranges,
        flat-spline state and dstpoints — plus the lib_cfg / spline-backend
        side effects. Returns ``(ctx, None)`` to proceed, or ``(None,
        early_buf)`` for the passthrough / gray-fallback short circuits that
        process() returns verbatim."""
        # Snapshot the pre-padding buffer so a diverged cylindrical fit
        # can be retried cleanly with the stable bspline model (see
        # `_fallback_to_bspline`). copyMakeBorder below returns a NEW array,
        # so this reference stays valid.
        _orig_buffer = img_buf.buffer

        # 0. Padding
        input_dpi = img_buf.dpi
        pad_px = int(math.ceil(input_dpi * (self.dewarp_margin / 25.4)))
        img_buf.buffer = cv2.copyMakeBorder(
            img_buf.buffer,
            pad_px, pad_px, pad_px, pad_px,
            cv2.BORDER_CONSTANT,
            value=[255, 255, 255]
        )
        # Coordinate meta (roi, erase, …) is NOT touched here: the base class
        # carries it through `forward_transform` after the step — the remap's
        # own grid on success, the pad translation on a padded passthrough.

        is_bw = img_buf.type == ImageType.BW
        img = img_buf.buffer
        # Downsample first, convert the small result to RGB: to_rgb() on a
        # 12 MP gray frame would allocate a 36 MB full-res copy only to be
        # resized away (analysis-only path; output buffer untouched).
        small = self.resize_to_analysis(img, input_dpi, is_bw=is_bw)
        small = utils.to_rgb(small)
        # 1. Page Extents/Mask
        h, w = small.shape[:2]
        pagemask = np.zeros((h, w), dtype=np.uint8)

        # Calculate margin relative to active resolution
        analysis_dpi = input_dpi * (w / img.shape[1])
        mx = int(self.page_margin_mm * (analysis_dpi / 25.4) / 2)
        my = mx

        cv2.rectangle(pagemask, (mx, my), (w-mx, h-my), 255, -1)
        page_outline = np.array([[mx, my], [mx, h-my], [w-mx, h-my], [w-mx, my]])

        # 2. Extract Contours and Spans (DPI-aware text mask).
        text_mask, h_med = _text_mask_dpi(
            small, pagemask, analysis_dpi, self.line_join_mm, is_bw=is_bw,
            kernel_char_mult=self.kernel_char_mult,
            large_blob_limit=self.large_blob_limit,
            h_med_hint=_tm.cached_char_height(img_buf.meta, small.shape[0]))
        # Text scale relative to the analysis image (dimensionless), stamped
        # into the output meta as "char_h_frac" for downstream steps.
        char_h_frac = _tm.char_h_frac(h_med, small.shape[0])

        # Tie span-filter bounds to h_med (DPI fallback if char-scale unknown):
        # library defaults drop spans on warped lines or wide inter-word gaps.
        saved = {k: getattr(pd_cfg, k) for k in (
            "TEXT_MAX_THICKNESS", "TEXT_MIN_WIDTH", "TEXT_MIN_HEIGHT",
            "EDGE_MAX_LENGTH", "EDGE_MAX_OVERLAP", "EDGE_MAX_ANGLE",
            "SPAN_MIN_WIDTH",
        )}
        if h_med > 0:
            # Limits in fractions/multiples of median char height — DPI-independent.
            pd_cfg.TEXT_MAX_THICKNESS = max(10, int(round(
                self.thickness_char_mult * h_med)))
            pd_cfg.TEXT_MIN_WIDTH = max(8, int(round(0.5 * h_med)))
            pd_cfg.TEXT_MIN_HEIGHT = max(2, int(round(0.5 * h_med)))
            pd_cfg.EDGE_MAX_LENGTH = max(20, int(round(
                self.edge_max_length_char_mult * h_med)))
            pd_cfg.EDGE_MAX_OVERLAP = max(2.0, 0.1 * h_med)
            # 10× char height ≈ 5 words — shorter spans starve the cubic fit.
            pd_cfg.SPAN_MIN_WIDTH = max(30, int(round(10.0 * h_med)))
        else:
            pd_cfg.TEXT_MAX_THICKNESS = max(10, int(round(analysis_dpi * 0.25)))
            pd_cfg.TEXT_MIN_WIDTH = max(8, int(round(analysis_dpi * 0.10)))
            pd_cfg.TEXT_MIN_HEIGHT = max(2, int(round(analysis_dpi * 0.01)))
            pd_cfg.EDGE_MAX_LENGTH = max(100, int(round(analysis_dpi * 0.5)))
            pd_cfg.EDGE_MAX_OVERLAP = max(2.0, analysis_dpi * 0.02)
            pd_cfg.SPAN_MIN_WIDTH = max(30, w // 20)
        pd_cfg.EDGE_MAX_ANGLE = 7.5
        try:
            cinfo_list = line_contours(text_mask)
            spans = assemble_spans("dewarp", small, pagemask, cinfo_list)
            if self.debug_enabled():
                widths = [int(getattr(c, "local_xrng", (0, 0))[1] -
                              getattr(c, "local_xrng", (0, 0))[0])
                          for c in cinfo_list]
                print(f"[PageDewarper] dewarp_branch={img_buf.branch_label} "
                      f"cinfos={len(cinfo_list)} spans={len(spans)} "
                      f"span_counts={[len(s) for s in spans]} "
                      f"SPAN_MIN_WIDTH={pd_cfg.SPAN_MIN_WIDTH} "
                      f"cinfo_widths sample={widths[:10]}", flush=True)

            if len(spans) < 3:
                # Fall back to "line" mask (rule-detection morphology) for sparse text.
                mask_obj = Mask("dewarp", small, pagemask, "line")
                cinfo_list_line = mask_obj.contours()
                spans2 = assemble_spans("dewarp", small, pagemask, cinfo_list_line)
                if len(spans2) > len(spans):
                    spans = spans2
                    cinfo_list = cinfo_list_line

            # Drop partial-width spans (page-number / footer fragments) —
            # they bias the cubic fit toward false curvature.
            if self.min_span_width_ratio > 0.0 and spans:
                def _sp_w(sp):
                    xs: list[float] = []
                    for c in sp:
                        xs.extend(c.local_xrng)
                    return max(xs) - min(xs) if xs else 0.0
                widths = [_sp_w(s) for s in spans]
                w_max = max(widths)
                w_thr = self.min_span_width_ratio * w_max
                kept = [s for s, w in zip(spans, widths) if w >= w_thr]
                if self.debug_enabled():
                    print(f"[PageDewarper] span width filter: "
                          f"max={w_max:.0f}px thr={w_thr:.0f}px "
                          f"kept={len(kept)}/{len(spans)}", flush=True)
                spans = kept

            if self.debug_enabled():
                # (a) text_mask after threshold + line-join MORPH_CLOSE.
                self.debug_save(text_mask, "0a_text_mask", img_buf)
                # (b) contours returned by line_contours after TEXT_MIN_WIDTH /
                # TEXT_MIN_HEIGHT / TEXT_MAX_THICKNESS filters — missing body
                # lines here means filters too tight or text_mask didn't capture.
                vis_cinfo = small.copy()
                for ci in cinfo_list:
                    x, y, w_b, h_b = ci.rect
                    cv2.rectangle(vis_cinfo, (x, y), (x + w_b, y + h_b),
                                  (0, 200, 0), 1)
                cv2.putText(vis_cinfo,
                            f"cinfos={len(cinfo_list)} "
                            f"TEXT_MIN_W={pd_cfg.TEXT_MIN_WIDTH} "
                            f"H={pd_cfg.TEXT_MIN_HEIGHT} "
                            f"MAX_THICK={pd_cfg.TEXT_MAX_THICKNESS}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 200, 0), 1)
                self.debug_save(vis_cinfo, "0b_contours_kept", img_buf)
                # (c) contours that made it into spans — diff vs (b) shows
                # what assemble_spans dropped (EDGE_MAX_ANGLE / OVERLAP / SPAN_MIN_WIDTH).
                in_span_ids = set()
                for span in spans:
                    for ci in span:
                        in_span_ids.add(id(ci))
                vis_diff = small.copy()
                for ci in cinfo_list:
                    x, y, w_b, h_b = ci.rect
                    col = (0, 200, 0) if id(ci) in in_span_ids else (0, 0, 255)
                    cv2.rectangle(vis_diff, (x, y), (x + w_b, y + h_b),
                                  col, 1)
                cv2.putText(vis_diff,
                            f"in_spans={len(in_span_ids)}/{len(cinfo_list)} "
                            f"SPAN_MIN_W={pd_cfg.SPAN_MIN_WIDTH} "
                            f"EDGE_ANGLE={pd_cfg.EDGE_MAX_ANGLE} "
                            f"OVERLAP={pd_cfg.EDGE_MAX_OVERLAP}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 0, 255), 1)
                self.debug_save(vis_diff, "0c_contours_kept_vs_spanned", img_buf)
        finally:
            for k, v in saved.items():
                setattr(pd_cfg, k, v)

        # Lines the user traced (#279/#280), in this step's input frame.
        traced = self._traced_lines(img_buf, _orig_buffer.shape)
        n_text = len(traced["text"])
        success = True
        if len(spans) + n_text < 1:
            success = False

        # Coward check: skip dewarp when the cubic-sheet model has too little
        # vertical extent to fit (chapter-end pages, figures, captions).
        coward_skip = False

        # "Force dewarp" (M9 #101): the user has looked at this page and says
        # to fit it anyway. Both guards below are right by default and both
        # are sometimes wrong — a sparse page whose few spans are perfectly
        # good, a wide fit the OOB gate reads as runaway. Forcing is per page
        # and stamped, never a default.
        forced = bool(manual_value(img_buf, "force") or False)
        if forced:
            stamp_manual(img_buf, "force")

        # Span-count guard: under-constrained fits (title pages, figure crops)
        # let the optimiser wander OPT_MAX_ITER iters and balloon memory.
        if success and not forced and len(spans) + n_text < self.min_spans:
            coward_skip = True
            img_buf.meta["fallback_reason"] = (
                f"too few spans ({len(spans) + n_text} < {self.min_spans})"
            )
        if success and not coward_skip:
            # Stamp our config into the library's global cfg for the
            # WHOLE geometry path. This used to be scoped to the
            # optimise call and restored right after — solvePnP init
            # (get_default_params), get_page_dims and the remap
            # project_xy then silently read the library default
            # FOCAL_LENGTH=1.2 while the params had been fitted at 1.3
            # (or the calibrated value): systematic projection mismatch.
            # No restore — nothing else reads page_dewarp's cfg, and
            # every process() call re-stamps its own values.
            # The page's focal (#255): the option, or the calibrated focal
            # in this crop's units. Set before the stamp below, because the
            # solvePnP initialisation (get_default_params) reads it there.
            focal = self._page_focal(analysis_dpi, small.shape[:2])
            self.cfg.FOCAL_LENGTH = focal
            from page_dewarp.options import cfg as lib_cfg
            for k in self.cfg.__struct_fields__:
                setattr(lib_cfg, k, getattr(self.cfg, k))

            # 3. Sampling and Optimization
            # x-height-band sampler avoids ascender/descender bias in samples.
            span_ends: list = []
            span_points = _sample_spans_xband(small.shape, spans,
                                              baseline_source=self.baseline_source,
                                              ends=span_ends)
            # Traced text lines (#279) go LAST: the detected spans keep their
            # indices, which `span_ends` and the margin anchors refer to.
            text_spans = [sp for sp in (
                self._trace_span(pts, pad_px, small.shape, img.shape)
                for pts in traced["text"]) if sp is not None]
            span_points = span_points + text_spans
            corners, ycoords, xcoords = keypoints_from_samples("dewarp", small, pagemask, page_outline, span_points)
            rough_dims, span_counts, params = get_default_params(corners, ycoords, xcoords)
            span_counts = [len(xc) for xc in xcoords]
            params = params.astype(np.float32)
            # Model page dims: the spline parameterisation needs (W, H)
            # at FIT time — rough dims are all we have before
            # get_page_dims. Stored in replay_params so replay rebuilds
            # the identical surface.
            model_dims = (float(rough_dims[0]), float(rough_dims[1]))
            # Which page edge carries the binding, for the LM spine features.
            binding_side = self._resolve_binding_side(img_buf)
            # Principal-point DOF (#60): (cx, cy) are inserted right after
            # α/β, so the camera block grows 8 -> 10 and every span/keypoint
            # index shifts with it. Only the LM path understands that
            # layout — the library's make_keypoint_index hardcodes 8.
            n_cam = 10 if (self.backend == "lm" and self.principal_point) else 8
            if n_cam > 8:
                params = np.concatenate(
                    [params[:8], np.zeros(2, dtype=params.dtype), params[8:]])
            # Curl seed (#250). LM keeps the flat seed here and multi-starts
            # from `_curl_seeds` in `_solve_lm`; the single-start backends
            # (Powell / MLX / padded JAX, inline AND batched — both read
            # ctx.params) take the spine-curled seed directly, which escapes
            # the flat-[0,0] local optimum that leaves some pages undewarped.
            if self.backend != "lm":
                params = self._curl_seeds(params, binding_side)[-1]
            dstpoints = np.vstack((corners[0].reshape((1, 1, 2)),) + tuple(span_points)).astype(np.float32)

            # Spine-zone residual weights (#60): the binding-side tail is a
            # least-squares minority, so an unweighted fit under-curls there.
            weights = None
            if self.backend == "lm" and binding_side is not None:
                from aglaia.processors.lm_solver import spine_weights
                weights = spine_weights(
                    dstpoints.reshape((-1, 2))[:, 0],
                    self.spine_weight_boost, self.spine_weight_zone,
                    spine_right=(binding_side == "right"))
            n_traced = int(sum(len(sp) for sp in text_spans))
            if self.backend == "lm" and n_traced and self.trace_weight > 1.0:
                weights = (np.ones(len(dstpoints)) if weights is None
                           else np.asarray(weights, dtype=np.float64).copy())
                weights[-n_traced:] *= self.trace_weight

            manual_curl = self._manual_curl(img_buf)
            n_spans, cover = _span_evidence(dstpoints, span_counts)

            ctx = _DewarpCtx(
                n_spans=n_spans, span_cover=cover,
                n_cam=n_cam, binding_side=binding_side, weights=weights,
                focal=float(focal),
                img=img, small=small, pad_px=pad_px, is_bw=is_bw,
                input_dpi=input_dpi, char_h_frac=char_h_frac,
                orig_buffer=_orig_buffer,
                corners=corners, rough_dims=rough_dims,
                span_counts=span_counts, params=params, model_dims=model_dims,
                dstpoints=dstpoints, spans=spans, span_points=span_points)
            ctx.soft_clip = self.backend == "lm" and self.soft_clip
            if self.backend == "lm" and (manual_curl is None
                                         or self.EDIT_MODE is not None):
                ctx.auto_anchors = self._margin_anchors(
                    span_ends, h_med, small.shape, params, n_cam, span_counts)
            if self.backend == "lm" and traced["vertical"]:
                ctx.traced_anchors = self._edge_anchors(
                    traced["vertical"], span_ends, pad_px, small.shape,
                    img.shape, params, n_cam, span_counts)
            self._set_manual_curl(ctx, manual_curl)
            return ctx, None

        if coward_skip:
            # Passthrough: keep input pixels as-is, mark fallback in meta.
            img_buf.meta["success"] = False
            img_buf.meta["status"] = int(Status.WARNING)
            return None, img_buf

        # len(spans) < 1 → ERROR gray fallback (the old not-success path).
        # The OOB not-success case is handled separately in _finish_dewarp.
        img_buf.buffer = img_buf.to_gray()
        img_buf.type = ImageType.GRAY
        img_buf.meta["success"] = False
        img_buf.meta["status"] = int(Status.ERROR)
        return None, img_buf

    #: What a traced line is, by `kind` (#279/#280).
    _TRACE_KINDS = ("text", "vertical")

    def _traced_lines(self, img_buf, frame_hw) -> dict:
        """The page's traced lines (`manual_overrides.lines`), by kind, as
        ``(N, 2)`` arrays in this step's input pixels. Each line carries the
        `frame_wh` it was drawn on and is dropped (noted in
        ``meta["manual_dropped"]``) on a frame of another size, like any
        spatial override. Honoured lines are stamped ``manual: lines``."""
        out: dict = {k: [] for k in self._TRACE_KINDS}
        lines = manual_value(img_buf, "lines")
        if not isinstance(lines, list):
            return out
        h, w = int(frame_hw[0]), int(frame_hw[1])
        dropped = False
        for ln in lines:
            try:
                kind = str(ln.get("kind"))
                pts = np.asarray(ln.get("pts"), dtype=np.float64).reshape(-1, 2)
                fwh = ln.get("frame_wh")
                if ((ln.get("mode") or None) != self.EDIT_MODE
                        or (fwh and (int(fwh[0]), int(fwh[1])) != (w, h))):
                    dropped = True
                    continue
            except (AttributeError, TypeError, ValueError):
                continue
            if kind in out and len(pts) >= 2 and np.all(np.isfinite(pts)):
                out[kind].append(pts)
        if dropped:
            img_buf.meta.setdefault("manual_dropped", []).append("lines")
        if any(out.values()):
            stamp_manual(img_buf, "lines")
        return out

    @staticmethod
    def _trace_span(pts, pad_px, small_shape, img_shape):
        """A traced text line as one more span (#279): the polyline, from
        input pixels to the analysis image, resampled every
        `SPAN_PX_PER_STEP` along its length as the detected spans are, in
        pix2norm units — or None when too short to say anything."""
        k = small_shape[1] / float(img_shape[1])
        q = (np.asarray(pts, dtype=np.float64) + pad_px) * k
        seg = np.hypot(*np.diff(q, axis=0).T)
        arc = np.r_[0.0, np.cumsum(seg)]
        step = float(pd_cfg.SPAN_PX_PER_STEP)
        if arc[-1] < 2.0 * step:
            return None
        t = np.arange(0.5 * step, arc[-1], step)
        res = np.column_stack([np.interp(t, arc, q[:, 0]),
                               np.interp(t, arc, q[:, 1])])
        res = res[np.argsort(res[:, 0])]
        return pix2norm(small_shape, res.astype(np.float32).reshape((-1, 1, 2)))

    def _set_manual_curl(self, ctx, manual_curl) -> None:
        """Pose the problem for `manual_curl` (None = the automatic fit): the
        evidence priors, the cubic's width and the margin anchors all depend
        on it. The live curl tuner calls this per solve, so it poses exactly
        the problem a rerun with that curl would."""
        ctx.manual_curl = manual_curl
        # Evidence-scaled priors (#248). A hand-set curl is the user's
        # model, not an estimate — it is left alone.
        ctx.weak = manual_curl is None and self._sparse(ctx)
        ctx.slope_emphasis = 0.0 if ctx.weak else self.slope_emphasis
        # A hand-set curl was picked on the surface its page was stamped
        # with; keep that cubic unless it says otherwise.
        ctx.cubic_w = None
        if self.backend == "lm" and self.cubic_normalised and (
                manual_curl is None or (isinstance(manual_curl, dict)
                                        and manual_curl.get("cubic_w"))):
            ctx.cubic_w = float(ctx.model_dims[0])
        # Detected margin anchors (#254) only steer the automatic fit; the
        # user's traced edges (#280) steer every fit.
        ctx.anchors, ctx.anchor_init = self._merge_anchors(
            (None, None) if manual_curl is not None else ctx.auto_anchors,
            ctx.traced_anchors)

    def _sparse(self, ctx) -> bool:
        """Too little text to identify the full camera + sheet (#248)."""
        return (ctx.n_spans < self.weak_min_spans
                or ctx.span_cover < self.weak_min_cover)

    def _manual_sheet(self, ctx):
        """(alpha, beta, gamma, SpineCurl or None) of the hand-set curl, or
        None when it cannot be read."""
        try:
            alpha = float(ctx.manual_curl.get("alpha", 0.0))
            beta = float(ctx.manual_curl.get("beta", 0.0))
            gamma = float(ctx.manual_curl.get("gamma", 0.0) or 0.0)
        except (AttributeError, TypeError, ValueError):
            return None
        axis = self._spine_axis(ctx)
        spine = None
        if gamma and axis is not None:
            from aglaia.processors.lm_solver import SpineCurl
            spine = SpineCurl(gamma, axis["s_x"], axis["x0"])
        return alpha, beta, gamma, spine

    @staticmethod
    def _merge_anchors(a, b):
        """Two (MarginAnchors, init) pairs as one; either may be (None, _).
        Margin indices of `b` follow those of `a`; weights become per
        anchor."""
        if a[0] is None or b[0] is None:
            return a if b[0] is None else b
        from aglaia.processors.lm_solver import MarginAnchors
        A, B = a[0], b[0]
        w = np.r_[np.broadcast_to(np.asarray(A.weight, float), (A.n,)),
                  np.broadcast_to(np.asarray(B.weight, float), (B.n,))]
        return (MarginAnchors(np.r_[A.span, B.span],
                              np.r_[A.margin, B.margin + A.n_margin],
                              np.vstack([A.dst, B.dst]),
                              n_margin=A.n_margin + B.n_margin, weight=w),
                np.r_[a[1], b[1]])

    #: A traced edge anchors a line whose nearer end lies within this
    #: fraction of the page width of it: the margin or page edge it is the
    #: edge OF, not the other column's.
    _EDGE_REACH = 0.2

    def _edge_anchors(self, edges, span_ends, pad_px, small_shape, img_shape,
                      params, n_cam, span_counts):
        """Margin anchors (#254) from the user's traced vertical edges
        (#280), and each edge's start page-x — or (None, None).

        Each detected text line is extended along the straight line through
        its two ends until it meets the edge (three fixed-point steps: the
        edge is near-vertical, the line near-horizontal), and that point is
        an anchor of the edge's margin: on the page, the line's end and the
        edge share one page-x. A line is anchored when the meeting point is
        within the traced length, its nearer end within `_EDGE_REACH` of the
        page width, and the edge does not cross the line itself. An edge
        needs two anchored lines."""
        if self.trace_edge_weight <= 0.0 or not span_ends:
            return None, None
        from aglaia.processors.lm_solver import MarginAnchors
        k = small_shape[1] / float(img_shape[1])
        E = np.asarray(span_ends, dtype=np.float64)
        reach = self._EDGE_REACH * small_shape[1]
        tol = 0.01 * small_shape[0]
        xs = np.asarray(params, dtype=np.float64)[n_cam + len(span_counts):]
        first = np.concatenate([[0], np.cumsum(span_counts)[:-1]]).astype(int)
        last = np.cumsum(span_counts).astype(int) - 1
        span_i, marg_i, dst, init = [], [], [], []
        for pts in edges:
            q = (np.asarray(pts, dtype=np.float64) + pad_px) * k
            q = q[np.argsort(q[:, 1])]
            ey, ex = q[:, 1], q[:, 0]
            if ey[-1] - ey[0] < 4.0 * tol:
                continue                       # not an edge: too short in y
            members, at, starts = [], [], []
            for i, (xl, yl, xr, yr) in enumerate(E):
                xe = float(np.interp(0.5 * (yl + yr), ey, ex))
                for _ in range(3):
                    ye = yl + (yr - yl) * (xe - xl) / max(xr - xl, 1e-6)
                    xe = float(np.interp(ye, ey, ex))
                if not ey[0] - tol <= ye <= ey[-1] + tol:
                    continue
                if xl + tol < xe < xr - tol:
                    continue                   # the edge cuts this line
                side = 0 if abs(xe - xl) <= abs(xe - xr) else 1
                if min(abs(xe - xl), abs(xe - xr)) > reach:
                    continue
                members.append(i)
                at.append((xe, ye))
                starts.append(xs[(last if side else first)[i]])
            if len(members) < 2:
                continue
            m = len(init)
            span_i += members
            marg_i += [m] * len(members)
            dst += at
            init.append(float(np.median(starts)))
        if not init:
            return None, None
        dst_n = pix2norm(small_shape,
                         np.asarray(dst, dtype=np.float32).reshape((-1, 1, 2)))
        return (MarginAnchors(np.asarray(span_i, dtype=int),
                              np.asarray(marg_i, dtype=int),
                              np.asarray(dst_n, dtype=np.float64).reshape((-1, 2)),
                              n_margin=len(init),
                              weight=self.trace_edge_weight),
                np.asarray(init, dtype=np.float64))

    def _margin_anchors(self, span_ends, h_med, shape, params, n_cam,
                        span_counts):
        """The justified-margin anchors of a page (#254) and the start value
        of each margin's page-x — the median initial x of its lines' end
        keypoints — or (None, None)."""
        if self.margin_weight <= 0.0 or not span_ends or h_med <= 0:
            return None, None
        from aglaia.processors.lm_solver import MarginAnchors
        E = np.asarray(span_ends, dtype=np.float64)
        y_rng = float(np.ptp(np.r_[E[:, 1], E[:, 3]]))
        groups = _margin_members(
            span_ends, tol=max(self.margin_tol_char * float(h_med), 1.0),
            min_lines=self.margin_min_lines, min_full=self.margin_min_full,
            min_extent=0.25 * y_rng, min_frac=self.margin_min_frac)
        if not groups:
            return None, None
        xs = np.asarray(params, dtype=np.float64)[n_cam + len(span_counts):]
        first = np.concatenate([[0], np.cumsum(span_counts)[:-1]]).astype(int)
        last = np.cumsum(span_counts).astype(int) - 1
        span_i, marg_i, dst, init = [], [], [], []
        for m, (side, members) in enumerate(groups):
            for i in members:
                span_i.append(i)
                marg_i.append(m)
                dst.append((E[i, 2 * side], E[i, 2 * side + 1]))
            init.append(float(np.median(xs[(last if side else first)[members]])))
        dst_n = pix2norm(shape, np.asarray(dst, dtype=np.float32).reshape((-1, 1, 2)))
        return (MarginAnchors(np.asarray(span_i, dtype=int),
                              np.asarray(marg_i, dtype=int),
                              np.asarray(dst_n, dtype=np.float64).reshape((-1, 2)),
                              n_margin=len(groups), weight=self.margin_weight),
                np.asarray(init, dtype=np.float64))

    @staticmethod
    def _with_margins(ctx, x0):
        """`x0` with the margins' page-x inserted after the camera block
        (#254); `_strip_margins` takes them out again, so everything past
        the solve (page dims, remap, the stamp) sees the usual layout."""
        x0 = np.asarray(x0, dtype=np.float64)
        return np.concatenate([x0[:ctx.n_cam], ctx.anchor_init, x0[ctx.n_cam:]])

    @staticmethod
    def _strip_margins(ctx, x):
        n = ctx.anchors.n_margin
        return np.concatenate([x[:ctx.n_cam], x[ctx.n_cam + n:]])

    def _solve_lm(self, ctx: _DewarpCtx) -> np.ndarray:
        """Levenberg-Marquardt fit of the cylindrical sheet (issue #59), with
        the spine-localized curl grid search of #60 — or, under
        `_flat_fit`, the zero-curl last resort of the failure ladder.

        The base (γ = 0) fit always runs and always competes, so the grid can
        only ever improve the objective — a page where the plain cubic wins
        gets exactly the pre-#60 surface. The winning `SpineCurl` is stashed
        on the ctx: the remap, the page-dims fit and replay must all rebuild
        the surface the solver actually fitted."""
        from aglaia.processors import lm_solver

        # A weak page (#248) is fitted under priors scaled to its evidence:
        # a curl prior and a yaw/roll prior, the γ grid skipped below. The
        # flat rung keeps its own plain objective — it is a fallback, and a
        # zero-curl sheet needs no curl prior.
        weak = ctx.weak and not self._flat_fit

        def _objective(spine, spine_free=None):
            return lm_solver.Objective(
                ctx.span_counts, ctx.dstpoints,
                focal=ctx.focal,
                shear_cost=(self.margin_shear_cost
                            if ctx.anchors is not None or ctx.glyphs is not None
                            else float(self.cfg.SHEAR_COST)),
                cubic_cost=self.weak_cubic_cost if weak else self.cubic_cost,
                yaw_roll_cost=self.weak_pose_cost if weak else 0.0,
                huber_delta=self.huber_delta,
                weights=ctx.weights, spine=spine, n_cam=ctx.n_cam,
                anchors=ctx.anchors, spine_free=spine_free,
                fixed_pp=ctx.fixed_pp, glyphs=ctx.glyphs, **ctx.shape_kw)

        def _minimize(obj, x0, extra=(), **kw):
            # The margins' page-x (#254) and a free spine's (γ, ln s) (#256)
            # live in the solve only: inserted into the start vector after
            # the camera block here, taken out of the result (→ fit.extra).
            n = obj.n_glob - ctx.n_cam
            if n == 0:
                return lm_solver.minimize(obj, x0, **kw)
            x0 = np.asarray(x0, dtype=np.float64)
            head = list(ctx.anchor_init) if ctx.anchors is not None else []
            fit = lm_solver.minimize(obj, np.concatenate(
                [x0[:ctx.n_cam], head, list(extra), x0[ctx.n_cam:]]), **kw)
            fit.margins = fit.x[ctx.n_cam:ctx.n_cam + len(head)]
            fit.extra = fit.x[ctx.n_cam + len(head):ctx.n_cam + n]
            fit.x = np.concatenate([fit.x[:ctx.n_cam], fit.x[ctx.n_cam + n:]])
            return fit

        def _fit(spine, x0):
            return _minimize(_objective(spine), x0)

        if ctx.manual_curl is not None:
            # The user set the sheet. Freeze it and re-optimise ONLY the pose
            # around it (iOS `ManualOverrides.Curl`: "pose is re-optimized
            # with curl frozen"). Same `freeze_curl` path the flat rung uses —
            # one frozen-shape solve, not two.
            sheet = self._manual_sheet(ctx)
            if sheet is None:
                ctx.manual_curl = None
            else:
                alpha, beta, gamma, spine = sheet
                x0 = np.asarray(ctx.params, dtype=np.float64).copy()
                x0[6], x0[7] = alpha, beta
                fit = _minimize(_objective(spine), x0,
                                         freeze_curl=True)
                ctx.spine = spine
                print(f"[PageDewarper] manual curl a={alpha:+.4f} "
                      f"b={beta:+.4f} g={gamma:+.4f}: obj={fit.fun:.6g} "
                      f"(pose re-fitted, curl frozen).", flush=True)
                return fit.x.astype(np.float32)

        if self._flat_fit:
            # Pose + page dims around a flat sheet. A zero-curl surface cannot
            # produce the runaway remap that blows the OOB gate, so this is the
            # rung that always has an answer — ~6 ms, and the page comes out
            # perspective-corrected instead of grey.
            x0 = np.asarray(ctx.params, dtype=np.float64).copy()
            x0[6] = x0[7] = 0.0
            flat = _minimize(_objective(None), x0, freeze_curl=True)
            ctx.spine = None
            print(f"[PageDewarper] flat fallback fit: obj={flat.fun:.6g} "
                  f"(curl frozen at 0).", flush=True)
            return flat.x.astype(np.float32)

        if weak and ctx.n_spans < self.flat_below_spans:
            # Too few lines to say anything about curl: fit pose (under the
            # yaw/roll prior) and page dims around a flat sheet. Same frozen
            # solve as the flat rung, so it cannot run away either.
            x0 = np.asarray(ctx.params, dtype=np.float64).copy()
            x0[6] = x0[7] = 0.0
            fit = _minimize(_objective(None), x0, freeze_curl=True)
            ctx.spine = None
            ctx.flat = True
            print(f"[PageDewarper] weak page ({ctx.n_spans} spans < "
                  f"{self.flat_below_spans}): flat fit, obj={fit.fun:.6g}.",
                  flush=True)
            return fit.x.astype(np.float32)

        # Deterministic multi-start (#250): the plain cubic from each seed,
        # lowest robust cost wins; the γ grid then starts from the winning
        # seed, so the extra start costs one solve, not one per γ.
        best_spine = None
        best, x_seed = None, ctx.params
        for seed in self._curl_seeds(ctx.params, ctx.binding_side):
            fit = _fit(None, seed)
            if best is None or fit.fun < best.fun:
                best, x_seed = fit, seed
        if (not weak and self.multistart_grid
                and best.fun > (self._GRID_MIN_COST * self._cost_unit(ctx)
                                * sum(ctx.span_counts))):
            best, x_seed = self._grid_start(ctx, best, x_seed,
                                            _objective, _minimize)
        # No spine term on a weak page (#248): with a few short lines any γ
        # that lowers the robust cost by ε wins, and lands on the grid
        # edge (D09, D10).
        if (not weak and self.spine_gammas and self.spine_search == "continuous"
                and ctx.binding_side is not None):
            best, best_spine = self._fit_free_spine(ctx, best, x_seed,
                                                    _objective, _minimize)
        elif not weak and self.spine_gammas and ctx.binding_side is not None:
            w_m = float(ctx.model_dims[0])
            x0 = w_m if ctx.binding_side == "right" else 0.0
            s_x = self.spine_gamma_scale * w_m
            # Sign convention: γ > 0 lifts the sheet at the binding. A page
            # bound on the LEFT curls the same way mirrored, so the grid is
            # searched symmetrically rather than sign-guessed.
            for gamma in self.spine_gammas:
                for sign in (1.0, -1.0):
                    cand = lm_solver.SpineCurl(sign * gamma, s_x, x0)
                    fit = _fit(cand, x_seed)
                    if fit.fun < best.fun:
                        best, best_spine = fit, cand
        ctx.spine = best_spine
        if self.debug_enabled():
            g = best_spine.gamma if best_spine else 0.0
            print(f"[PageDewarper] LM n_cam={ctx.n_cam} "
                  f"iters={best.iterations} evals={best.evaluations} "
                  f"obj={best.fun:.6g} gamma={g:+.3f} "
                  f"curl=({best.x[6]:+.4f}, {best.x[7]:+.4f})"
                  + (f" cx,cy=({best.x[8]:+.4f}, {best.x[9]:+.4f})"
                     if ctx.n_cam > 8 else ""), flush=True)
        return best.x.astype(np.float32)

    #: A grid start (#275) must divide the objective by this to replace the
    #: seeds' fit. On a good page the objective is flat along the x-scale
    #: (review W0'): starts from the grid end at the same cost with another
    #: page width (G1: 1.05 → 1.92 × the rough page), so a tie must keep the
    #: seeds' answer. The stuck pages it is for gain 15-30x.
    _GRID_GAIN = 2.0
    #: Page-size sanity of a grid fit, against the keystone's rough page:
    #: each side within this factor, and its aspect (= the output's, the
    #: remap height being pinned to the rough page) within `_GRID_ASPECT`.
    _GRID_DIMS = (0.5, 2.0)
    _GRID_ASPECT = 1.25
    _GRID_ITERATIONS = 15
    #: The screen runs only on a fit that costs more than this per keypoint,
    #: in noise variances (`_cost_unit`): the stuck pages it is for sit above
    #: 20. Of 1,009 real pages 1 % are above 4, and it released none of all.
    _GRID_MIN_COST = 4.0

    @staticmethod
    def _cost_unit(ctx) -> float:
        """One unit of evidence in cost: the objective sums squared residuals
        in pix2norm units, so it is the keypoint noise variance (≈ 0.5
        analysis px)."""
        return (0.5 * 2.0 / max(ctx.small.shape[:2])) ** 2

    def _grid_start(self, ctx, best, x_seed, objective, minimize):
        """Escape a poor optimum with the candidate gallery's seeds (#275).

        The sheet is solved with the curl FROZEN at each (α, β) of
        `CurlTuner.CANDIDATE_SLOPES`² — the pose re-fitted around it, as a
        hand-set curl is — and the cheapest of those is released (one free
        solve). Its fit replaces `best` only if it divides the objective by
        `_GRID_GAIN` and the page it implies keeps a sane size and aspect
        (`_grid_dims_ok`): the objective does not see the x-scale, so a
        cheaper fit can still be a stretched page. Returns (fit, its start)
        — the start is where the spine search then begins, as for a seed.
        D12: 1.08e-2 → 3.7e-4. Cost: nine frozen solves (capped at
        `_GRID_ITERATIONS` — a screen, not a fit),
        plus one free solve on a page where a frozen fit already beats the
        seeds (most good pages: none does)."""
        from aglaia.processors.curl_tuner import CurlTuner
        frozen = None
        for a in CurlTuner.CANDIDATE_SLOPES:
            for b in CurlTuner.CANDIDATE_SLOPES:
                x0 = np.asarray(ctx.params, dtype=np.float64).copy()
                x0[6], x0[7] = a, b
                fit = minimize(objective(None), x0, freeze_curl=True,
                               max_iterations=self._GRID_ITERATIONS)
                if np.isfinite(fit.fun) and (frozen is None
                                             or fit.fun < frozen.fun):
                    frozen = fit
        if frozen is None or not frozen.fun < best.fun:
            return best, x_seed
        fit = minimize(objective(None), frozen.x)
        if not (np.isfinite(fit.fun) and fit.fun * self._GRID_GAIN < best.fun
                and self._grid_dims_ok(ctx, fit.x)):
            return best, x_seed
        print(f"[PageDewarper] grid start ({frozen.x[6]:+.2f}, "
              f"{frozen.x[7]:+.2f}): obj {best.fun:.4g} → {fit.fun:.4g}.",
              flush=True)
        return fit, frozen.x

    def _grid_dims_ok(self, ctx, params) -> bool:
        """The page a grid fit implies (plain cubic) is within
        `_GRID_DIMS` of the rough page on each side, and its aspect within
        `_GRID_ASPECT` of the rough page's."""
        from aglaia.processors import sheet_models
        p = np.asarray(params, dtype=np.float32)
        try:
            with SuppressOutput():
                pw, ph = (float(v) for v in sheet_models.get_page_dims_model(
                    ctx.corners, ctx.rough_dims, p, focal_length=ctx.focal,
                    n_cam=ctx.n_cam, spine=None,
                    x_support=self._x_support(p, ctx), **ctx.shape_kw))
        except Exception:  # noqa: BLE001 — an unsizable page is not sane
            return False
        rw, rh = (float(v) for v in ctx.rough_dims)
        lo, hi = self._GRID_DIMS
        if not (pw > 0 and ph > 0 and lo < pw / rw < hi and lo < ph / rh < hi):
            return False
        aspect = (pw / ph) / (rw / rh)
        return 1.0 / self._GRID_ASPECT < aspect < self._GRID_ASPECT

    #: Narrowest spine decay a free fit may keep, × page width (#256). The
    #: corpus sample fitted micro-folds of s ≈ 0.005 with γ ≈ 0.003 — a
    #: wrinkle no line can carry — and a sharp spine is what broke G6.
    _SPINE_S_MIN = 0.04

    def _fit_free_spine(self, ctx, plain, x_seed, objective, minimize):
        """The spine term with γ and s fitted (#256) instead of the γ grid.

        Two solves (see below) under the priors of `SpineFree`; the result
        is kept only if it wins against the plain cubic by the Bayesian
        information criterion: 2 more parameters must buy n·ln(c₀/c₁) >
        2·ln n on the n residuals, where the grid kept any γ that lowered the
        cost by ε (γ ≠ 0 on 54 % of the corpus, 2,345 of 4,146 picks at its
        smallest value). The priors are in the same units: `spine_sign_cost`
        BIC units for a γ of 0.05 on the disfavoured side, `spine_s_cost`
        per unit of ln(s / s₀). A γ past `spine_gamma_max` is refused (a
        sharper / stronger spine broke G6). Returns (fit, SpineCurl or None).
        """
        from aglaia.processors import lm_solver
        w_m = float(ctx.model_dims[0])
        x0 = w_m if ctx.binding_side == "right" else 0.0
        s0 = self.spine_gamma_scale * w_m
        n = 2 * int(sum(ctx.span_counts))
        c0 = float(plain.fun)
        unit = c0 / max(n, 1)            # one BIC unit, in cost
        free = lm_solver.SpineFree(
            x0=x0, s0=s0, sign=self.spine_sign,
            sign_cost=self.spine_sign_cost * unit / 0.05 ** 2,
            s_cost=self.spine_s_cost * unit)
        # Two solves from the winning seed's START (the plain optimum sits in
        # a basin the spine term cannot leave): γ alone with s held at s₀
        # (a stiff ln-s prior), then γ and s together from there. Started
        # at once with s free, s ran off to a constant offset on G3.
        held = lm_solver.SpineFree(x0=x0, s0=s0, sign=free.sign,
                                   sign_cost=free.sign_cost, s_cost=1e6 * unit)
        g0 = 0.05 * (self.spine_sign or 1.0)
        first = minimize(objective(None, held), x_seed,
                         extra=(g0, float(np.log(s0))))
        best = minimize(objective(None, free), first.x,
                        extra=tuple(first.extra))
        gamma, s_x = float(best.extra[0]), float(np.exp(best.extra[1]))
        cand = lm_solver.SpineCurl(gamma, s_x, x0)
        # BIC on the DATA terms: the free fit's cost carries its priors.
        x1 = best.x
        if ctx.anchors is not None:
            x1 = np.concatenate([x1[:ctx.n_cam], best.margins, x1[ctx.n_cam:]])
        c1 = float(objective(cand)(x1))
        if (np.isfinite(c1) and 0.0 < c1 < c0
                and n * np.log(c0 / c1) > 2.0 * np.log(n)
                and abs(gamma) <= self.spine_gamma_max
                and self._SPINE_S_MIN * w_m < s_x < 2.0 * w_m):
            best.fun = c1
            return best, cand
        return plain, None

    def _spine_axis(self, ctx) -> dict | None:
        """Where a spine term would sit on this page — its decay length `s_x`
        and binding edge `x0`, in model page-x — or None when the binding
        side is unresolved and no spine term can be placed.

        Stamped (`dewarp_spine_axis`) so the debug view can put a hand-set γ
        on a page whose automatic fit chose the plain cubic (#271): there the
        stamped `spine` is None, and the γ slider had nothing to act on."""
        w_m = float(ctx.model_dims[0])
        axis = None
        if ctx.binding_side in ("left", "right"):
            axis = {"s_x": float(self.spine_gamma_scale * w_m),
                    "x0": w_m if ctx.binding_side == "right" else 0.0}
        # The spine handle (#278): a hand-set curl may place the fold itself,
        # `x0` and `s` in units of the model page width (0 = left edge, 1 =
        # right edge). A fold sharper than the default decay, or a crop not
        # flush with the gutter, is out of reach otherwise. A placed `x0`
        # needs no binding side — it says where the binding is.
        mc = getattr(ctx, "manual_curl", None)
        if not isinstance(mc, dict):
            return axis
        x0, s = self._curl_frac(mc, "x0"), self._curl_frac(mc, "s")
        if x0 is not None:
            axis = {"s_x": (axis or {}).get(
                        "s_x", float(self.spine_gamma_scale * w_m)),
                    "x0": float(np.clip(x0, *self._SPINE_X0_RANGE)) * w_m}
        if s is not None and axis is not None:
            axis["s_x"] = float(np.clip(s, *self._SPINE_S_RANGE)) * w_m
        return axis

    #: Where a hand-placed spine may sit, and how wide it may be, × the model
    #: page width (#278). x0 a little past either edge: a crop that cut the
    #: gutter off puts the fold outside it.
    _SPINE_X0_RANGE = (-0.25, 1.25)
    _SPINE_S_RANGE = (0.02, 1.0)

    @staticmethod
    def _curl_frac(curl: dict, key: str):
        """`curl[key]` as a finite float, or None (absent or unreadable)."""
        try:
            v = curl.get(key)
            v = None if v is None else float(v)
        except (TypeError, ValueError):
            return None
        return v if v is not None and np.isfinite(v) else None

    def _robust_cost(self, params, ctx) -> float | None:
        """Final reprojection cost of the fitted sheet, per keypoint (#248).

        Evaluated with the LM objective whatever backend fitted the page (the
        8-param layout is shared), with the page's own robust loss, spine-zone
        weights and spine term, but WITHOUT the priors — it measures how well
        the surface explains the text, not how hard the priors pulled."""
        from aglaia.processors import lm_solver
        try:
            obj = lm_solver.Objective(
                ctx.span_counts, ctx.dstpoints, focal=ctx.focal,
                huber_delta=self.huber_delta, weights=ctx.weights,
                spine=ctx.spine, n_cam=ctx.n_cam, **ctx.shape_kw)
            return float(obj(params)) / max(obj.n - 1, 1)
        except Exception:
            return None

    def _x_support(self, params, ctx) -> list[float] | None:
        """Page-x range the fitted sheet is trusted over (#252): the span
        keypoints' fitted x (pvec past the camera block and the per-span y),
        widened by `support_margin` × the rough page width. None when the
        option is off or there is nothing to bound by."""
        if not self.bound_extrapolation:
            return None
        n_head = int(ctx.n_cam) + len(ctx.span_counts)
        xs = np.asarray(params, dtype=np.float64)[n_head:]
        if xs.size != int(sum(ctx.span_counts)) or xs.size < 2:
            return None
        m = self.support_margin * float(ctx.rough_dims[0])
        lo, hi = float(xs.min()) - m, float(xs.max()) + m
        return [lo, hi] if hi > lo else None

    #: Residual mesh gate (#276): lines needed (≥ 4 per fold), the absolute
    #: held-out gain it must also buy, in mm on the page, and the steepest
    #: vertical compression it may cause (d(Y + D)/dY; ≤ 0 would fold rows).
    _RESIDUAL_MIN_SPANS = 8
    _RESIDUAL_MIN_GAIN_MM = 0.02
    _RESIDUAL_MIN_SLOPE = 0.5

    #: Weight of one pin (#277) against one keypoint's 1 — a pin is the
    #: user's decision, and a line carries some thirty keypoints: 50 moved
    #: a 12 px drag 8 px against the roughness penalty, 200 lands it.
    _RESIDUAL_PIN_WEIGHT = 200.0

    def _residual_mesh(self, img_buf, params, ctx, page_dims, zoom,
                       x_support):
        """The straightening mesh for this fit (#276), or None.

        Traces every keypoint back onto the fitted page, fits D to the
        page-y offsets and keeps it only if the two-fold held-out test of
        `residual_mesh.gate` passes. The test's numbers, in mm, go to
        `meta["dewarp_residual"]` whatever the outcome.

        The page's `manual_overrides.residual` (#277) decides instead of the
        gate: `{"on": false}` never applies it, `{"on": true, "lam", "pins",
        "out_wh"}` always does (hand-set curl included), with the pins as
        heavily weighted targets. Pins are output pixels of the mesh-free
        dewarp (`residual_mesh.pins_on_page`), dropped when this fit's output
        is not `out_wh`."""
        img_buf.meta.pop("dewarp_residual", None)   # a retried rung's
        manual = manual_value(img_buf, "residual")
        if not isinstance(manual, dict) or manual.get("on") is None:
            manual = None
        if manual is not None:
            stamp_manual(img_buf, "residual")
        if (self.backend != "lm" or ctx.flat or self._flat_fit
                or (manual is not None and not manual["on"])
                or (manual is None and (not self.residual_mesh
                                        or ctx.manual_curl is not None))):
            return None
        from aglaia.processors import residual_mesh as rm
        lam = self.residual_lambda
        if manual is not None:
            try:
                lam = max(float(manual.get("lam") or lam), 1e-6)
            except (TypeError, ValueError):
                pass
        try:
            x, y, sid = rm.keypoints_on_page(
                params, ctx.dstpoints, ctx.span_counts, n_cam=ctx.n_cam,
                focal=ctx.focal, spine=ctx.spine, x_support=x_support,
                **ctx.shape_kw)
            if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
                return None
            # mm per page unit: output px per unit (`_sample_grid`'s
            # 0.5·zoom·max(h, w)) at the input DPI.
            mm = (0.5 * float(zoom) * max(ctx.img.shape[:2]) * 25.4
                  / float(ctx.input_dpi or 300.0))
            g = rm.gate(x, y, sid, lam=lam,
                        min_spans=self._RESIDUAL_MIN_SPANS)
            record = {"heldout_mm": (None if g is None else
                                     [round(g[0] * mm, 4), round(g[1] * mm, 4)]),
                      "applied": False}
            if g is not None or manual is not None:
                img_buf.meta["dewarp_residual"] = record
            if manual is None and (g is None or not (
                    g[1] * mm <= (1.0 - self.residual_min_gain) * g[0] * mm
                    and (g[0] - g[1]) * mm >= self._RESIDUAL_MIN_GAIN_MM)):
                return None
            pins = None
            if manual is not None and manual.get("pins"):
                rp = {"params": params, "page_dims": page_dims,
                      "src_shape": ctx.img.shape[:2], "zoom": zoom,
                      "decimate": self.cfg.REMAP_DECIMATE,
                      "spine": ctx.spine.as_dict() if ctx.spine else None,
                      "x_support": x_support,
                      "slope_emphasis": ctx.slope_emphasis, **ctx.shape_kw}
                pins = rm.pins_on_page(rp, manual["pins"],
                                       manual.get("out_wh") or (0, 0))
                if pins is None:
                    img_buf.meta.setdefault("manual_dropped", []).append(
                        "residual.pins")
                else:
                    record["pins"] = len(pins[0])
            mesh = rm.fit_residual(x, y, sid, lam=lam, pins=pins,
                                   w_pins=self._RESIDUAL_PIN_WEIGHT)
            if mesh is None:
                return None
            gx = np.linspace(0.0, float(page_dims[0]), 64)
            gy = np.linspace(0.0, float(page_dims[1]), 96)
            D = mesh.grid(gx, gy)
            slope = 1.0 + np.diff(D, axis=0) / np.diff(gy)[:, None]
            if not (np.all(np.isfinite(D))
                    and float(slope.min()) > self._RESIDUAL_MIN_SLOPE):
                return None
        except Exception as e:  # noqa: BLE001 — a refinement, never fatal
            print(f"[PageDewarper] residual mesh skipped: {e}", flush=True)
            return None
        record["applied"] = True
        record["max_shift_mm"] = round(float(np.abs(D).max()) * mm, 3)
        return mesh

    def _page_geometry(self, params, ctx, img_buf=None):
        """(x_support, page_dims, zoom, grid, residual) of a fitted sheet:
        the page dims with their divergence guard, the remap scale, the
        straightening mesh (#276) and the decimated sampling grid
        (`_sample_grid`'s tuple) built through it. Shared by
        `_finish_dewarp` and the live curl tuner, so the preview sizes the
        page as the rerun does. ``img_buf`` is the page whose mesh is
        decided (its meta records the held-out test); None = no mesh — the
        tuner's case: the gate never applies the mesh over a hand-set curl,
        so the rerun of a previewed curl has none either, unless the page's
        `residual` override turns it on (#277); then only the rerun shows
        it (docs/gui.md)."""
        from aglaia.processors import sheet_models

        rough_dims = ctx.rough_dims
        x_support = self._x_support(params, ctx)
        with SuppressOutput():
            page_dims = sheet_models.get_page_dims_model(
                ctx.corners, rough_dims, params,
                focal_length=ctx.focal,
                n_cam=ctx.n_cam, spine=ctx.spine, x_support=x_support,
                **ctx.shape_kw)

        if np.any(page_dims < 0):
            page_dims = rough_dims
        # Divergence guard: a runaway fit explodes page_dims (1e6+) and
        # then overflows the arc-length remap. Bspline_twist, the old retry
        # model, is retired (it lost to this one on every page of the
        # corpus), so a diverged fit falls back to the rough dims and the
        # OOB gate decides.
        if float(np.max(np.abs(page_dims))) > self._PAGE_DIM_SANE:
            print(f"[PageDewarper] fit diverged (page_dims={page_dims}); "
                  f"passing through.", flush=True)
            page_dims = rough_dims
        # Remapping — shared arc-length grid (same code path replay uses, so
        # the live remap and a replayed remap are pixel-identical).
        zoom = self._scale_zoom(rough_dims, page_dims)
        img = ctx.img
        residual = (None if img_buf is None else self._residual_mesh(
            img_buf, params, ctx, page_dims, zoom, x_support))
        grid = self._sample_grid(
            img.shape[0], img.shape[1], params=params,
            page_dims_w=page_dims[0], page_dims_h=page_dims[1],
            decimate=self.cfg.REMAP_DECIMATE, zoom=zoom, focal=ctx.focal,
            n_cam=ctx.n_cam, spine=ctx.spine,
            slope_emphasis=ctx.slope_emphasis, x_support=x_support,
            residual=residual, **ctx.shape_kw)
        return x_support, page_dims, zoom, grid, residual

    def _replay_stamp(self, params, ctx, page_dims, zoom, x_support,
                      residual=None) -> dict:
        """The `replay_params` of a fitted sheet: cubic-sheet remap on the
        source buffer. The replay engine rebuilds the grid from `params` +
        `page_dims` against the source image shape and applies one warp."""
        img, model_dims = ctx.img, ctx.model_dims
        stamp = {
            "params": params.tolist(),
            "page_dims": [float(page_dims[0]), float(page_dims[1])],
            "src_shape": [int(img.shape[0]), int(img.shape[1])],
            "pad_px": int(ctx.pad_px),
            # Stamps before #202 carry 1.0 and replay at that scale.
            "zoom": float(zoom),
            "decimate": int(self.cfg.REMAP_DECIMATE),
            "sheet_model": "cylindrical",
            "model_dims": [float(model_dims[0]), float(model_dims[1])],
            "focal_length": float(ctx.focal),
            # LM camera/objective upgrades (#60): the camera block size (10
            # means pvec[8:10] is the principal point) and the spine-localized
            # curl term the fit won on. Replay MUST rebuild the same surface.
            "camera_np": int(ctx.n_cam),
            "spine": ctx.spine.as_dict() if ctx.spine is not None else None,
            # Grid measure weighting (#70) — replay must size the page the
            # same way the live remap did.
            "slope_emphasis": float(ctx.slope_emphasis),
            # Bounded extrapolation (#252): the page-x range over which the
            # fitted profile is used; tangent continuation outside. None =
            # unbounded (option off).
            "x_support": x_support,
            # Sheet shape (#259). Absent on older stamps → raw-x cubic, hard
            # clip: the surface they were fitted on.
            "cubic_w": ctx.cubic_w,
            "soft_clip": bool(ctx.soft_clip),
        }
        if residual is not None:
            # Straightening mesh (#276). Only stamped when applied, so a page
            # the gate refused stamps exactly what it stamped before.
            stamp["residual"] = residual.as_dict()
        return stamp

    def _finish_dewarp(self, img_buf: ImageBuffer, params, ctx) -> ImageBuffer:
        """Post-solve: build page_dims (with the divergence guard + bspline
        fallback retry), run the arc-length remap, forward the ROI, gate on
        OOB and stamp the output buffer + replay params. Reads every build
        local from ``ctx``; returns the final img_buf."""
        img = ctx.img
        char_h_frac = ctx.char_h_frac
        _orig_buffer = ctx.orig_buffer
        success = True
        x_support, page_dims, zoom, grid, residual = self._page_geometry(
            params, ctx, img_buf)
        image_points, grid_shape, target_w, target_h, _, _ = grid

        im_x_dec = image_points[:, 0, 0].reshape(grid_shape).astype(np.float32)
        im_y_dec = image_points[:, 0, 1].reshape(grid_shape).astype(np.float32)

        im_x = cv2.resize(im_x_dec, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
        im_y = cv2.resize(im_y_dec, (target_w, target_h), interpolation=cv2.INTER_CUBIC)

        # BW → nearest (preserve crisp text); gray/color → cubic.
        # White border (not BORDER_REPLICATE) — replicating the dark
        # book-edge would smear inward and bias the downstream binariser.
        input_is_bw = img_buf.type == ImageType.BW
        interp = cv2.INTER_NEAREST if input_is_bw else cv2.INTER_CUBIC
        border_val = 255 if img.ndim == 2 else (255, 255, 255)
        remapped = cv2.remap(img, im_x, im_y, interp, None,
                             cv2.BORDER_CONSTANT, border_val)
        if input_is_bw:
            _, remapped = cv2.threshold(remapped, 127, 255, cv2.THRESH_BINARY)

        if self.debug_enabled():
            self.debug_save(remapped, "3_remapped", img_buf)
            # Warp mesh: where each output pixel reads from. Subsample im_x/im_y.
            try:
                src_vis = img.copy()
                if src_vis.ndim == 2:
                    src_vis = cv2.cvtColor(src_vis, cv2.COLOR_GRAY2BGR)
                th, tw = im_x.shape
                step_r = max(8, th // 32)
                step_c = max(8, tw // 32)
                for r in range(0, th, step_r):
                    pts = np.stack([im_x[r, ::step_c], im_y[r, ::step_c]],
                                   axis=-1).astype(np.int32)
                    cv2.polylines(src_vis, [pts], False, (0, 220, 60), 1, cv2.LINE_AA)
                for c in range(0, tw, step_c):
                    pts = np.stack([im_x[::step_r, c], im_y[::step_r, c]],
                                   axis=-1).astype(np.int32)
                    cv2.polylines(src_vis, [pts], False, (0, 220, 60), 1, cv2.LINE_AA)
                self.debug_save(src_vis, "4_grid_source", img_buf)

                # Uniform mesh on rectified output.
                dst_vis = remapped.copy()
                if dst_vis.ndim == 2:
                    dst_vis = cv2.cvtColor(dst_vis, cv2.COLOR_GRAY2BGR)
                oh, ow = dst_vis.shape[:2]
                for r in range(0, oh, step_r):
                    cv2.line(dst_vis, (0, r), (ow - 1, r), (0, 220, 60), 1, cv2.LINE_AA)
                for c in range(0, ow, step_c):
                    cv2.line(dst_vis, (c, 0), (c, oh - 1), (0, 220, 60), 1, cv2.LINE_AA)
                self.debug_save(dst_vis, "5_grid_rectified", img_buf)
            except Exception as e:
                print(f"[{self.name}] grid debug failed: {e}")

        # OOB stats
        oh, ow = img.shape[:2]
        oob = {
            "x_oob": float(max(0.0, -np.min(im_x), np.max(im_x) - (ow - 1))),
            "y_oob": float(max(0.0, -np.min(im_y), np.max(im_y) - (oh - 1)))
        }
        img_buf.meta["oob"] = oob

        forced = "force" in (img_buf.meta.get("manual") or [])
        if forced and (oob["x_oob"] > self.max_oob
                       or oob["y_oob"] > self.max_oob):
            # Forced: keep the remap and say so, instead of walking the
            # failure ladder. The page may well be wrong — that is the user's
            # call, and the meta records that they made it.
            img_buf.meta["oob_forced"] = True
        elif oob["x_oob"] > self.max_oob or oob["y_oob"] > self.max_oob:
            success = False
            # Failure ladder, cheapest first. The γ grid selects on objective
            # alone and can prefer a surface whose remap is wild, so back off
            # to the plain cubic; if the curl itself is the problem, fall back
            # to a flat fit. Only then concede the page to grayscale. Each
            # rung re-enters process(), whose own ladder starts one rung lower
            # — so the recursion is bounded by the rung count.
            for _rung in (self._retry_without_spine, self._retry_flat):
                retried = _rung(img_buf, _orig_buffer)
                if retried is not None:
                    return retried

        if not success:
            # Fallback to gray on padded image.
            img_buf.buffer = img_buf.to_gray()
            img_buf.type = ImageType.GRAY
            img_buf.meta["success"] = False
            img_buf.meta["status"] = int(Status.ERROR)
            return img_buf

        # Preserve original buffer type: BW input → BW output, etc.
        original_type = img_buf.type
        img_buf.buffer = remapped
        if remapped.ndim == 2:
            img_buf.type = original_type if original_type in (ImageType.BW, ImageType.GRAY) else ImageType.GRAY
        else:
            img_buf.type = ImageType.COLOR

        img_buf.meta["success"] = success
        if char_h_frac > 0:
            img_buf.meta["char_h_frac"] = char_h_frac
        img_buf.meta["replay_kind"] = "dewarp"
        if ctx.manual_curl is not None:
            # The stamped `params` already carry the frozen alpha/beta and the
            # stamped `spine` the gamma, so replay rebuilds the surface the
            # user chose. This only says WHO chose it.
            stamp_manual(img_buf, "curl")
        img_buf.meta["replay_params"] = self._replay_stamp(
            params, ctx, page_dims, zoom, x_support, residual)
        # Evidence of the fit (#248), for the review flags of #249: how many
        # spans constrained it, whether it ran under the weak-page priors, and
        # its final robust reprojection cost.
        img_buf.meta["dewarp_n_spans"] = int(ctx.n_spans)
        img_buf.meta["dewarp_weak"] = bool(ctx.weak)
        img_buf.meta["dewarp_cost"] = self._robust_cost(params, ctx)
        img_buf.meta["dewarp_spine_axis"] = self._spine_axis(ctx)

        # Only max_oob (above) gates status. Sub-threshold fringe OOB is
        # expected on any non-zero page-margin remap.
        img_buf.meta["status"] = int(Status.SUCCESS)
        # Review flags (#249): a fit the OOB gate passes can still be a
        # runaway. Downgrades the status to REVIEW; the pixels stay.
        jx = _stretch_ratio(im_x_dec, im_y_dec)
        img_buf.meta["dewarp_jx"] = jx
        flag_for_review(img_buf.meta, self._review_checks(params, ctx, jx),
                        owner="dewarp")
        return img_buf

    def _review_checks(self, params, ctx, jx) -> list[str]:
        """The review signals that fire on this fit (see DewarpOption)."""
        if not self.review_flags or ctx.manual_curl is not None:
            return []
        checks = []
        curl = max(abs(float(params[6])), abs(float(params[7])))
        if ctx.weak and curl >= self.review_curl_rail:
            checks.append("curl_railed")
        if jx is not None:
            if ctx.weak and jx > self.review_weak_stretch:
                checks.append("stretch_weak")
            if jx > self.review_max_stretch:
                checks.append("stretch_extreme")
        return checks
