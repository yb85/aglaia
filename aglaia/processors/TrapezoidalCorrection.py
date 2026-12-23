# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""
TrapezoidalCorrection — keystone (pure perspective) correction by
text-line vanishing-point estimation.

See `aglaia-dev/private_docs/algorithms.md` for the column-quad / keystone design.

Phase 1+2 scope (this file):
- `line_source = "smear"` only (extract bboxes from BW via horizontal
  morphological closing + connected components).
- `mode in {"affine", "metric"}`.
- Metric upgrade uses the **line-pitch** constraint (no glyph-vertical
  detection yet — that's phase 3).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import ClassVar, Optional

import cv2
import numpy as np

from aglaia.tr_noop import QT_TRANSLATE_NOOP
from aglaia.ImageBuffer import ImageBuffer, ImageType
from aglaia.processors import text_metrics as _tm
from aglaia.Status import Status, flag_for_review
from aglaia.meta_schema import MetaKind
from aglaia.processors.abstraction import AbstractImageProcessor, AbstractProcessorOption, ReplayTrait
from aglaia.processors.geometry import (
    line_contours,
    detect_column_quad_from_baselines, baseline_from_ink,
    zhang_he_aspect_and_focal,
)
from aglaia.processors.manual import manual_value, stamp_manual
from aglaia.processors.utils import binarize_fixed, to_gray


#: Curl zone as a fraction of page width — the band nearest the binding whose
#: baseline evidence is down-weighted. 0.30 matches the iOS port.
_SPINE_ZONE_FRAC = 0.30


@dataclass
class TrapezoidalOption(AbstractProcessorOption):
    # --- input geometry source ---
    # Spine-aware estimation: use the page's binding side (from the
    # PageDetector `page_side` meta) to down-weight curl-corrupted baseline
    # evidence, relax the fold-side endpoint cluster, and keep a
    # well-supported tilt disagreement as real keystone. False = the exact
    # side-agnostic behaviour.
    #
    # OFF by default. It was briefly on; the fixture corpus measured against
    # it (mean 0.926 -> 0.929 px, median 0.879 -> 0.897 — worse, ~9x the noise
    # floor) and, more tellingly, the per-page benefit correlated +0.275 with
    # curl: the OPPOSITE of the mechanism's premise, low-curl pages gaining
    # and high-curl pages losing. The direct mechanism test is strong (57-69%
    # less curl-induced baseline tilt on synthetic sag) and the iOS port
    # device-validated it on HANDHELD captures, so this is kept and
    # documented rather than removed — set True for handheld/strongly-curled
    # material, where the rig-capture corpus above says nothing useful.
    spine_aware: bool = False
    line_source: str = "connectivity"   # connectivity | meta
    min_line_count: int = 4
    # Horizontal MORPH_CLOSE kernel fallback (mm). Used when text-scale
    # auto-estimation gathers < 30 char-like CCs. 4.0 mm ≈ 50 px @ 300 dpi.
    line_join_mm: float = 4.0
    # Adaptive kernel width = kernel_char_mult × median char height.
    kernel_char_mult: float = 2.0
    # TEXT_MAX_THICKNESS = thickness_char_mult × median char height
    # (≈ ascender + x-height + descender).
    thickness_char_mult: float = 3.0
    # EDGE_MAX_LENGTH = edge_max_length_char_mult × median char height.
    edge_max_length_char_mult: float = 3.0
    # Drop connected components whose inscribing-rectangle area (w×h) exceeds
    # (large_blob_limit × median char height)² before span detection. Removes
    # connected table-grid lines / borders that would otherwise be chained into
    # bogus spans and skew the baseline/quad fit. 0 disables.
    large_blob_limit: float = 10.0

    # --- VP solving ---
    ransac_trials: int = 200
    ransac_angle_eps_deg: float = 0.3

    # --- column-edge fit (clustered margin estimator, §3.6.7) ---
    # Hard verticality prior on the L/R margin fit. Page is deskewed
    # upstream — margins can't tilt more than this from vertical.
    edge_max_tilt_deg: float = 7.0
    # Intercept-cluster split threshold as a fraction of body width:
    # gaps larger than this in de-drifted endpoint x start a new margin
    # cluster (body margin vs blockquote indent).
    edge_cluster_gap_pct: float = 0.03
    # Vertical-block split: a gap between adjacent baselines larger than
    # this × the median line pitch starts a new vertical block (body text
    # vs critical apparatus / footnotes). ~2.5 splits blocks without
    # splitting paragraphs.
    vblock_gap_mult: float = 2.5
    # Blocks are then merged into columns when their left AND right margins
    # match within this fraction of the body width (a body column split by
    # a section gap re-merges; an off-column apparatus/gloss stays out).
    # The quad fits the dominant merged column.
    vblock_edge_tol_pct: float = 0.04

    # --- analysis ---
    # Detection (binarize, CCs, morphology, spans, baselines, quad) runs
    # at this DPI; only the final warpPerspective touches the full-res
    # buffer. Same convention as PageDewarper / PageDetector.
    processing_dpi: float = 150.0

    # --- output ---
    # `dpi` removed — output buffer inherits input buf.dpi. Per-step DPI
    # forcing duplicated DPIfixer + made margin_mm sensitive to a
    # forgotten setting (margin_px = mm × dpi / 25.4).
    margin_mm: float = 3.0
    interp: str = "auto"                # auto | nearest | linear | cubic

    # --- validation ---
    min_quad_area_ratio: float = 0.10
    max_aspect_ratio: float = 5.0
    max_baseline_tilt_deg: float = 35.0
    # Skip Zhang-He metric upgrade when the quad is nearly axis-aligned
    # (skew_ratio = max edge drift / max bbox dim).
    zhang_he_min_skew: float = 0.05
    # Reject Zhang-He's recovered aspect if it drifts more than this
    # fraction from the bbox aspect — guard against degenerate solves.
    zhang_he_max_drift: float = 0.15
    # Principal point of the Zhang–He solve (#259): `crop` = the crop's
    # centre (the historical assumption, wrong by ~half a page width on a
    # page cut from a spread); `frame` = the `principal_point` meta
    # PageDetector carries (crop centre when absent, e.g. stored inputs).
    # Measured on 1,040 corpus pages: no gain — the quads are near-fronto-
    # parallel (median skew 0.022), so ZH is ill-conditioned either way and
    # its aspect spread per book is 0.053 (crop) vs 0.056 (frame) against
    # 0.040 for the bbox aspect; accepted on 25 vs 21 pages. Kept opt-in.
    zhang_he_principal_point: str = "crop"
    # Self-check auto-discard: a correct keystone leaves the body baselines
    # at least as horizontal as they were; a degenerate quad (the VP/edge fit
    # went astray) rotates them → a visible slant. Reject the correction when
    # it would ADD more than this many degrees of median tilt to the
    # full-width baselines vs the source. 0 disables the gate.
    max_added_tilt_deg: float = 1.5
    # Text-coverage rule (#253): the estimated quad must span at least this
    # fraction of the total baseline length (each baseline counted by the part
    # of its x-extent inside the quad's x-range). A quad that latched onto one
    # column of a two-column index, or onto a sliver after the edge fit
    # collapsed, leaves most of the text outside; a narrow body column next to
    # short marginalia (dates, line numbers) holds nearly all of it. It
    # replaces the old aspect < 0.5 "column too thin" test, which refused
    # legitimate narrow columns (55 % of the trap fallbacks of the Dec 2026
    # corpus screen, ~60 consecutive pages of one book). Horizontal only: a
    # running head or footnote block above/below the quad is not a miss.
    # Estimated quad only; 0 disables. Refuses as `text_coverage`.
    min_text_coverage: float = 0.7
    # Keystone plausibility gate (#247). The quad's side edges are where the
    # text lines END, and nothing upstream checks that those ends are aligned:
    # on a centred or ragged layout (title, part-title, copyright pages,
    # poems, contents) the fit finds a phantom keystone or a shear and the
    # page comes out squeezed or leaning. The checks above are blind to it —
    # a centred block's baselines stay level, so `max_added_tilt_deg` sees
    # nothing. The gate REFUSES the fitted quad (the page passes through
    # unchanged — it is deskewed, the dewarp handles the rest — with
    # Status.REVIEW) when:
    #   - fewer than keystone_min_full_width lines touch both side edges;
    #   - a top/bottom or left/right side-length ratio leaves
    #     [keystone_min_side_ratio, keystone_max_side_ratio];
    #   - |convergence| (left tilt − right tilt) > keystone_max_convergence_deg,
    #     or |shear| (mean tilt of the two side edges) > keystone_max_shear_deg,
    #     AND the justified support is weak (fewer than
    #     keystone_weak_support_full_width full-width lines). Many justified
    #     lines make a strong convergence a real, strong keystone: kept.
    #     Corpus: 7 of 7,475 fitted quads exceed 4°; 5 have 3-4 full-width
    #     lines, the strongest has 7.
    # On strong support a shear does NOT refuse — after deskew a camera
    # converges the verticals rather than leaning them together, but those
    # cases are mostly handheld captures not validated by eye — it only
    # records a review reason (`keystone_review`). Measured on the Dec 2026 review
    # set: the good pages sit at |shear| ≤ 1.7°, |conv| ≤ 1.2°, ratios
    # 0.93-1.13; the false keystones at conv −11.5° / tb 0.69 (part title),
    # shear 7.8° (copyright page), 0-2 full-width lines (contents, poem).
    keystone_gate: bool = True
    keystone_min_full_width: int = 3
    keystone_max_shear_deg: float = 2.5
    keystone_max_convergence_deg: float = 4.0
    keystone_weak_support_full_width: int = 5
    keystone_min_side_ratio: float = 0.85
    keystone_max_side_ratio: float = 1.18

    # Pure UI-surfacing flag: when True, the GUI shows + pre-ticks the
    # "Normalize character width" checkbox so the user knows the
    # pipeline relies on `BlobNormalizer` for batch-wide horizontal
    # consistency. No runtime effect on TrapezoidalCorrection itself.
    norm_width: bool = False


def _interp_flag(name: str, *, force_nearest: bool) -> int:
    if force_nearest:
        return cv2.INTER_NEAREST
    return {
        "auto":    cv2.INTER_CUBIC,
        "nearest": cv2.INTER_NEAREST,
        "linear":  cv2.INTER_LINEAR,
        "cubic":   cv2.INTER_CUBIC,
        "lanczos": cv2.INTER_LANCZOS4,
    }.get(name, cv2.INTER_CUBIC)


from aglaia.processors.option_specs import _b, _e, _f, _i


class TrapezoidalCorrection(AbstractImageProcessor):
    name: str = "TrapezoidalCorrection"
    LABEL = QT_TRANSLATE_NOOP("ProcessingBlock", "Correct perspective")
    SUMMARY = QT_TRANSLATE_NOOP(
        "ProcessingBlock",
        "Corrects a photo taken at an angle.")
    REPLAY_TRAIT = ReplayTrait.COORDINATE  # perspective warp
    OPTION_CLASS = TrapezoidalOption
    PROVIDES_META = frozenset({
        "roi", "char_h_frac", "trapezoid_success", "oob_pct",
        "fallback_reason",
        # diagnostics for the debug view and the log
        "H", "column_quad", "column_edge_source", "line_source", "mode_used",
        "n_baselines", "n_full_width", "n_vblocks", "n_vp_inliers",
        "vp_inlier_frac", "recovered_aspect_w_h", "recovered_focal_px",
        # keystone plausibility gate (#247): decision, why, measured shape
        "keystone_plausible", "keystone_refusal", "keystone_review",
        "keystone_shear_deg", "text_coverage",
        "keystone_convergence_deg", "keystone_tb_ratio", "keystone_lr_ratio",
        # review flags (#249): the gate's refusal / review checks, as
        # "trap:<check>" codes on the page's list
        "review_reasons",
    })
    # page_side: binding side on a spread (absent on a single page → the
    # spine features stay off). line_boxes: only with line_source=meta, and
    # falls back to connectivity when absent.
    OPTIONAL_META = frozenset({"page_side", "line_boxes", "principal_point",
                               "blank_page"})
    # The column quad: four corners, no insertion.
    EDITABLE: ClassVar[dict[str, MetaKind]] = {"quad": MetaKind.POLYGON}

    @classmethod
    def render_debug(cls, img, parent, meta, siblings=None):
        from aglaia.storage import debug_renderers as _dr
        return _dr._trap_renderer(img, parent, meta)
    MAIN_OPTIONS = {
        "min_line_count": QT_TRANSLATE_NOOP("ProcessingBlock", "Fewest text lines"),
        "margin_mm": QT_TRANSLATE_NOOP("ProcessingBlock", "Margin (mm)"),
        "spine_aware": QT_TRANSLATE_NOOP("ProcessingBlock", "Use the binding side"),
    }

    @classmethod
    def summary(cls, meta: dict) -> str:
        if meta.get("trapezoid_success") is False:
            reason = meta.get("fallback_reason")
            return f"keystone failed: {reason}" if reason else "keystone failed"
        if meta.get("trapezoid_success"):
            parts = [f"edges={meta.get('column_edge_source', '?')}",
                     f"baselines={meta.get('n_baselines', '?')}"]
            if isinstance(meta.get("oob_pct"), (int, float)):
                parts.append(f"oob={float(meta['oob_pct']):.1f}%")
            return " ".join(parts)
        return ""
    OPTIONS = {
        "spine_aware": _b(False,
                          "Use the page's binding side (PageDetector's "
                          "page_side meta) to correct for page curl: "
                          "down-weight baseline evidence in the fold zone, "
                          "relax the fold-side endpoint cluster, and keep a "
                          "well-supported tilt disagreement as real keystone "
                          "rather than reconciling it away. Needs a two-page "
                          "spread; inert on single-page scans. OFF by "
                          "default — the rig-capture fixture corpus measured "
                          "slightly against it. Intended for handheld or "
                          "strongly-curled material, where the iOS port "
                          "device-validated it."),
        "line_source": _e("connectivity", ["connectivity", "meta"],
                          "Where to source text-line bboxes from. "
                          "connectivity = morphological analysis; meta = PageDetector bboxes.",
                          advanced=True),
        "min_line_count": _i(4, 1, 50,
                             "Below this many detected lines, fall back to passthrough."),
        "line_join_mm": _f(4.0, 0.5, 20.0, 0.5,
                           "Horizontal MORPH_CLOSE kernel for line bridging (mm at page DPI).",
                           advanced=True),
        "kernel_char_mult": _f(2.0, 0.5, 6.0, 0.1,
                               "Adaptive MORPH_CLOSE kernel width = mult × median char height."),
        "thickness_char_mult": _f(3.0, 1.0, 8.0, 0.1,
                                  "TEXT_MAX_THICKNESS = mult × median char height."),
        "edge_max_length_char_mult": _f(3.0, 0.5, 12.0, 0.1,
                                        "EDGE_MAX_LENGTH = mult × median char height. "
                                        "Max gap between adjacent cinfos the span-builder will link."),
        "large_blob_limit": _f(10.0, 0.0, 40.0, 1.0,
                               "Drop connected components whose bounding-box area "
                               "exceeds (mult × median char height)² before span "
                               "detection — removes table-grid lines. Use 0 to disable."),
        "processing_dpi": _f(150.0, 50.0, 600.0, 25.0,
                             "Analysis resolution for line/quad detection. "
                             "Final warp always runs at full input resolution.",
                             advanced=True),
        "ransac_trials": _i(200, 20, 2000,
                            "RANSAC trials for the column-edge + VP fits.",
                            advanced=True),
        "ransac_angle_eps_deg": _f(0.3, 0.05, 5.0, 0.05,
                                   "RANSAC inlier tolerance for the VP fit (degrees).",
                                   advanced=True),
        "edge_max_tilt_deg": _f(7.0, 1.0, 20.0, 0.5,
                                "Max tilt from vertical allowed for the "
                                "L/R column-margin fit (page is deskewed "
                                "upstream).", advanced=True),
        "edge_cluster_gap_pct": _f(0.03, 0.005, 0.2, 0.005,
                                   "Margin-cluster split threshold as a "
                                   "fraction of body width — separates the "
                                   "body margin from blockquote indents.",
                                   advanced=True),
        "vblock_gap_mult": _f(2.5, 1.5, 6.0, 0.1,
                              "Vertical-block split: baseline gap (× median "
                              "line pitch) that starts a new block (body vs "
                              "apparatus/footnotes).",
                              advanced=True),
        "vblock_edge_tol_pct": _f(0.04, 0.0, 0.2, 0.005,
                                  "Merge vertical blocks into one column "
                                  "when their L/R margins match within this "
                                  "fraction of body width; the dominant "
                                  "column feeds the quad fit.",
                                  advanced=True),
        "margin_mm": _f(3.0, 0.0, 30.0, 0.5,
                        "Extra padding around the rectified column quad.",
                        advanced=True),
        "interp": _e("auto", ["auto", "nearest", "linear", "cubic"],
                     "Remap interpolation mode.", advanced=True),
        "min_quad_area_ratio": _f(0.1, 0.0, 1.0, 0.01,
                                  "Reject if column-quad covers less of the crop than this.",
                                  advanced=True),
        "zhang_he_min_skew": _f(0.05, 0.0, 1.0, 0.005,
                                "Skip Zhang-He upgrade when quad is nearly axis-aligned.",
                                advanced=True),
        "zhang_he_max_drift": _f(0.15, 0.0, 1.0, 0.01,
                                 "Reject ZH aspect if it drifts more than this fraction from bbox aspect.",
                                 advanced=True),
        "zhang_he_principal_point": _e("crop", ["crop", "frame"],
                                       "Zhang-He principal point: the crop's centre, or "
                                       "the camera frame's centre carried from PageDetector.",
                                       advanced=True),
        "max_baseline_tilt_deg": _f(35.0, 5.0, 60.0, 1.0,
                                    "Reject if median baseline tilt exceeds this.",
                                    advanced=True),
        "max_aspect_ratio": _f(5.0, 1.0, 20.0, 0.5,
                               "Sanity cap on recovered w/h.", advanced=True),
        "max_added_tilt_deg": _f(1.5, 0.0, 15.0, 0.5,
                                 "Auto-discard: reject the correction if it would add "
                                 "more than this much median tilt to the body baselines "
                                 "(a degenerate quad slants the page). 0 = off.",
                                 advanced=True),
        "min_text_coverage": _f(0.7, 0.0, 1.0, 0.05,
                                "Auto-discard: reject a column quad whose x-range holds "
                                "less than this fraction of the text-line length (it "
                                "latched onto one column, or the edge fit collapsed). "
                                "0 = off.",
                                advanced=True),
        "keystone_gate": _b(True,
                            "Plausibility gate: keep the fitted keystone only "
                            "when enough full-width lines carry it and its "
                            "shape (shear, convergence, side ratios) is one a "
                            "camera can produce on a deskewed page. Otherwise "
                            "pass the page through for review. Catches the "
                            "false keystone of centred / ragged layouts.",
                            advanced=True),
        "keystone_min_full_width": _i(3, 0, 50,
                                      "Gate: fewest lines that must touch "
                                      "BOTH side edges of the column quad.",
                                      advanced=True),
        "keystone_max_shear_deg": _f(2.5, 0.0, 15.0, 0.1,
                                     "Gate: largest mean tilt of the two side "
                                     "edges (a shear; deskew already removed "
                                     "rotation). Above it the keystone is "
                                     "refused on weak support, kept but "
                                     "flagged for review otherwise.",
                                     advanced=True),
        "keystone_max_convergence_deg": _f(4.0, 0.0, 20.0, 0.1,
                                           "Gate: largest tilt difference "
                                           "between the two side edges, when "
                                           "the justified support is weak.",
                                           advanced=True),
        "keystone_weak_support_full_width": _i(5, 0, 50,
                                               "Gate: below this many "
                                               "full-width lines the support "
                                               "is weak, and a strong "
                                               "convergence or shear refuses "
                                               "the keystone.",
                                               advanced=True),
        "keystone_min_side_ratio": _f(0.85, 0.0, 1.0, 0.01,
                                      "Gate: smallest top/bottom and "
                                      "left/right side-length ratio.",
                                      advanced=True),
        "keystone_max_side_ratio": _f(1.18, 1.0, 5.0, 0.01,
                                      "Gate: largest top/bottom and "
                                      "left/right side-length ratio.",
                                      advanced=True),
        "norm_width": _b(False,
                         "Surface the 'Normalize character width' checkbox in the GUI (pre-ticked).",
                         advanced=True),
    }

    @classmethod
    def replay_transform(cls, params, in_wh):
        """Keystone perspective → the stamped homography, rescaled if the
        replay source size differs from the forward pass."""
        import numpy as np

        from aglaia.processors.replay_transform import AffineTransform
        w, h = in_wh
        H = np.array(params["H"], dtype=np.float64)
        canvas_w, canvas_h = params["canvas_wh"]
        src_w, src_h = params["src_wh"]
        sx, sy = w / src_w, h / src_h
        S_in = np.array([[1 / sx, 0, 0], [0, 1 / sy, 0], [0, 0, 1]], dtype=np.float64)
        S_out = np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], dtype=np.float64)
        H_scaled = S_out @ H @ S_in
        return AffineTransform(H_scaled,
                          (int(round(canvas_w * sx)), int(round(canvas_h * sy))))

    def __init__(self, options: TrapezoidalOption):
        super().__init__(options)
        self.opt = options
        self.spine_aware = bool(getattr(options, "spine_aware", False))
        self.uses_gpu = False
        self._last_source_label: str = ""
        # Median glyph height as a fraction of the analysis-image height
        # (dimensionless, resolution-independent). Stamped into the output
        # meta as "char_h_frac" so downstream steps (e.g. a despeckler) get
        # the text scale without recomputing it. 0.0 = not measured.
        self._last_char_h_frac: float = 0.0

    # ── line bbox detection ────────────────────────────────────────────
    def _line_bboxes_from_connectivity(self, bw: np.ndarray,
                                       dpi: float) -> list[tuple[int, int, int, int]]:
        """Return (x, y, w, h) bboxes of text lines via page-dewarp methodology.

        Strategy:
          1. Horizontal MORPH_CLOSE with a kernel sized from DPI (covers
             inter-word gaps without growing blob bounds). Same kernel used
             for dilate + erode steps, so line bboxes stay tight.
          2. ``line_contours`` filters by aspect/size/thickness.
          3. ``assemble_spans`` chains word contours into per-line spans by
             overlap + angle compatibility.
        """
        from page_dewarp.spans import assemble_spans
        from page_dewarp.options import cfg

        if bw.ndim == 3:
            bw = to_gray(bw)
        ink = cv2.bitwise_not(bw) if bw.mean() > 127 else bw

        H_img, W_img = ink.shape
        n_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=4)
        # The shared estimator (text_metrics) — the dewarper uses the same
        # one, and reads the result from meta instead of recomputing it.
        h_med = _tm.median_char_height(stats, dpi)
        if h_med > 0:
            kw = max(9, int(round(self.opt.kernel_char_mult * h_med)))
        else:
            kw = max(9, int(round(self.opt.line_join_mm * dpi / 25.4)))
        # Record the text scale relative to the analysis image so process()
        # can stamp it into the output meta (see _last_char_h_frac).
        self._last_char_h_frac = _tm.char_h_frac(h_med, H_img)
        # Strip oversized blobs (table-grid lines / borders) before span
        # detection: any CC whose bounding-box area exceeds (limit × char h)²
        # is wiped from the ink, so the span-builder never chains it into a
        # bogus baseline. Bounding-box area (w·h) is cheap vs a convex hull.
        if self.opt.large_blob_limit > 0 and h_med > 0:
            areas = (stats[:, cv2.CC_STAT_WIDTH].astype(np.int64)
                     * stats[:, cv2.CC_STAT_HEIGHT].astype(np.int64))
            thr = (self.opt.large_blob_limit * h_med) ** 2
            large_ids = np.nonzero(areas > thr)[0]
            large_ids = large_ids[large_ids != 0]  # never the background label
            if large_ids.size:
                ink[np.isin(cc_labels, large_ids)] = 0
        # Break thin vertical bridges between adjacent text lines BEFORE
        # the horizontal close. Without this, a single 1-2 px tall ink
        # chain between line N descender and line N+1 ascender (binariser
        # speckle or genuine touching glyphs) is widened by horizontal
        # dilation into a stripe that welds the two lines into one
        # multi-row connected component. Multi-line cinfos then trip
        # baseline_from_ink (per-column bottom-most ink jumps between
        # lines).
        vbreak = max(3, int(round(h_med / 6))) if h_med > 0 else 3
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vbreak))
        ink_clean = cv2.morphologyEx(ink, cv2.MORPH_OPEN, vk)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1))
        morphed = cv2.morphologyEx(ink_clean, cv2.MORPH_CLOSE, kernel, iterations=1)
        _, morphed = cv2.threshold(morphed, 127, 255, cv2.THRESH_BINARY)

        # Page-dewarp filter thresholds tied to h_med (DPI fallback).
        saved = {k: getattr(cfg, k) for k in (
            "TEXT_MAX_THICKNESS", "TEXT_MIN_WIDTH", "TEXT_MIN_HEIGHT",
            "EDGE_MAX_LENGTH", "EDGE_MAX_OVERLAP", "EDGE_MAX_ANGLE",
            "SPAN_MIN_WIDTH",
        )}
        if h_med > 0:
            cfg.TEXT_MAX_THICKNESS = max(10, int(round(
                self.opt.thickness_char_mult * h_med)))
            cfg.TEXT_MIN_WIDTH = max(8, int(round(0.5 * h_med)))
            cfg.TEXT_MIN_HEIGHT = max(2, int(round(0.5 * h_med)))
            cfg.EDGE_MAX_LENGTH = max(20, int(round(
                self.opt.edge_max_length_char_mult * h_med)))
            cfg.EDGE_MAX_OVERLAP = max(2.0, 0.1 * h_med)
            cfg.SPAN_MIN_WIDTH = max(30, int(round(10.0 * h_med)))
        else:
            cfg.TEXT_MAX_THICKNESS = max(10, int(round(dpi * 0.25)))
            cfg.TEXT_MIN_WIDTH = max(8, int(round(dpi * 0.10)))
            cfg.TEXT_MIN_HEIGHT = max(2, int(round(dpi * 0.01)))
            cfg.EDGE_MAX_LENGTH = max(100, int(round(dpi * 0.5)))
            cfg.EDGE_MAX_OVERLAP = max(2.0, dpi * 0.02)
            cfg.SPAN_MIN_WIDTH = max(30, W_img // 20)
        cfg.EDGE_MAX_ANGLE = 7.5
        try:
            rgb = cv2.cvtColor(ink, cv2.COLOR_GRAY2BGR)
            cinfos = line_contours(morphed)
            if not cinfos:
                return []
            pagemask = np.full((H_img, W_img), 255, dtype=np.uint8)
            spans = assemble_spans("trap", rgb, pagemask, cinfos)
            if self.opt.debug:
                widths = [int(getattr(c, "local_xrng", (0, 0))[1] -
                              getattr(c, "local_xrng", (0, 0))[0])
                          for c in cinfos]
                print(f"[Trap] cinfos={len(cinfos)} spans={len(spans)} "
                      f"span_counts={[len(s) for s in spans]} "
                      f"SPAN_MIN_WIDTH={cfg.SPAN_MIN_WIDTH} "
                      f"TEXT_MAX_THICK={cfg.TEXT_MAX_THICKNESS} "
                      f"cinfo_widths sample={widths[:10]}", flush=True)
        finally:
            for k, v in saved.items():
                setattr(cfg, k, v)

        bboxes: list[tuple[int, int, int, int]] = []
        span_masks: list[np.ndarray] = []
        for span in spans:
            xs: list[int] = []
            ys: list[int] = []
            sm = np.zeros((H_img, W_img), dtype=np.uint8)
            for ci in span:
                x, y, w, h = ci.rect
                xs.extend([x, x + w])
                ys.extend([y, y + h])
                sub = sm[y:y + h, x:x + w]
                tm = ci.mask
                if tm.dtype != np.uint8:
                    tm = tm.astype(np.uint8) * 255
                sub |= tm
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            bboxes.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0)))
            span_masks.append(sm)
        self._last_span_masks = span_masks
        return bboxes

    # ── orchestration ─────────────────────────────────────────────────
    def process(self, buf: ImageBuffer) -> ImageBuffer:
        """Column-quadrilateral + Zhang-He homography.

        The page is assumed to be a flat rectangle photographed off-axis,
        so its boundary in the image is a convex quadrilateral. We locate
        that quad from the body-text column (left/right column edges
        traced through the start/end of justified text lines; top/bottom
        from the first/last full-line baselines), recover its true aspect
        via Zhang-He (2002), and apply the single 4-point perspective
        transform.
        """
        if buf.meta.get("blank_page"):      # white: nothing to correct
            buf.meta["status"] = int(Status.SUCCESS)
            return buf
        # 1. Resolve a BW working image at analysis resolution. All
        # detection below runs on the downsampled frame; the quad scales
        # back exactly (4 corner points) and the final warpPerspective is
        # the only full-res operation.
        H_src, W_src = buf.buffer.shape[:2]
        # Reset per-call so a stale value from a prior scan (instances are
        # reused across the worker's lifetime) never leaks into this output.
        self._last_char_h_frac = 0.0
        src_dpi = float(buf.dpi or 0.0)
        ana_scale = 1.0
        analysis_dpi = src_dpi if src_dpi > 0 else self.opt.processing_dpi
        if (self.opt.processing_dpi and src_dpi > self.opt.processing_dpi):
            ana_scale = self.opt.processing_dpi / src_dpi
            analysis_dpi = self.opt.processing_dpi
        if ana_scale < 1.0:
            # NEAREST on BW preserves the 0/255 palette; AREA elsewhere.
            interp_dn = (cv2.INTER_NEAREST if buf.type == ImageType.BW
                         else cv2.INTER_AREA)
            small = cv2.resize(
                buf.buffer,
                (max(1, int(round(W_src * ana_scale))),
                 max(1, int(round(H_src * ana_scale)))),
                interpolation=interp_dn,
            )
        else:
            small = buf.buffer
        if buf.type == ImageType.BW:
            bw = small if small.ndim == 2 else to_gray(small)
        else:
            bw = binarize_fixed(small, 127)
        ink_arr = cv2.bitwise_not(bw) if bw.mean() > 127 else bw

        # Manual column quad (M9 #100). A keystone is a projective map from
        # four points, and those four points are exactly what a user can judge
        # better than the estimator on a page it reads wrong. Given them, the
        # whole detection — baselines, vanishing point, edge clustering — is
        # what is being overridden, so none of it runs, and the line-count
        # guard below (which exists to protect that detection) does not apply.
        # The quad arrives in this step's INPUT coordinates, full resolution.
        manual_quad = manual_value(buf, "quad", frame_wh=(W_src, H_src))
        if manual_quad is not None:
            try:
                quad = np.asarray(manual_quad, dtype=np.float64).reshape(4, 2)
            except (TypeError, ValueError):
                quad = None
            if quad is not None:
                # Still refuse a non-convex quad: it has no valid homography,
                # and a warp through one folds the page over itself. The area
                # floor is skipped — the size is the user's call.
                if not _is_convex(quad):
                    return self._fallback(
                        buf, reason="manual column quad not convex")
                out = self._rectify(buf, quad, {
                    "full_width_idxs": [], "vp_inlier_frac": 1.0,
                    "n_full_width": 0, "n_vblocks": 1, "n_vp_inliers": 0,
                    "column_edge_source": "manual",
                }, W_src=W_src, H_src=H_src, bw=bw, ana_scale=ana_scale,
                    baselines=[])
                # Stamp the OUTPUT: `_rectify` builds a fresh buffer, and the
                # base class only fills in keys the output lacks, so a stamp
                # on the input would not describe this step.
                stamp_manual(out, "quad")
                return out

        # 2. Line bboxes + baselines (analysis coords). Bboxes are kept
        # only as the "rectangle that contains the span"; ALL geometric
        # reasoning (full-width selection, column quad) runs on the
        # baseline endpoints (line estimates), the same way page-dewarp
        # does.
        meta_boxes = buf.meta.get("line_boxes") or []
        if self.opt.line_source == "meta" and meta_boxes:
            line_bboxes = [
                tuple(int(round(v * ana_scale)) for v in bb)
                for bb in meta_boxes
            ]
            self._last_source_label = "meta"
        else:
            # No shipped step writes `line_boxes` (a plugin may): with none
            # upstream, `meta` falls back to connectivity rather than failing
            # the page on an empty line set (#216).
            line_bboxes = self._line_bboxes_from_connectivity(bw, analysis_dpi)
            self._last_source_label = "connectivity"

        # Fit a baseline per bbox via robust bottom-contour scan. Drop
        # bboxes that can't be fit — they don't represent text lines.
        baselines: list[tuple[np.ndarray, np.ndarray]] = []
        baseline_bboxes: list[tuple[int, int, int, int]] = []
        span_masks_local = getattr(self, "_last_span_masks", None) or []
        # Which edge carries the binding. PageDetector stamps `page_side` on
        # a two-page spread: the LEFT page of a spread is bound on its RIGHT
        # edge, and vice versa. Unresolvable → side-agnostic behaviour.
        spine_side = None
        if getattr(self, "spine_aware", False):
            ps = str(buf.meta.get("page_side") or "").lower()
            spine_side = {"left": "right", "right": "left"}.get(ps)
        ink_w = ink_arr.shape[1]
        spine_arg = None
        if spine_side is not None:
            spine_arg = ((float(ink_w - 1) if spine_side == "right" else 0.0),
                         _SPINE_ZONE_FRAC * ink_w)
        for idx, bb in enumerate(line_bboxes):
            sm = (span_masks_local[idx]
                  if idx < len(span_masks_local) else None)
            bl = baseline_from_ink(ink_arr, bb, span_mask=sm, spine=spine_arg)
            if bl is None:
                continue
            baselines.append(bl)
            baseline_bboxes.append(bb)
        # Masks served their purpose — release (one full analysis frame
        # per span; kept alive across images otherwise).
        self._last_span_masks = []

        if self.debug_enabled():
            self.debug_save(bw, "0_input_bw", buf)
            vis = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
            for (x, y, w, h) in line_bboxes:
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 0), 1)
            for pL, pR in baselines:
                cv2.line(vis, (int(pL[0]), int(pL[1])),
                         (int(pR[0]), int(pR[1])), (255, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(vis, f"bboxes={len(line_bboxes)} baselines={len(baselines)} src={self._last_source_label}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)
            self.debug_save(vis, "1_line_bboxes", buf)

        if len(baselines) < self.opt.min_line_count:
            return self._fallback(buf, reason="too few lines", n_lines=len(baselines))

        # 3. Column quadrilateral via the decoupled estimator: VP from
        # all baselines (angles, RANSAC + TLS), L/R + top/bot anchors
        # from the full-width subset only. See aglaia-dev/private_docs/algorithms.md
        # §3.6.2.  The old `min_full_width_coverage` hard gate is gone:
        # angle evidence from short lines is no longer discarded, so the
        # only structural failure mode is < 3 full-width survivors
        # (returned as None by the helper).
        result = detect_column_quad_from_baselines(
            baselines,
            ransac_trials=self.opt.ransac_trials,
            ransac_eps_deg=self.opt.ransac_angle_eps_deg,
            edge_max_tilt_deg=self.opt.edge_max_tilt_deg,
            edge_cluster_gap_pct=self.opt.edge_cluster_gap_pct,
            vblock_gap_mult=self.opt.vblock_gap_mult,
            vblock_edge_tol_pct=self.opt.vblock_edge_tol_pct,
            spine_side=spine_side,
        )
        if result is None:
            return self._fallback(
                buf,
                reason="could not isolate column quadrilateral",
                n_lines=len(baselines),
            )
        quad, quad_info = result
        full_idxs = quad_info["full_width_idxs"]
        vp_inlier_frac = quad_info["vp_inlier_frac"]

        if self.debug_enabled():
            vis = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
            for i, (pL, pR) in enumerate(baselines):
                col = (0, 255, 0) if i in full_idxs else (0, 128, 255)
                cv2.line(vis, (int(pL[0]), int(pL[1])),
                         (int(pR[0]), int(pR[1])), col, 2, cv2.LINE_AA)
                cv2.circle(vis, (int(pL[0]), int(pL[1])), 4, col, -1)
                cv2.circle(vis, (int(pR[0]), int(pR[1])), 4, col, -1)
            cv2.putText(
                vis,
                f"full={len(full_idxs)}/{len(baselines)} "
                f"vblocks={quad_info.get('n_vblocks', 1)} "
                f"vp_inliers={quad_info['n_vp_inliers']} "
                f"({vp_inlier_frac:.2f})",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            self.debug_save(vis, "2_full_width", buf)

        if self.debug_enabled() and quad is not None:
            vis = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
            pts = quad.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts], True, (0, 0, 255), 2)
            for i, p in enumerate(quad.astype(int)):
                cv2.circle(vis, tuple(p), 6, (0, 0, 255), -1)
                cv2.putText(vis, str(i), tuple(p + 8), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 0, 255), 2)
            self.debug_save(vis, "3_column_quad", buf)

        # Share of the text the quad holds (#253) — measured here, where the
        # quad and the baselines share the analysis frame; a ratio, so it
        # needs no rescale.
        text_coverage = _text_coverage(baselines, quad)

        # Back to source coordinates — exact for the 4 corner points;
        # everything below (Zhang-He, margins, warp) is full-res.
        if ana_scale < 1.0:
            quad = quad / ana_scale

        # Sanity check: the quad must be convex and cover a meaningful fraction of the crop.
        if not _is_convex(quad):
            return self._fallback(buf, reason="column quad not convex")
        quad_area = _polygon_area(quad)
        crop_area = W_src * H_src
        if quad_area < self.opt.min_quad_area_ratio * crop_area:
            return self._fallback(buf, reason=f"column quad too small ({quad_area/crop_area:.2f})")

        # Keystone plausibility gate (#247; see the option block) and the
        # text-coverage rule (#253). Both judge the ESTIMATED quad only — a
        # manual quad is the user's call. They refuse through one path: the
        # coverage miss joins the gate's `keystone_refusal` list as
        # `text_coverage`, so a page refused by both says so, and a later step
        # (review flags, #249) reads one stable list whatever refused it. The
        # coverage rule is independent of `keystone_gate`: with the gate off
        # it still refuses, with the shape keys absent.
        gate_meta = self._keystone_gate(quad, int(quad_info["n_full_width"]))
        refusal = list(gate_meta["keystone_refusal"]) if gate_meta else []
        if (self.opt.min_text_coverage > 0
                and text_coverage < self.opt.min_text_coverage):
            refusal.append("text_coverage")
            if gate_meta is None:
                gate_meta = {"keystone_review": []}
        if gate_meta is not None:
            gate_meta["keystone_refusal"] = refusal
            gate_meta["keystone_plausible"] = not refusal
        if refusal:
            parts = [r for r in refusal if r != "text_coverage"]
            reasons = (["implausible keystone: " + ", ".join(parts)]
                       if parts else [])
            if "text_coverage" in refusal:
                reasons.append(
                    f"quad misses the text (holds {text_coverage:.0%} of the "
                    f"line length < {self.opt.min_text_coverage:.0%})")
            out = self._fallback(buf, reason="; ".join(reasons),
                                 n_lines=len(baselines))
            out.meta["n_full_width"] = int(quad_info["n_full_width"])
            out.meta["text_coverage"] = round(text_coverage, 4)
            out.meta.update(gate_meta)
            # Review flag (#249): a refused keystone is a page to look at —
            # "keystone skipped" must be visible, not silent.
            flag_for_review(out.meta, gate_meta["keystone_refusal"],
                            owner="trap", inherited=buf.meta)
            return out

        out = self._rectify(buf, quad, quad_info, W_src=W_src,
                            H_src=H_src, bw=bw, ana_scale=ana_scale,
                            baselines=baselines)
        out.meta["text_coverage"] = round(text_coverage, 4)
        if gate_meta is not None:
            out.meta.update(gate_meta)
            # Kept, but with a check that only flags (shear on strong
            # support): the warp is applied AND the page goes to review.
            # Only a rectified output — a later self-check fallback inside
            # `_rectify` already passed the page through.
            if out.meta.get("trapezoid_success"):
                flag_for_review(out.meta, gate_meta["keystone_review"],
                                owner="trap", inherited=buf.meta)
        return out

    def _keystone_gate(self, quad: np.ndarray,
                       n_full_width: int) -> Optional[dict]:
        """Measure the quad's shape and decide whether it is a keystone a
        camera could have produced on a deskewed page. None when the gate is
        off. `keystone_refusal` lists the checks that refuse the quad by
        stable name (`full_width`, `shear`, `convergence`, `side_ratio`) —
        empty when it is kept — and `keystone_review` those that only flag
        the page (`shear` on strong support), so a later step can act on them without parsing
        `fallback_reason`."""
        if not self.opt.keystone_gate:
            return None
        shape = _quad_shape(quad)
        lo, hi = self.opt.keystone_min_side_ratio, self.opt.keystone_max_side_ratio
        refusal = []
        review = []
        weak = n_full_width < self.opt.keystone_weak_support_full_width
        if n_full_width < self.opt.keystone_min_full_width:
            refusal.append("full_width")
        if abs(shape["shear_deg"]) > self.opt.keystone_max_shear_deg:
            (refusal if weak else review).append("shear")
        if (abs(shape["convergence_deg"]) > self.opt.keystone_max_convergence_deg
                and weak):
            refusal.append("convergence")
        if not (lo <= shape["tb_ratio"] <= hi and lo <= shape["lr_ratio"] <= hi):
            refusal.append("side_ratio")
        return {
            "keystone_plausible": not refusal,
            "keystone_refusal": refusal,
            "keystone_review": review,
            "keystone_shear_deg": round(shape["shear_deg"], 3),
            "keystone_convergence_deg": round(shape["convergence_deg"], 3),
            "keystone_tb_ratio": round(shape["tb_ratio"], 4),
            "keystone_lr_ratio": round(shape["lr_ratio"], 4),
        }

    def _rectify(self, buf, quad, quad_info, *, W_src, H_src, bw,
                 ana_scale, baselines):
        """Quad → axis-aligned rectangle: recover the aspect, build the
        homography, warp, and stamp the replay params.

        Shared by the estimated and the MANUAL quad (M9 #100) — a
        hand-drawn quad must land through exactly the same aspect
        recovery, margin and warp, or a corrected page would differ from
        an estimated one by more than its four corners."""
        # 4. Recover true aspect. Zhang-He is closed-form but very sensitive
        # to near-axis-aligned quads; sanity-check against bbox aspect and
        # fall back if the gap is implausible.
        w_bbox = (np.linalg.norm(quad[1] - quad[0])
                  + np.linalg.norm(quad[2] - quad[3])) / 2.0
        h_bbox = (np.linalg.norm(quad[3] - quad[0])
                  + np.linalg.norm(quad[2] - quad[1])) / 2.0
        bbox_aspect = float(w_bbox / max(h_bbox, 1.0))

        pp = None
        if self.opt.zhang_he_principal_point == "frame":
            stored = buf.meta.get("principal_point")
            if stored:
                pp = (float(stored[0][0]), float(stored[0][1]))
        zh_aspect, recovered_focal = zhang_he_aspect_and_focal(
            quad, (W_src, H_src), focal_px=None, principal_point=pp,
        )
        # Skew magnitude: how far the quad departs from axis-aligned.
        skew_px = max(
            abs(quad[0, 0] - quad[3, 0]),  # left edge x-drift
            abs(quad[1, 0] - quad[2, 0]),  # right edge x-drift
            abs(quad[0, 1] - quad[1, 1]),  # top edge y-drift
            abs(quad[3, 1] - quad[2, 1]),  # bottom edge y-drift
        )
        skew_ratio = skew_px / max(w_bbox, h_bbox, 1.0)

        if (zh_aspect is not None
                and skew_ratio >= self.opt.zhang_he_min_skew
                and abs(zh_aspect - bbox_aspect) / bbox_aspect
                    <= self.opt.zhang_he_max_drift):
            recovered_aspect = float(zh_aspect)
            mode_used = "metric_zhang_he"
        else:
            recovered_aspect = bbox_aspect
            mode_used = "bbox"

        margin_px = int(round(self.opt.margin_mm * buf.dpi / 25.4))

        # 5. Map the column quad to an axis-aligned rectangle at output DPI.
        h_pix = max(1.0, h_bbox)
        col_h = max(1, int(round(h_pix)))
        col_w = max(1, int(round(col_h * recovered_aspect)))
        dst_col = np.array([
            [0.0,         0.0],
            [col_w - 1.0, 0.0],
            [col_w - 1.0, col_h - 1.0],
            [0.0,         col_h - 1.0],
        ], dtype=np.float32)
        H_col = cv2.getPerspectiveTransform(quad.astype(np.float32), dst_col)

        # 5a. Self-check / auto-discard. A sound keystone keeps the text
        # baselines at least as horizontal as the source; a degenerate quad
        # (VP/edge fit gone astray) rotates them — the visible page slant.
        # Measure ALL baselines, not just the full-width subset: those define
        # the quad and so map to horizontal by construction (circular); the
        # interior / short lines are the honest witnesses of the global slant.
        # Push them through H_col and bail to passthrough if the correction
        # ADDS tilt beyond the bound.
        if self.opt.max_added_tilt_deg > 0 and len(baselines) >= 5:
            inv = 1.0 / ana_scale if ana_scale < 1.0 else 1.0
            src_lines = [(pL * inv, pR * inv) for pL, pR in baselines]
            before_tilt = _median_baseline_tilt(src_lines)
            warped = []
            for pL, pR in src_lines:
                pts = np.array([pL, pR], dtype=np.float64).reshape(-1, 1, 2)
                wpts = cv2.perspectiveTransform(
                    pts, H_col.astype(np.float64)).reshape(-1, 2)
                warped.append((wpts[0], wpts[1]))
            after_tilt = _median_baseline_tilt(warped)
            if after_tilt > before_tilt + self.opt.max_added_tilt_deg:
                return self._fallback(
                    buf,
                    reason=(f"correction would slant baselines "
                            f"{before_tilt:.1f}°→{after_tilt:.1f}°"),
                    n_lines=len(baselines),
                )

        # 6. Expand canvas so the full SOURCE image is preserved — nothing
        # outside the column quad gets cropped.
        src_corners = np.array(
            [[0, 0], [W_src - 1, 0], [W_src - 1, H_src - 1], [0, H_src - 1]],
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        warped_corners = cv2.perspectiveTransform(src_corners, H_col).reshape(-1, 2)
        x_min, y_min = warped_corners.min(axis=0)
        x_max, y_max = warped_corners.max(axis=0)
        tx = margin_px - x_min
        ty = margin_px - y_min
        T = np.array([[1.0, 0.0, tx],
                      [0.0, 1.0, ty],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        H_total = T @ H_col
        canvas_w = int(math.ceil(x_max - x_min)) + 2 * margin_px
        canvas_h = int(math.ceil(y_max - y_min)) + 2 * margin_px

        force_nearest = (buf.type == ImageType.BW)
        flag = _interp_flag(self.opt.interp, force_nearest=force_nearest)
        # White background outside the source. BORDER_REPLICATE smeared
        # dark binarizer artefacts at the source edge into large black
        # blobs in the expanded canvas; constant white avoids that.
        if buf.type == ImageType.BW or buf.buffer.ndim == 2:
            border_val = 255
        else:
            border_val = (255, 255, 255)
        rectified = cv2.warpPerspective(
            buf.buffer, H_total, (canvas_w, canvas_h),
            flags=flag, borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_val,
        )

        # 7. Validation. oob_fraction not meaningful here (canvas sized to
        # include all source); enforce only the aspect-ratio bound.
        oob = 0.0
        if not (1.0 / self.opt.max_aspect_ratio
                <= recovered_aspect
                <= self.opt.max_aspect_ratio):
            return self._fallback(buf, reason=f"recovered aspect {recovered_aspect:.2f} out of bounds")

        out = ImageBuffer(
            rectified, buf.type, dpi=buf.dpi,
            filestem=buf.filestem,
            parent=buf,
            scan_id=buf.scan_id,
            parent_node_id=buf.parent_node_id,
            pipeline_version_id=buf.pipeline_version_id,
            depth=buf.depth,
            branch_label=buf.branch_label,
        )
        # The input's meta (page_side, blank_page, …) and every coordinate key
        # (roi, erase, …, through H_total = `replay_transform`) are carried
        # onto this fresh buffer by the base class (#139).
        if not buf.meta.get("roi"):
            # No upstream ROI — use the rectified column quad as ROI.
            out.meta["roi"] = [
                [0.0, 0.0],
                [float(canvas_w - 1), 0.0],
                [float(canvas_w - 1), float(canvas_h - 1)],
                [0.0, float(canvas_h - 1)],
            ]
        out.meta.update({
            "trapezoid_success": True,
            "status": int(Status.SUCCESS),
            "n_baselines": len(baselines),
            "n_full_width": int(quad_info["n_full_width"]),
            "n_vblocks": int(quad_info.get("n_vblocks", 1)),
            "n_vp_inliers": int(quad_info["n_vp_inliers"]),
            "vp_inlier_frac": float(quad_info["vp_inlier_frac"]),
            "column_edge_source": quad_info["column_edge_source"],
            "column_quad": quad.tolist(),
            "recovered_aspect_w_h": recovered_aspect,
            "recovered_focal_px": recovered_focal,
            "H": H_total.tolist(),
            "mode_used": mode_used,
            "line_source": self._last_source_label,
            "oob_pct": oob,
            # Replay params: single 3x3 homography on the source buffer.
            "replay_kind": "perspective",
            "replay_params": {
                "H": H_total.tolist(),
                "canvas_wh": [int(canvas_w), int(canvas_h)],
                "src_wh": [int(W_src), int(H_src)],
            },
        })
        if self._last_char_h_frac > 0:
            out.meta["char_h_frac"] = self._last_char_h_frac
        if self.debug_enabled():
            self.debug_save(rectified, "4_rectified", buf)
            # Transform-grid overlay: sample a uniform grid on the output
            # canvas, project back through H_total^-1 to source, draw on
            # both the source (warp mesh) and the output (uniform mesh).
            try:
                H_inv = np.linalg.inv(H_total)
                step = max(40, min(canvas_w, canvas_h) // 16)
                xs = np.arange(0, canvas_w, step)
                ys = np.arange(0, canvas_h, step)
                src_vis = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
                dst_vis = rectified.copy()
                if dst_vis.ndim == 2:
                    dst_vis = cv2.cvtColor(dst_vis, cv2.COLOR_GRAY2BGR)
                # src_vis is the ANALYSIS-res bw; H_inv yields source
                # coords — scale down by ana_scale for drawing.
                for y in ys:
                    pts = np.array([[x, y] for x in xs], dtype=np.float32).reshape(-1, 1, 2)
                    src = (cv2.perspectiveTransform(pts, H_inv).reshape(-1, 2)
                           * ana_scale).astype(np.int32)
                    cv2.polylines(src_vis, [src], False, (0, 220, 60), 1, cv2.LINE_AA)
                    cv2.polylines(dst_vis, [pts.astype(np.int32).reshape(-1, 2)],
                                  False, (0, 220, 60), 1, cv2.LINE_AA)
                for x in xs:
                    pts = np.array([[x, y] for y in ys], dtype=np.float32).reshape(-1, 1, 2)
                    src = (cv2.perspectiveTransform(pts, H_inv).reshape(-1, 2)
                           * ana_scale).astype(np.int32)
                    cv2.polylines(src_vis, [src], False, (0, 220, 60), 1, cv2.LINE_AA)
                    cv2.polylines(dst_vis, [pts.astype(np.int32).reshape(-1, 2)],
                                  False, (0, 220, 60), 1, cv2.LINE_AA)
                pts = (quad * ana_scale).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(src_vis, [pts], True, (0, 0, 255), 2)
                self.debug_save(src_vis, "5_grid_source", buf)
                self.debug_save(dst_vis, "6_grid_rectified", buf)
            except Exception as e:
                print(f"[{self.name}] grid debug failed: {e}")
        return out

    # ── fallback path ─────────────────────────────────────────────────
    def _fallback(self, buf: ImageBuffer, *, reason: str, n_lines: int = 0) -> ImageBuffer:
        out = ImageBuffer(
            buf.buffer.copy(), buf.type, dpi=buf.dpi,
            filestem=buf.filestem,
            parent=buf,
            scan_id=buf.scan_id,
            parent_node_id=buf.parent_node_id,
            pipeline_version_id=buf.pipeline_version_id,
            depth=buf.depth,
            branch_label=buf.branch_label,
        )
        # Passthrough: image unchanged, no replay_params stamped, so the base
        # class carries the input's meta — roi and erase included — as it is
        # (#139). Default the ROI to the full image rect if there was none.
        if not buf.meta.get("roi"):
            h_img, w_img = buf.buffer.shape[:2]
            out.meta["roi"] = [
                [0.0, 0.0],
                [float(w_img - 1), 0.0],
                [float(w_img - 1), float(h_img - 1)],
                [0.0, float(h_img - 1)],
            ]
        out.meta.update({
            "trapezoid_success": False,
            "status": int(Status.REVIEW),
            "fallback_reason": reason,
            "n_baselines": n_lines,
            "line_source": self._last_source_label,
            "mode_used": "fallback_passthrough",
        })
        if self._last_char_h_frac > 0:
            out.meta["char_h_frac"] = self._last_char_h_frac
        return out


# ───────────────────────────────────────────────────────────────────────────
# Small inline helpers
# ───────────────────────────────────────────────────────────────────────────

def _apply_h(H: np.ndarray, p: np.ndarray) -> np.ndarray:
    pt = np.array([p[0], p[1], 1.0])
    out = H @ pt
    if abs(out[2]) < 1e-12:
        return out[:2]
    return out[:2] / out[2]


def _rotate_about(cx: float, cy: float, angle_deg: float) -> np.ndarray:
    th = math.radians(angle_deg)
    cos_t, sin_t = math.cos(th), math.sin(th)
    T_neg = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
    R = np.array([[cos_t, -sin_t, 0], [sin_t, cos_t, 0], [0, 0, 1]], dtype=np.float64)
    T_pos = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=np.float64)
    return T_pos @ R @ T_neg


def _line_tilt_deg(line: np.ndarray) -> float:
    """Tilt of a homogeneous line in degrees (horizontal = 0)."""
    a, b, _ = line.reshape(3)
    return math.degrees(math.atan2(-a, b))


def _median_baseline_tilt(lines) -> float:
    """Median absolute tilt (deg) of ``(pL, pR)`` baseline endpoint pairs;
    horizontal = 0. Lines too short to give a stable angle are skipped."""
    angs = []
    for pL, pR in lines:
        dx = float(pR[0] - pL[0])
        dy = float(pR[1] - pL[1])
        if abs(dx) < 4.0:
            continue
        angs.append(abs(math.degrees(math.atan2(dy, dx))))
    return float(np.median(angs)) if angs else 0.0


def _quad_shape(quad: np.ndarray) -> dict:
    """Shape of a TL/TR/BR/BL quad, as the keystone gate reads it.

    Edge tilts are from vertical, positive when the edge runs to the right
    going down. ``shear_deg`` is their mean (both sides leaning together),
    ``convergence_deg`` left minus right (positive = narrower at the
    bottom). ``tb_ratio`` = top / bottom length, ``lr_ratio`` = left / right.
    All are invariant to a uniform scale, so any frame will do."""
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    top = float(np.linalg.norm(q[1] - q[0]))
    bottom = float(np.linalg.norm(q[2] - q[3]))
    left = float(np.linalg.norm(q[3] - q[0]))
    right = float(np.linalg.norm(q[2] - q[1]))
    tilt_l = math.degrees(math.atan2(q[3, 0] - q[0, 0], q[3, 1] - q[0, 1]))
    tilt_r = math.degrees(math.atan2(q[2, 0] - q[1, 0], q[2, 1] - q[1, 1]))
    return {
        "shear_deg": 0.5 * (tilt_l + tilt_r),
        "convergence_deg": tilt_l - tilt_r,
        "tb_ratio": top / max(bottom, 1e-9),
        "lr_ratio": left / max(right, 1e-9),
    }


def _text_coverage(baselines, quad: np.ndarray) -> float:
    """Fraction of the total baseline length that lies inside the quad's
    x-range: each baseline counts the part of its x-extent between the
    quad's leftmost and rightmost corner. Horizontal only — lines above or
    below the quad (running head, footnotes) are not a miss; lines beside it
    (the other column of an index) are. 1.0 when there is no line length."""
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    qx0, qx1 = float(q[:, 0].min()), float(q[:, 0].max())
    total = inside = 0.0
    for pL, pR in baselines:
        x0, x1 = sorted((float(pL[0]), float(pR[0])))
        total += x1 - x0
        inside += max(0.0, min(x1, qx1) - max(x0, qx0))
    return inside / total if total > 0 else 1.0


def _is_convex(quad: np.ndarray) -> bool:
    """Sign of cross product is consistent around the quadrilateral."""
    n = quad.shape[0]
    signs = []
    for i in range(n):
        a = quad[(i + 1) % n] - quad[i]
        b = quad[(i + 2) % n] - quad[(i + 1) % n]
        signs.append(float(a[0] * b[1] - a[1] * b[0]))
    return all(s > 0 for s in signs) or all(s < 0 for s in signs)


def _polygon_area(quad: np.ndarray) -> float:
    """Shoelace area of an ordered 2D polygon."""
    x = quad[:, 0]
    y = quad[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
