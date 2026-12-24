# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Joint camera + page-surface fit (#257): one step in place of
`TrapezoidalCorrection` → `PageDewarper`.

Why. The default pipeline fits a planar keystone (the trap), then a cylinder
on the trap's output (the dewarp). The dewarp then sees `H ∘ K[R|t]`, a
general projective camera it cannot represent (f_x ≠ f_y, skew), the trap
fits curl as keystone on a curled page, and with pitch pinned by
`shear_cost` the dewarp depends on the trap for every vertical correction
(review W0–W2, W7). Here the page is fitted as the camera saw it:

- the input is the deskewed page crop. Every step before it (DPI resampling,
  the two deskews, the crop) is a similarity, so the crop is still a TRUE
  PINHOLE: the focal scaled by the resampling, the optical axis wherever
  PageDetector's `principal_point` meta (carried by every warp) puts it;
- one camera: the principal point FIXED there (no free (cx, cy) — that DOF
  only existed to absorb the trap's composed camera), the focal FITTED in
  ln f under a prior (the calibration when there is one, else a camera
  distance), the 6-DOF pose with pitch free;
- the cylinder + spine surface of PageDewarper, unchanged;
- text lines straight and horizontal on the page, AND the justified margins
  vertical (#254's anchors) — the vertical evidence that makes pitch and the
  focal observable. Margins are taken only with justified support, so a
  centred or ragged page contributes none;
- the same letter the same size everywhere (#321, `glyph_ruler.size_map`):
  the page's own ruler. It gives pitch and the scale along page-x, on a page
  without margins too. Font-size blocks (footnotes, quotations) each keep a
  free size, so only the slow variation is evidence.

The solve is PageDewarper's LM, in two stages: (1) the plain cubic with the
focal free, from both curl seeds; (2) PageDewarper's own solve at that focal
(multi-start, the free spine term kept by BIC). The output is an ordinary
`dewarp` stamp (a fixed principal point is the #60 10-parameter camera, its
(cx, cy) held), so replay, the debug view and the curl tuner read it as is.

Fallback. The joint fit needs evidence a page does not always have. The step
runs the shipped pair instead — the `pages_trap` + `pages_dewarp` steps of
`fallback_pipeline`, with their options — when:

- the page has a manual quad (a keystone decision the user made), or a curl
  or traced line drawn on the pair's dewarp;
- it has neither a justified margin nor enough separate letters, or is weak
  (too few / too short lines, #248):
  pose and focal are then unobservable, and the pair's gates and weak-page
  priors are the better answer. Not attempted, so not flagged;
- the joint fit is implausible: it failed or flagged itself (OOB ladder,
  stretch), its focal left [1/focal_max_ratio, focal_max_ratio] × the prior,
  the page's mean plane tilts more than `max_tilt_deg` off the optical axis, or the
  line ends of its margins sit more than `margin_max_rms_char` char heights
  (RMS) off the fitted vertical page lines. Flagged for review as
  `rectify:<check>`: a page where the model and the evidence disagree.

A pair result is stamped `replay_kind: "rectify"` with both stamps nested,
and replays as one backward map (the trap's homography folded into the
dewarp's sampling map — what the replay engine does for the two steps).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import cv2
import numpy as np

from aglaia import meta_schema as _ms
from aglaia.tr_noop import QT_TRANSLATE_NOOP
from aglaia.meta_schema import MetaKind
from aglaia.processors.manual import manual_value
from aglaia.processors.option_specs import _b, _f, _s
from aglaia.processors.PageDewarper import DewarpOption, PageDewarper
from aglaia.processors.TrapezoidalCorrection import TrapezoidalCorrection
from aglaia.Status import Status, flag_for_review


class _NotJoint(Exception):
    """Leave the joint fit and use the pair: the page cannot carry one (no
    margins, weak), or — `flag` — the fit under way is already implausible
    and the rest of it, the remap above all, would be wasted (#322)."""

    def __init__(self, reason: str, flag: bool = False):
        super().__init__(reason)
        self.flag = flag


@dataclass
class RectifierOption(DewarpOption):
    # The joint model's defaults, where they differ from PageDewarper's.
    principal_point: bool = True        # the 10-param camera, (cx, cy) held
    focal_from_calibration: bool = True
    margin_weight: float = 64.0
    margin_shear_cost: float = 0.0      # pitch free: the margins carry it
    slope_emphasis: float = 0.0         # foreshortening is in the camera now
    # Focal prior without a calibration: the camera's distance to the page.
    # The crop is at `dpi` px per inch ON THE PAGE, so a pinhole at distance
    # D has f = D·dpi/25.4 px — whatever the camera and its zoom.
    camera_distance_mm: float = 300.0
    focal_prior_sd: float = 0.3         # in ln f (uncalibrated)
    focal_prior_sd_calibrated: float = 0.05
    # Plausibility of the joint fit (see the module docstring).
    focal_max_ratio: float = 1.6
    max_tilt_deg: float = 25.0
    margin_max_rms_char: float = 0.5
    # The frozen-curl screen (#275) looks for a better basin than the seeds'.
    # Here it starts from a pose that is already fitted with every evidence:
    # it changed none of 1,091 real pages, for a fifth of the step's time.
    multistart_grid: bool = False
    # Letter sizes as evidence (#321), in units of the keypoint noise.
    glyph_weight: float = 1.0
    fallback_pipeline: str = "book_curved_x2"


_PIPELINES = Path(__file__).resolve().parents[1] / "config" / "pipelines"


class PageRectifier(PageDewarper):
    name: str = "PageRectifier"
    LABEL = QT_TRANSLATE_NOOP("ProcessingBlock", "Flatten page")
    SUMMARY = QT_TRANSLATE_NOOP(
        "ProcessingBlock",
        "Corrects the perspective and the curve of the page together.")
    OPTION_CLASS = RectifierOption
    PROVIDES_META = (PageDewarper.PROVIDES_META
                     | TrapezoidalCorrection.PROVIDES_META
                     | frozenset({"rectify_mode", "rectify_focal",
                                  "rectify_fallback"}))
    OPTIONAL_META = (PageDewarper.OPTIONAL_META
                     | TrapezoidalCorrection.OPTIONAL_META
                     | frozenset({"camera_distance_mm",
                                  "camera_distance_measured"}))
    # Two rows in the debug view (#322): the keystone's quad, then the
    # dewarp's controls. A quad is a keystone decision, so it sends the page
    # to the pair. A curl or a traced line belongs to the frame it was made
    # in: `mode: "joint"` for this step's camera, none for the pair's dewarp
    # (which is also what an edit from a trap + dewarp pipeline carries, and
    # it keeps its meaning here).
    EDITABLE: ClassVar[dict[str, MetaKind]] = {
        **TrapezoidalCorrection.EDITABLE, **PageDewarper.EDITABLE}
    EDIT_MODE: ClassVar[str | None] = "joint"
    OPTIONS = {
        # principal_point is forced (the held axis).
        **{k: v for k, v in PageDewarper.OPTIONS.items()
           if k != "principal_point"},
        "focal_from_calibration": _b(True,
                                     "Centre the focal prior on the camera "
                                     "calibration when there is one (tight); "
                                     "else on camera_distance_mm (loose).",
                                     advanced=True),
        "margin_weight": _f(64.0, 0.0, 1000.0, 4.0,
                            "Weight of the justified-margin constraints. They "
                            "are what makes pitch and the focal observable; "
                            "0 leaves the letter sizes alone to hold them.",
                            advanced=True),
        "glyph_weight": _f(1.0, 0.0, 100.0, 0.25,
                           "Weight of the letter sizes: the same letter has "
                           "the same size everywhere on the page. They give "
                           "pitch and the horizontal scale, on a page without "
                           "margins too. 0 = off.", advanced=True),
        "margin_shear_cost": _f(0.0, 0.0, 1000.0, 1.0,
                                "Pitch prior on a page with margins (0: pitch "
                                "free, as the camera frame needs).",
                                advanced=True),
        "slope_emphasis": _f(0.0, 0.0, 3.0, 0.25,
                             "Gutter x decompression (see PageDewarper). 0: "
                             "the fitted camera models the foreshortening.",
                             advanced=True),
        "camera_distance_mm": _f(300.0, 100.0, 2000.0, 10.0,
                                 "Focal prior without a calibration: camera "
                                 "to page distance. The focal is fitted; this "
                                 "is where the fit starts and what it is "
                                 "pulled toward."),
        "focal_prior_sd": _f(0.3, 0.01, 2.0, 0.05,
                             "Spread of the focal prior, in ln f, without a "
                             "calibration.", advanced=True),
        "focal_prior_sd_calibrated": _f(0.05, 0.005, 1.0, 0.01,
                                        "Spread of the focal prior, in ln f, "
                                        "with a calibration.", advanced=True),
        "focal_max_ratio": _f(1.6, 1.05, 10.0, 0.05,
                              "Fallback when the fitted focal is off the "
                              "prior by more than this factor.", advanced=True),
        "max_tilt_deg": _f(25.0, 1.0, 89.0, 1.0,
                           "Fallback when the page tilts more than this off "
                           "the optical axis.", advanced=True),
        "margin_max_rms_char": _f(0.5, 0.05, 5.0, 0.05,
                                  "Fallback when the margin line ends sit off "
                                  "the fitted vertical page lines by more "
                                  "than this, RMS, in char heights.",
                                  advanced=True),
        "fallback_pipeline": _s("book_curved_x2",
                                "Pipeline whose pages_trap + pages_dewarp "
                                "steps (and options) are the fallback.",
                                advanced=True),
    }
    MAIN_OPTIONS = {
        "camera_distance_mm": QT_TRANSLATE_NOOP("ProcessingBlock", "Camera distance (mm)"),
        "binding_side": QT_TRANSLATE_NOOP("ProcessingBlock", "Binding side"),
        "residual_mesh": QT_TRANSLATE_NOOP("ProcessingBlock", "Straighten the last bends"),
    }

    def __init__(self, options: RectifierOption):
        options.principal_point = True
        super().__init__(options)
        self.opt = options
        self._pair_steps = None
        self._in_joint = False
        # The camera distance of this page's capture, and whether it was
        # measured in that session (tight prior) or only remembered (loose).
        self._capture_mm: float | None = None
        self._measured = False
        self._diag: dict = {}

    # ── the joint fit: PageDewarper with a true camera ────────────────────

    def _page_focal(self, analysis_dpi: float, analysis_hw) -> float:
        """The focal PRIOR in the analysis crop's units (pix2norm of the
        padded crop: 2 / max(h, w)): the one of a camera at the distance
        measured for this capture (two cards, #391), the calibration's, or the
        one of a camera at the distance of the capture panel, or else at
        `camera_distance_mm` — f_px = D · dpi / 25.4."""
        if self._calib_focal_px is not None and not self._measured:
            return super()._page_focal(analysis_dpi, analysis_hw)
        h, w = int(analysis_hw[0]), int(analysis_hw[1])
        return (2.0 * float(self._capture_mm or self.opt.camera_distance_mm) * float(analysis_dpi)
                / 25.4 / float(max(h, w)))

    def _build_dewarp_problem(self, img_buf):
        meta = img_buf.meta or {}
        distance = meta.get("camera_distance_mm")
        self._capture_mm = float(distance) if distance else None
        self._measured = bool(distance and meta.get("camera_distance_measured"))
        ctx, early = super()._build_dewarp_problem(img_buf)
        if not self._in_joint or ctx is None:
            return ctx, early
        # The same evidence whether the curl is fitted or hand-set, so an edit
        # never moves a page to the other model.
        if self._sparse(ctx):
            raise _NotJoint("no_margins" if ctx.anchors is None else "weak")
        ctx.glyphs = self._glyph_scale(ctx)
        if ctx.anchors is None and ctx.glyphs is None:
            raise _NotJoint("no_margins")
        # The optical axis in the padded analysis crop, pix2norm'd. Absent
        # (a project processed before PageDetector stamped it, a pipeline
        # without PageDetector): the crop centre.
        sh, sw = ctx.small.shape[:2]
        scale = sw / float(ctx.img.shape[1])
        pp = img_buf.meta.get("principal_point")
        if pp:
            u = (float(pp[0][0]) + ctx.pad_px) * scale
            v = (float(pp[0][1]) + ctx.pad_px) * scale
        else:
            u, v = sw / 2.0, sh / 2.0
        s = 2.0 / max(sh, sw)
        cx, cy = (u - sw / 2.0) * s, (v - sh / 2.0) * s
        p = np.asarray(ctx.params, dtype=np.float64).copy()
        # solvePnP started from a centred optical axis: shift the camera so
        # the start projects where it did (exact at the page's depth).
        p[3] -= cx * p[5] / ctx.focal
        p[4] -= cy * p[5] / ctx.focal
        p[8], p[9] = cx, cy
        ctx.params = p.astype(np.float32)
        ctx.fixed_pp = True
        self._diag = {"focal_prior": float(ctx.focal),
                      "calibrated": (self._measured
                                     or self._calib_focal_px is not None),
                      "h_char_px": float(ctx.char_h_frac) * sh,
                      # every solve starts here: the live tuner solves again
                      # and again, and must land where one rerun lands
                      "start": (ctx.params.copy(), float(ctx.focal))}
        return ctx, None

    def _set_manual_curl(self, ctx, manual_curl) -> None:
        super()._set_manual_curl(ctx, manual_curl)
        if manual_curl is not None:
            # Here the margins are evidence on the CAMERA, whose pitch and
            # focal nothing else holds: a hand-set curl keeps them.
            ctx.anchors, ctx.anchor_init = self._merge_anchors(
                ctx.auto_anchors, ctx.traced_anchors)

    def _glyph_scale(self, ctx):
        """The page's letter sizes (#321), measured on the full-resolution
        crop along the detected text lines, in the solver's units — or None
        (off, or too few separate letters)."""
        if self.opt.glyph_weight <= 0.0:
            return None
        from aglaia.processors import glyph_ruler, lm_solver
        sh, sw = ctx.small.shape[:2]
        half, centre = max(sh, sw) / 2.0, np.array([sw / 2.0, sh / 2.0])
        scale = sw / float(ctx.img.shape[1])
        lines = []
        for sp in ctx.span_points:
            q = np.asarray(sp, dtype=np.float64).reshape(-1, 2)
            q = (q * half + centre) / scale
            lines.append(q[np.argsort(q[:, 0])])
        m = glyph_ruler.size_map(ctx.img, lines)
        if m is None:
            return None
        return lm_solver.GlyphScale(
            pts=(m.pts * scale - centre) / half, width=m.width, height=m.height,
            root_w=m.root_w, root_h=m.root_h,
            weight=self.opt.glyph_weight * self._cost_unit(ctx))

    def _solve_lm(self, ctx):
        """Stage 1: the plain cubic + margins with the focal free, from
        both curl seeds; then PageDewarper's own solve at that focal, from
        stage 1's pose. A hand-set curl is one solve: stage 1 with the sheet
        frozen. A fit that is already implausible stops here (`_NotJoint`),
        before the second stage or the remap (#322)."""
        if (not self._in_joint or not ctx.fixed_pp or self._flat_fit
                or (ctx.anchors is None and ctx.glyphs is None)):
            return super()._solve_lm(ctx)
        from aglaia.processors import lm_solver
        start, f0 = self._diag["start"]
        ctx.params, ctx.focal = start.copy(), f0
        sheet = (self._manual_sheet(ctx) if ctx.manual_curl is not None
                 else None)
        spine = sheet[3] if sheet else None
        sd = (self.opt.focal_prior_sd_calibrated if self._diag["calibrated"]
              else self.opt.focal_prior_sd)
        unit = self._cost_unit(ctx)
        obj = lm_solver.Objective(
            ctx.span_counts, ctx.dstpoints, focal=f0,
            shear_cost=self.margin_shear_cost, huber_delta=self.huber_delta,
            weights=ctx.weights, n_cam=ctx.n_cam, anchors=ctx.anchors,
            fixed_pp=True, focal_free=lm_solver.FocalFree(f0, unit / sd ** 2),
            glyphs=ctx.glyphs, spine=spine, **ctx.shape_kw)
        nc = ctx.n_cam
        nm = ctx.anchors.n_margin if ctx.anchors is not None else 0
        head = ctx.anchor_init if nm else np.zeros(0)
        best = None
        for seed in ([ctx.params] if sheet
                     else self._curl_seeds(ctx.params, ctx.binding_side)):
            seed = np.array(seed, dtype=np.float64)
            if sheet:
                seed[6:8] = sheet[:2]
            x0 = np.concatenate([seed[:nc], head, [math.log(f0)],
                                 seed[nc:]])
            fit = lm_solver.minimize(obj, x0, freeze_curl=sheet is not None)
            if best is None or fit.fun < best.fun:
                best = fit
        x = best.x
        ctx.focal = float(math.exp(x[nc + nm]))
        if nm:
            ctx.anchor_init = x[nc:nc + nm].copy()
        ctx.params = np.concatenate([x[:nc], x[nc + nm + 1:]]).astype(np.float32)
        if sheet:
            ctx.spine = spine
            return ctx.params
        ratio = ctx.focal / f0
        if not (1.0 / self.opt.focal_max_ratio <= ratio
                <= self.opt.focal_max_ratio):
            raise _NotJoint("focal", flag=True)
        out = super()._solve_lm(ctx)
        h = max(self._diag["h_char_px"], 1.0)
        if nm and (self._margin_rms_px(ctx, out)
                   > self.opt.margin_max_rms_char * h):
            raise _NotJoint("margins", flag=True)
        if self._tilt_deg(out, spine=ctx.spine,
                          x_support=self._x_support(out, ctx),
                          page_w=ctx.rough_dims[0],
                          **ctx.shape_kw) > self.opt.max_tilt_deg:
            raise _NotJoint("pose", flag=True)
        return out

    @staticmethod
    def _tilt_deg(params, *, spine, x_support, page_w, cubic_w=None,
                  soft_clip=False) -> float:
        """Angle between the optical axis and the normal of the page's MEAN
        PLANE over its text (#322). Not of the model's z = 0 plane, which is
        only a gauge: a slope of the sheet and a turn of the camera cancel,
        and sound right-hand pages sit at 25-35° of one against the other
        (the page itself: 3-7°)."""
        from aglaia.processors import sheet_models
        p = np.asarray(params, dtype=np.float64)
        x = np.linspace(*(x_support or (0.0, float(page_w))), 64)
        z = np.asarray(sheet_models.cylindrical_z(
            x, p[6], p[7], spine=spine, x_support=x_support, cubic_w=cubic_w,
            soft_clip=soft_clip), dtype=np.float64)
        n = _rodrigues(p[:3]) @ np.array([-np.polyfit(x, z, 1)[0], 0.0, 1.0])
        return math.degrees(math.acos(min(1.0, abs(n[2]) / np.linalg.norm(n))))

    @staticmethod
    def _margin_rms_px(ctx, params) -> float:
        """How far the margins' line ends sit from vertical page lines under
        the FINAL fit, RMS in analysis px: each anchor's observed line end is
        carried back onto its line (the page-x where the projection of
        (x, y_i, z(x)) meets it — a few Gauss-Newton steps), and the page-x
        of the ends of one margin should then be one value. Page units are
        image units at the page centre (pix2norm), hence the px scale."""
        from aglaia.processors.sheet_models import project_xy_model
        a = ctx.anchors
        p = np.asarray(params, dtype=np.float64)
        ys = p[ctx.n_cam + a.span]
        kw = dict(focal_length=ctx.focal, n_cam=ctx.n_cam, spine=ctx.spine,
                  **ctx.shape_kw)
        x = np.asarray(ctx.anchor_init, dtype=np.float64)[a.margin].copy()
        h = 1e-4
        for _ in range(6):
            u0 = project_xy_model(np.c_[x, ys], p, **kw).reshape(-1, 2)
            u1 = project_xy_model(np.c_[x + h, ys], p, **kw).reshape(-1, 2)
            j = (u1 - u0) / h
            r = u0 - a.dst
            x -= (j * r).sum(1) / np.maximum((j * j).sum(1), 1e-12)
        dev = np.concatenate([x[a.margin == m] - np.median(x[a.margin == m])
                              for m in range(a.n_margin)])
        sh, sw = ctx.small.shape[:2]
        return float(np.sqrt(np.mean(dev * dev)) * max(sh, sw) / 2.0)

    # ── the step: joint, or the pair ──────────────────────────────────────

    def process(self, img_buf):
        if self._in_joint:              # a failure-ladder rung re-enters
            return PageDewarper.process(self, img_buf)
        if img_buf.meta.get("blank_page"):      # white: nothing to flatten
            img_buf.meta["status"] = int(Status.SUCCESS)
            return img_buf
        saved = (img_buf.buffer, img_buf.type, img_buf.dpi,
                 copy.deepcopy(img_buf.meta))
        reason, flag = None, False
        if manual_value(img_buf, "quad") is not None:
            reason = "manual_quad"
        elif self._pair_edits(img_buf):
            reason = "manual_pair"
        else:
            self._in_joint, self._diag = True, {}
            try:
                out = PageDewarper.process(self, img_buf)
            except _NotJoint as e:
                reason, flag = str(e), e.flag
            finally:
                self._in_joint = False
            if reason is None:
                reason = self._implausible(out)
                flag = reason is not None
            if reason is None:
                out.meta["rectify_mode"] = "joint"
                out.meta["rectify_focal"] = float(
                    out.meta["replay_params"]["focal_length"])
                return out
        img_buf.buffer, img_buf.type, img_buf.dpi = saved[:3]
        img_buf.meta = saved[3]
        return self._pair(img_buf, reason, flag)

    @staticmethod
    def _pair_edits(img_buf) -> bool:
        """The page carries a curl or a traced line made on the pair's
        dewarp: they only mean something there."""
        made = [manual_value(img_buf, "curl"),
                *(manual_value(img_buf, "lines") or [])]
        return any(isinstance(m, dict) and not m.get("mode") for m in made)

    def _implausible(self, out) -> str | None:
        """Why a finished joint fit is not believable, or None. The checks on
        the camera ran inside the solve; the rest is here."""
        m = out.meta
        rp = m.get("replay_params") if m.get("replay_kind") == "dewarp" else None
        if not m.get("success") or rp is None:
            return "joint_failed"
        if self._manual_curl(out) is not None:
            return None                 # the user's model, not an estimate
        if any(str(r).startswith("dewarp:") for r in m.get("review_reasons") or []):
            return "joint_review"
        from aglaia.processors.lm_solver import SpineCurl
        tilt = self._tilt_deg(
            rp["params"], spine=SpineCurl.from_dict(rp.get("spine")),
            x_support=rp.get("x_support"), page_w=rp["page_dims"][0],
            cubic_w=rp.get("cubic_w"), soft_clip=bool(rp.get("soft_clip")))
        return "pose" if tilt > self.opt.max_tilt_deg else None

    def _pair_processors(self):
        """The fallback steps, built once per worker from the fallback
        pipeline's YAML — the pair exactly as that pipeline ships it."""
        if self._pair_steps is None:
            import dataclasses

            import yaml

            from aglaia.processors.TrapezoidalCorrection import TrapezoidalOption
            name = str(self.opt.fallback_pipeline)
            path = Path(name) if name.endswith((".yaml", ".yml")) else \
                _PIPELINES / f"{name}.yaml"
            steps = yaml.safe_load(path.read_text()).get("pipeline", [])

            def opts(proc, cls, extra):
                step = next(s for s in steps if s.get("processor") == proc)
                o = {**(step.get("options") or {}), **extra}
                valid = {f.name for f in dataclasses.fields(cls)}
                return cls(**{k: v for k, v in o.items() if k in valid})

            cam = {k: getattr(self.opt, k) for k in (
                "camera_matrix", "camera_matrix_resolution", "camera_dpi")}
            self._pair_steps = (
                TrapezoidalCorrection(opts("TrapezoidalCorrection",
                                           TrapezoidalOption, {})),
                PageDewarper(opts("PageDewarper", DewarpOption, cam)))
        return self._pair_steps

    def _pair(self, img_buf, reason: str, flag: bool):
        """TrapezoidalCorrection → PageDewarper on this page, stamped as one
        step (see `replay_transform`)."""
        trap, dewarp = self._pair_processors()
        geo = [k for k in (img_buf.meta or {})
               if (_ms.kind_of(k) is not None and _ms.kind_of(k).geometric)]
        mid = trap.run(img_buf)
        tp = mid.meta.get("replay_params") if mid.meta.get(
            "replay_kind") == "perspective" else None
        mid_wh = [int(mid.buffer.shape[1]), int(mid.buffer.shape[0])]
        for k in ("replay_kind", "replay_params"):
            mid.meta.pop(k, None)
        # The trap's records (column quad, H, line boxes) are in the trap's
        # input frame, which is this step's: the dewarp's warp drops them,
        # this step keeps them for its debug view and the review screen.
        records = {k: v for k, v in mid.meta.items()
                   if _ms.kind_of(k) is MetaKind.RECORD_GEOM}
        out = dewarp.run(mid)
        out.meta.update(records)
        dp = out.meta.get("replay_params") if out.meta.get(
            "replay_kind") == "dewarp" else None
        out.meta.pop("replay_kind", None)
        out.meta.pop("replay_params", None)
        if tp is not None or dp is not None:
            out.meta["replay_kind"] = "rectify"
            out.meta["replay_params"] = {"mode": "pair", "trap": tp,
                                         "dewarp": dp, "mid_wh": mid_wh}
        # The two inner steps carried the page's coordinates in two hops;
        # drop them so this step's own carry moves them in one, through the
        # stamped composite — the transform replay uses (and an output that
        # matches it exactly).
        for k in geo:
            out.meta.pop(k, None)
        out.meta["rectify_mode"] = "pair"
        out.meta["rectify_fallback"] = reason
        flag_for_review(out.meta, [reason] if flag else [], owner="rectify")
        return out

    # ── replay ────────────────────────────────────────────────────────────

    @classmethod
    def replay_transform(cls, params, in_wh):
        """A joint stamp is a PageDewarper stamp. A pair stamp is the trap's
        homography then the dewarp's sampling map, as one backward map: the
        dewarp's source points (its input frame, unpadded) carried back
        through H⁻¹ — the fold the replay engine applies to the two steps."""
        if not isinstance(params, dict) or params.get("mode") != "pair":
            return PageDewarper.replay_transform(params, in_wh)
        tp, dp = params.get("trap"), params.get("dewarp")
        trap = (TrapezoidalCorrection.replay_transform(tp, in_wh)
                if tp is not None else None)
        if dp is None:
            return trap
        from aglaia.processors.replay_transform import SampleMapTransform
        mid_wh = trap.out_wh if trap is not None else tuple(in_wh)
        mid_hw = (int(mid_wh[1]), int(mid_wh[0]))
        Hi = (np.linalg.inv(np.asarray(trap.H, np.float64))
              if trap is not None else None)

        def _back(mx, my, pad):
            x = np.asarray(mx, np.float64) - pad
            y = np.asarray(my, np.float64) - pad
            if Hi is not None:
                w = Hi[2, 0] * x + Hi[2, 1] * y + Hi[2, 2]
                x, y = ((Hi[0, 0] * x + Hi[0, 1] * y + Hi[0, 2]) / w,
                        (Hi[1, 0] * x + Hi[1, 1] * y + Hi[1, 2]) / w)
            return x.astype(np.float32), y.astype(np.float32)

        def make_map(_in_hw):
            mx, my, pad = PageDewarper._replay_sample_map(mid_hw, dp)
            return (*_back(mx, my, pad), 0)

        def make_coarse(_in_hw):
            mx, my, pad, sx, sy = PageDewarper._replay_sample_map(
                mid_hw, dp, coarse=True)
            return (*_back(mx, my, pad), 0, sx, sy)

        return SampleMapTransform(make_map, make_coarse_map=make_coarse)

    @classmethod
    def forward_transform(cls, params, in_wh, out_wh):
        """As PageDewarper, plus the pair whose dewarp passed through: the
        trap's homography, then the dewarp's padding."""
        if (isinstance(params, dict) and params.get("mode") == "pair"
                and params.get("dewarp") is None):
            from aglaia.processors.replay_transform import AffineTransform
            trap = cls.replay_transform(params, in_wh)
            pad = (out_wh[0] - trap.out_wh[0]) / 2.0
            T = np.array([[1.0, 0.0, pad], [0.0, 1.0, pad], [0.0, 0.0, 1.0]])
            return AffineTransform(T @ np.asarray(trap.H, np.float64),
                                   (int(out_wh[0]), int(out_wh[1])))
        return super().forward_transform(params, in_wh, out_wh)

    # ── debug view / op log ───────────────────────────────────────────────

    @classmethod
    def curl_tuner(cls, options, buf, meta):
        """The joint fit's own solve, or on a pair page the pair's dewarp
        behind its keystone — whichever a rerun of this node runs."""
        from aglaia.processors.curl_tuner import CurlTuner
        step = cls(options)
        if meta.get("rectify_mode") != "pair":
            step._in_joint = True
            return CurlTuner(step, buf)
        trap, dewarp = step._pair_processors()
        mid = trap.run(buf)
        for k in ("replay_kind", "replay_params"):
            mid.meta.pop(k, None)
        return CurlTuner(dewarp, mid)

    @classmethod
    def debug_rows(cls, meta: dict) -> list[dict]:
        """The debug view's two rows for a node of this step: what each is
        called, which fields it edits, and the meta it shows — for the pair's
        dewarp, that dewarp's own stamp."""
        sheet = dict(meta)
        rp = meta.get("replay_params") or {}
        if meta.get("replay_kind") == "rectify":
            sheet.pop("replay_kind")
            sheet["replay_params"] = rp.get("dewarp") or {}
            if rp.get("dewarp"):
                sheet["replay_kind"] = "dewarp"
        key = {k: v for k, v in meta.items()
               if k not in ("replay_kind", "replay_params")}
        if rp.get("trap"):
            key["replay_params"] = rp["trap"]
        return [{"label": "keystone", "meta": key,
                 "edits": tuple(TrapezoidalCorrection.EDITABLE)},
                {"label": "sheet", "meta": sheet,
                 "edits": tuple(PageDewarper.EDITABLE)}]

    @classmethod
    def render_debug(cls, img, parent, meta, siblings=None):
        """The two panes of `debug_rows`. The pair's dewarp is drawn on the
        keystone's output, the image it was fitted on."""
        from aglaia.storage import debug_renderers as _dr
        src = parent if parent is not None else img
        key, sheet = (r["meta"] for r in cls.debug_rows(meta))
        if meta.get("rectify_mode") != "pair":
            return [*_dr._joint_keystone_renderer(src, sheet),
                    *_dr._dewarp_renderer(img, parent, sheet)]
        mid = src
        if key.get("replay_params"):
            t = TrapezoidalCorrection.replay_transform(
                key["replay_params"], src.shape[1::-1])
            mid = cv2.warpPerspective(
                src, np.asarray(t.H, np.float64), t.out_wh,
                borderValue=(255,) * (1 if src.ndim == 2 else 3))
        return [*_dr._trap_renderer(mid, src, key),
                *_dr._dewarp_renderer(img, mid, sheet)]

    @classmethod
    def summary(cls, meta: dict) -> str:
        mode = meta.get("rectify_mode")
        head = (f"pair ({meta.get('rectify_fallback')})" if mode == "pair"
                else f"joint f={meta['rectify_focal']:.2f}"
                if mode == "joint" and meta.get("rectify_focal") else "")
        tail = PageDewarper.summary(meta)
        return " · ".join(p for p in (head, tail) if p)


def _rodrigues(rvec) -> np.ndarray:
    from aglaia.processors.lm_solver import _rodrigues as r
    return r(np.asarray(rvec, dtype=np.float64))


__all__: list[Any] = ["PageRectifier", "RectifierOption"]
