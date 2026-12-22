# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The REAL result of a manual curl, cheaply, for the debug view (#273).

A hand-set curl is frozen and the pose re-fitted around it
(`PageDewarper._solve_lm`). The old live preview drew the new curl with the
OLD pose, and the two disagree by far more than "a little": on D12 tilt +0.05
moved the preview 6 px and the real output 57 px; arch +0.10 made the output
jump ~940 px (the pose changes basin). The user was tuning blind.

`CurlTuner` builds the page's dewarp problem ONCE (spans, keypoints — the
expensive half, ~0.5 s) and then answers each slider position with the same
frozen-curl solve a rerun makes (~25 ms), the page dims and zoom the remap
would use, and a low-resolution output. Same code path as the rerun, so the
preview is the result, not an estimate of it. No Qt here: the debug view runs
it on a worker thread.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np


class TunerUnavailable(Exception):
    """This page cannot be tuned live: the dewarp passed it through (too few
    spans, …) or the backend is not LM, which alone honours a manual curl."""


@dataclass
class CurlFit:
    """One frozen-curl solve: the curl asked for and what the rerun would
    stamp for it."""
    curl: dict
    #: The `replay_params` the step would stamp — feed it to
    #: `debug_renderers.dewarp_grid_lattice` for the grid on the source.
    replay_params: dict
    #: Final robust reprojection cost per keypoint (`dewarp_cost`).
    cost: Optional[float]
    #: Output size (w, h) at full resolution.
    out_wh: tuple[int, int]
    #: Worst out-of-bounds reach of the remap, in px (the `max_oob` gate).
    oob: float
    #: Whether the rerun would fail the `max_oob` gate (and walk the failure
    #: ladder to a gray page) unless the page is forced.
    oob_fail: bool
    _grid: Any = field(default=None, repr=False)


class CurlTuner:
    """Live frozen-curl solves on one page.

    `dewarper` is the step's own `PageDewarper` (built from the step's
    options); `buf` is the step's INPUT buffer with the page's manual
    overrides on its meta, as the chain hands it over. The curl override is
    ignored — each `solve` sets its own — but `force` and `binding_side`
    are honoured, since they change the problem."""

    def __init__(self, dewarper, buf):
        if getattr(dewarper, "backend", None) != "lm":
            raise TunerUnavailable("only the LM backend honours a manual curl")
        self.pdw = dewarper
        b = copy.copy(buf)
        b.meta = copy.deepcopy(buf.meta or {})
        b.buffer = np.ascontiguousarray(buf.buffer).copy()
        mo = dict(b.meta.get("manual_overrides") or {})
        mo.pop("curl", None)
        if mo:
            b.meta["manual_overrides"] = mo
        else:
            b.meta.pop("manual_overrides", None)
        self._forced = bool(mo.get("force"))
        ctx, early = dewarper._build_dewarp_problem(b)
        if early is not None:
            raise TunerUnavailable(
                str((early.meta or {}).get("fallback_reason")
                    or "the dewarp passed this page through"))
        self.ctx = ctx
        self._small: dict[float, np.ndarray] = {}

    def solve(self, curl: dict) -> CurlFit:
        """The rerun's frozen-curl fit for `curl` = {alpha, beta, gamma}."""
        from aglaia.processors import sheet_models
        from aglaia.processors.PageDewarper import SuppressOutput

        pdw, ctx = self.pdw, self.ctx
        curl = {k: float(curl.get(k, 0.0) or 0.0)
                for k in ("alpha", "beta", "gamma")}
        ctx.manual_curl = dict(curl)
        ctx.spine = None
        with SuppressOutput():
            params = pdw._solve_lm(ctx)
        spine = ctx.spine
        x_support = pdw._x_support(params, ctx)
        # Page dims and zoom exactly as `_finish_dewarp` sizes the remap,
        # divergence guards included.
        with SuppressOutput():
            page_dims = sheet_models.get_page_dims_model(
                ctx.corners, ctx.rough_dims, params,
                focal_length=pdw.focal_length, n_cam=ctx.n_cam, spine=spine,
                x_support=x_support)
        if np.any(page_dims < 0):
            page_dims = ctx.rough_dims
        if float(np.max(np.abs(page_dims))) > pdw._PAGE_DIM_SANE:
            page_dims = ctx.rough_dims
        zoom = pdw._scale_zoom(ctx.rough_dims, page_dims)
        img = ctx.img
        rp = {
            "params": params.tolist(),
            "page_dims": [float(page_dims[0]), float(page_dims[1])],
            "src_shape": [int(img.shape[0]), int(img.shape[1])],
            "pad_px": int(ctx.pad_px),
            "zoom": float(zoom),
            "decimate": int(pdw.cfg.REMAP_DECIMATE),
            "sheet_model": "cylindrical",
            "model_dims": [float(ctx.model_dims[0]), float(ctx.model_dims[1])],
            "focal_length": float(pdw.focal_length),
            "camera_np": int(ctx.n_cam),
            "spine": spine.as_dict() if spine is not None else None,
            "slope_emphasis": float(ctx.slope_emphasis),
            "x_support": x_support,
        }
        grid = pdw._sample_grid(
            img.shape[0], img.shape[1], params=params,
            page_dims_w=page_dims[0], page_dims_h=page_dims[1],
            decimate=pdw.cfg.REMAP_DECIMATE, zoom=zoom,
            focal=pdw.focal_length, n_cam=ctx.n_cam, spine=spine,
            slope_emphasis=ctx.slope_emphasis, x_support=x_support)
        pts = grid[0].reshape(-1, 2)
        oh, ow = img.shape[:2]
        oob = float(max(0.0, -pts[:, 0].min(), pts[:, 0].max() - (ow - 1),
                        -pts[:, 1].min(), pts[:, 1].max() - (oh - 1)))
        return CurlFit(curl=curl, replay_params=rp,
                       cost=pdw._robust_cost(params, ctx),
                       out_wh=(int(grid[2]), int(grid[3])), oob=oob,
                       oob_fail=(oob > pdw.max_oob and not self._forced),
                       _grid=grid)

    #: "Find a better fit" (#274): the automatic fit can sit in a basin whose
    #: objective is 15-30x worse than a point the sliders can reach, and
    #: nobody finds that point by hand. The seeds are a coarse grid of the
    #: sliders' own space, each solved FROZEN — so a candidate is reproduced
    #: exactly by storing its curl.
    CANDIDATE_SLOPES = (-0.1, 0.0, 0.1)
    CANDIDATE_GAMMAS = (0.0, 0.05, -0.05, 0.10, -0.10)
    #: Two candidates whose grids differ by less than this, mean px on the
    #: source, are the same page to the eye; the cheaper one is kept.
    CANDIDATE_DISTINCT_PX = 4.0
    #: Page size sanity, against the keystone's rough page: the objective
    #: does not see the x-scale, and on G1 a candidate with the same cost as
    #: the shipped fit came out 3.5x too wide.
    CANDIDATE_DIMS = (0.5, 2.0)

    def candidates(self, n: int = 4, progress=None) -> list[CurlFit]:
        """Up to `n` visually distinct frozen-curl fits, cheapest first;
        `progress(done, total)` after each solve.

        Two stages, so the search stays near two seconds: the 3×3 grid of
        (α, β) with no spine term, then the γ values on the `n` best of
        those, keeping each (α, β)'s best γ — γ mostly refines a shape, and
        a gallery of one shape at four γ would offer no choice. Fits that
        would fail the `max_oob` gate, or whose page size is far from the
        rough page, are dropped. A human picks among the rest: the cost alone
        cannot tell a straight page from a stretched one."""
        from aglaia.storage.debug_renderers import dewarp_grid_lattice

        lo, hi = self.CANDIDATE_DIMS
        rw, rh = (float(v) for v in self.ctx.rough_dims)
        slopes = [(a, b) for a in self.CANDIDATE_SLOPES
                  for b in self.CANDIDATE_SLOPES]
        gammas = ([g for g in self.CANDIDATE_GAMMAS if g]
                  if self.pdw._spine_axis(self.ctx) is not None else [])
        total = len(slopes) + n * len(gammas)
        done = 0

        def fit_of(a, b, g):
            nonlocal done
            try:
                fit = self.solve({"alpha": a, "beta": b, "gamma": g})
            except Exception:  # noqa: BLE001 — one seed, not the search
                fit = None
            done += 1
            if progress is not None:
                progress(done, total)
            if fit is None or fit.cost is None or not np.isfinite(fit.cost):
                return None
            pw, ph = fit.replay_params["page_dims"]
            if fit.oob_fail or not (lo < pw / rw < hi and lo < ph / rh < hi):
                return None
            return fit

        best = {}
        for a, b in slopes:
            fit = fit_of(a, b, 0.0)
            if fit is not None:
                best[(a, b)] = fit
        for ab in sorted(best, key=lambda k: best[k].cost)[:n]:
            for g in gammas:
                fit = fit_of(*ab, g)
                if fit is not None and fit.cost < best[ab].cost:
                    best[ab] = fit
        if progress is not None and done < total:
            progress(total, total)
        picked: list[CurlFit] = []
        grids: list[np.ndarray] = []
        for fit in sorted(best.values(), key=lambda f: f.cost):
            grid = dewarp_grid_lattice(fit.replay_params, 9, 14)
            if any(np.linalg.norm(grid - g, axis=-1).mean()
                   < self.CANDIDATE_DISTINCT_PX for g in grids):
                continue
            picked.append(fit)
            grids.append(grid)
            if len(picked) == n:
                break
        return picked

    def render(self, fit: CurlFit, max_side: int = 900) -> np.ndarray:
        """The output of `fit`, its longer side at most `max_side` px.

        The decimated sampling grid is in source pixels; scaling both the
        source and the grid by `s` gives the same remap at a fraction of the
        cost (~10 ms instead of the full-resolution remap's hundreds)."""
        image_points, grid_shape, tw, th, _, _ = fit._grid
        s = min(1.0, float(max_side) / max(tw, th, 1))
        src = self._small.get(s)
        if src is None:
            img = self.ctx.img
            src = (img if s >= 1.0 else cv2.resize(
                img, (max(1, round(img.shape[1] * s)),
                      max(1, round(img.shape[0] * s))),
                interpolation=cv2.INTER_AREA))
            self._small = {s: src}
        w, h = max(1, round(tw * s)), max(1, round(th * s))
        mx = image_points[:, 0, 0].reshape(grid_shape).astype(np.float32) * s
        my = image_points[:, 0, 1].reshape(grid_shape).astype(np.float32) * s
        mx = cv2.resize(mx, (w, h), interpolation=cv2.INTER_LINEAR)
        my = cv2.resize(my, (w, h), interpolation=cv2.INTER_LINEAR)
        border = 255 if src.ndim == 2 else (255, 255, 255)
        return cv2.remap(src, mx, my, cv2.INTER_LINEAR, None,
                         cv2.BORDER_CONSTANT, border)


def tuner_for_node(conn, node_id: int, *, options=None,
                   overrides: Optional[dict] = None) -> CurlTuner:
    """A `CurlTuner` for the dewarp node `node_id` of an open project.

    The input is the node's PARENT, decoded exactly as a branch rerun decodes
    it (`IntegratedProcessingChain._worker_loop.load_ref`), with `overrides`
    (the page's `manual_overrides`) on its meta as the chain puts them.
    `options` is the step's option object as the running chain holds it
    (calibration injected); without it the step is rebuilt from the node's
    pipeline version, with no calibration."""
    import io
    import json

    from PIL import Image

    from aglaia.ImageBuffer import ImageBuffer, ImageType
    from aglaia.processors.PageDewarper import PageDewarper

    node = conn.execute(
        "SELECT parent_id, step_name, pipeline_version_id FROM nodes "
        "WHERE id = ?", (int(node_id),)).fetchone()
    if node is None or node["parent_id"] is None:
        raise TunerUnavailable("no input node")
    parent = conn.execute(
        "SELECT n.meta_json, i.blob, i.type, i.dpi FROM nodes n "
        "JOIN images i ON i.id = n.image_id WHERE n.id = ?",
        (int(node["parent_id"]),)).fetchone()
    if parent is None:
        raise TunerUnavailable("the input image is not stored")
    pil = Image.open(io.BytesIO(bytes(parent["blob"])))
    itype = str(parent["type"])
    arr = np.asarray(pil.convert("L" if itype in ("BW", "GRAY") else "RGB"))
    buf = ImageBuffer(np.ascontiguousarray(arr), ImageType(itype),
                      dpi=float(parent["dpi"] or 300.0))
    try:
        buf.meta = json.loads(parent["meta_json"] or "{}") or {}
    except Exception:
        buf.meta = {}
    if overrides:
        buf.meta["manual_overrides"] = dict(overrides)
    if options is None:
        options = _options_from_pipeline(conn, node["pipeline_version_id"],
                                         node["step_name"])
    return CurlTuner(PageDewarper(options), buf)


def _options_from_pipeline(conn, pipeline_version_id, step_name):
    """The step's options from the stored pipeline YAML, built as
    `Initializer.create_processing_chain` builds them (no calibration)."""
    import dataclasses
    from types import SimpleNamespace

    import yaml
    from slugify import slugify

    from aglaia.processors.registry import get_processor

    row = conn.execute("SELECT yaml_text FROM pipeline_versions WHERE id = ?",
                       (pipeline_version_id,)).fetchone()
    spec = yaml.safe_load(row["yaml_text"]) if row else None
    for idx, step in enumerate((spec or {}).get("pipeline") or [], 1):
        name = step.get("name", step.get("processor"))
        if f"{idx:02d}_{slugify(name, separator='_')}" != step_name:
            continue
        info = get_processor(step.get("processor"))
        if info is None:
            break
        opts = dict(step.get("options") or {})
        if info.inject_step_options is not None:
            opts = info.inject_step_options(
                opts, SimpleNamespace(options={})) or opts
        valid = {f.name for f in dataclasses.fields(info.option_cls)}
        return info.option_cls(**{k: v for k, v in opts.items() if k in valid})
    raise TunerUnavailable(f"step {step_name!r} not in the stored pipeline")
