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
