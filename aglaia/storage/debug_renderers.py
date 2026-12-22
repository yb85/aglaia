# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""On-the-fly debug-image renderers for the GUI debug viewer.

Per-processor renderers operate purely in-memory (no DB writes, no
disk artefacts). Public entry: ``render_chain_overlays(conn,
leaf_node_id)`` walks the node chain and returns one
``{label, url}`` dict per step. ``url`` is a ``data:image/png;…``
payload the GUI can decode straight into a QPixmap.

There is no table keyed by processor name: a node's renderer is its
processor CLASS's ``render_debug(img, parent, meta, siblings=None)`` (#141).
The built-ins' implementations live here and their classes delegate to
them; a plugin overrides ``render_debug`` or registers a function with
``plugin_api.register_debug_renderer``, which the base ``render_debug``
reads. Default: the bare image with a "no debug renderer" caption.

Adapted from the now-removed ``aglaia/web/routes/debug.py``. The two
production processors that actually carry rich meta — ``Trap`` and
``Dewarp`` — recompute spans + baselines on the source ink each time;
heavy (~hundreds of ms per node) but acceptable for a manually-opened
debug view.
"""
from __future__ import annotations

import base64
import json
import sqlite3
from typing import Optional

import cv2
import numpy as np

from aglaia.storage.repo import ImageRepo


def _url_scale(arr: np.ndarray, max_dim: int = 2400) -> float:
    """The factor `_png_data_url` will shrink `arr` by.

    The overlay a viewer decodes is NOT the composite these renderers build:
    it is downscaled to fit Qt's allocation cap. Geometry handed out beside it
    is in full-resolution coordinates, so a consumer that draws on the decoded
    picture has to apply this — otherwise every handle drifts further from its
    pixel the further it is from the origin, which reads as "everything is
    shifted down-right"."""
    big = max(arr.shape[0], arr.shape[1])
    return (max_dim / big) if big > max_dim else 1.0


def _png_data_url(arr: np.ndarray, max_dim: int = 2400) -> str:
    """Encode a numpy image to ``data:image/png;base64,…``.

    Downscale to keep ``max(width, height) ≤ max_dim`` so Qt-based
    viewers don't reject the decoded image under their 256 MB
    allocation cap."""
    h, w = arr.shape[:2]
    big = max(h, w)
    if big > max_dim:
        scale = max_dim / big
        new_size = (int(round(w * scale)), int(round(h * scale)))
        arr = cv2.resize(arr, new_size, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(bytes(buf)).decode("ascii")


def _decode_image(blob: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_UNCHANGED)


def _to_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img.copy()


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _label_bar(canvas: np.ndarray, text: str,
               *, bg=(0, 0, 0), fg=(255, 255, 255)) -> np.ndarray:
    """Prepend a label strip ABOVE the canvas (does not crop content).

    Returns a new array — `(bar + canvas)` stacked vertically. Callers
    that previously mutated in place must now use the returned value.
    OpenCV's Hershey font has no glyph for `°` (renders as `??`), so we
    replace it with `deg` for ASCII-safety."""
    text = text.replace("°", "deg")
    h, w = canvas.shape[:2]
    bar_h = max(48, w // 36)
    font_scale = bar_h / 36.0
    thickness = max(2, int(font_scale * 1.6))
    text_y = int(bar_h * 0.7)
    bar = np.zeros((bar_h, w, 3), dtype=np.uint8)
    bar[:] = bg
    cv2.putText(bar, text, (12, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, fg,
                thickness, cv2.LINE_AA)
    return np.vstack([bar, canvas])


# ── Per-processor renderers ───────────────────────────────────────


def _bar_h(width: int) -> int:
    """Height `_label_bar` prepends for a canvas of this width. The editable
    geometry is expressed in the STAGE frame, but the picture it is drawn on
    has the bar above it — so a handle layer needs the offset (see `_geom`'s
    `origin`)."""
    return max(48, int(width) // 36)


def _geom(frame, *, origin=(0, 0), composite=None, **fields) -> dict:
    """Editable geometry to hand the GUI beside the rasterised diagnostics
    (M9 #96).

    The composite these renderers return is a picture — right for the rich
    read-only diagnostics (span masks, baselines, the fitted grid), useless
    for anything the user must grab. `geom` carries the same values as
    NUMBERS, in the coordinates of the node's own stage frame, so the debug
    view can paint draggable handles over them.

    `frame_wh` is the size of that frame. It travels with every edit made on
    it (`manual_overrides.frame_wh`), so a polygon can be validated against
    the frame it was drawn on instead of being silently rescaled.

    `origin` is where that frame sits inside the returned composite — the
    label bar above it, the crop offset of a child drawn on its parent. A
    handle layer adds it; without it the handles would sit a bar-height too
    high, or a crop away, from the pixels they describe.

    `scale` is what `_png_data_url` shrinks that composite by on its way out.
    Both `origin` and the geometry are in FULL-resolution composite pixels, so
    a consumer draws at ``(origin + point) * scale``. Miss it and the error
    grows with the coordinate — the handles walk away down and right.
    """
    h, w = frame.shape[:2]
    out = {"frame_wh": [int(w), int(h)],
           "origin": [int(origin[0]), int(origin[1])],
           "scale": (_url_scale(composite) if composite is not None else 1.0)}
    out.update({k: v for k, v in fields.items() if v is not None})
    return out


def _skew_renderer(img: np.ndarray, parent: Optional[np.ndarray],
                   meta: dict) -> list[dict]:
    angle = meta.get("skew_angle") or meta.get("skew")
    out = _to_bgr(img)
    h, w = out.shape[:2]

    gray = _to_gray(img)
    _, bw = cv2.threshold(gray, 0, 255,
                          cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if bw.mean() > 127:
        bw = cv2.bitwise_not(bw)
    profile = bw.sum(axis=1).astype(np.float32)
    if profile.max() > 0:
        profile = profile / profile.max()
    strip_w = 100
    strip = np.full((h, strip_w, 3), 240, dtype=np.uint8)
    for y in range(h):
        x_end = int(profile[y] * (strip_w - 4))
        if x_end > 0:
            cv2.line(strip, (2, y), (2 + x_end, y), (60, 60, 200), 1)
    composite = np.hstack([out, strip])
    composite = _label_bar(
        composite,
        f"SkewFinder | angle={float(angle):+.3f}°" if angle is not None
        else "SkewFinder | angle=?")
    return [{"url": _png_data_url(composite),
             "label": "deskewed + profile",
             "geom": _geom(img, origin=(0, _bar_h(composite.shape[1])),
                           composite=composite,
                           skew_deg=(float(angle) if angle is not None
                                     else None))}]


def _page_renderer(img: np.ndarray, parent: Optional[np.ndarray],
                     meta: dict, siblings: Optional[list[dict]] = None) -> list[dict]:
    crop = meta.get("parent_crop_xywh")
    roi = meta.get("roi")
    page_nums = meta.get("page_nums")
    # THIS node's ROI, in THIS node's own frame. Only the no-parent fallback
    # below edits on it; when the parent is available the handles work on the
    # whole layout SET in PARENT coordinates instead (see `layouts`).
    _roi_pts = [[float(x), float(y)] for x, y in roi] if roi else None

    if parent is not None:
        canvas = _to_bgr(parent).copy()
        items: list[tuple[str, list[int], list, np.ndarray]] = []
        sibs = siblings or [{
            "branch_label": meta.get("branch_label") or "?",
            "meta": meta,
            "image": img,
        }]
        per_child_colors = [
            (0, 140, 240), (0, 220, 180), (240, 80, 160), (60, 60, 240),
        ]
        for s in sibs:
            s_meta = s.get("meta") or {}
            s_crop = s_meta.get("parent_crop_xywh")
            s_img = s.get("image")
            s_label = s.get("branch_label") or "?"
            if not s_crop and s_img is not None:
                try:
                    scale = 0.25
                    tpl = cv2.resize(_to_bgr(s_img),
                                     (max(8, int(s_img.shape[1] * scale)),
                                      max(8, int(s_img.shape[0] * scale))),
                                     interpolation=cv2.INTER_AREA)
                    src = cv2.resize(canvas,
                                     (max(8, int(canvas.shape[1] * scale)),
                                      max(8, int(canvas.shape[0] * scale))),
                                     interpolation=cv2.INTER_AREA)
                    res = cv2.matchTemplate(src, tpl, cv2.TM_CCOEFF_NORMED)
                    _, _, _, mloc = cv2.minMaxLoc(res)
                    fx = int(mloc[0] / scale)
                    fy = int(mloc[1] / scale)
                    ch_h, ch_w = s_img.shape[:2]
                    s_crop = [fx, fy, ch_w, ch_h]
                except Exception:
                    s_crop = None
            if s_crop:
                items.append((s_label, s_crop,
                              s_meta.get("roi") or [], s_img))

        for s_idx, (s_label, s_crop, s_roi, _) in enumerate(items):
            color = per_child_colors[s_idx % len(per_child_colors)]
            fx, fy, cw, ch = s_crop
            overlay = canvas.copy()
            cv2.rectangle(overlay, (fx, fy), (fx + cw, fy + ch),
                          color, -1)
            cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0, canvas)
            cv2.rectangle(canvas, (fx, fy), (fx + cw, fy + ch),
                          color, 6, cv2.LINE_AA)
            cv2.rectangle(canvas, (fx, fy),
                          (fx + 56, fy + 32), color, -1)
            cv2.putText(canvas, str(s_label),
                        (fx + 6, fy + 24),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 255), 2, cv2.LINE_AA)
            if s_roi:
                pts = np.array(s_roi, dtype=np.float32).reshape(-1, 2)
                pts = pts + np.array([fx, fy], dtype=np.float32)
                pts = pts.astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [pts], True, (0, 220, 0),
                              3, cv2.LINE_AA)

        txt = f"PageDetector | parent + {len(items)} layout(s) + ROI"
        if page_nums:
            txt += f" | page#={page_nums}"
        canvas = _label_bar(canvas, txt)
        # Every layout's ROI in PARENT coordinates, in sibling order — the
        # editable set (#118). The handles used to live in ONE child's frame,
        # which is why a vertex could not be dragged outside that child's
        # crop: the clamp was the crop. In the parent frame the whole page is
        # reachable, and the layout SET becomes editable rather than one
        # polygon of it.
        layouts: list = []
        labels: list = []
        for s_label, s_crop, s_roi, _ in items:
            fx, fy = int(s_crop[0]), int(s_crop[1])
            if s_roi:
                pts = [[float(x) + fx, float(y) + fy] for x, y in s_roi]
            else:
                # No ROI stamped (an old node): fall back to the crop rect,
                # so the layout is still grabbable.
                cw, ch = int(s_crop[2]), int(s_crop[3])
                pts = [[float(fx), float(fy)], [float(fx + cw), float(fy)],
                       [float(fx + cw), float(fy + ch)],
                       [float(fx), float(fy + ch)]]
            layouts.append(pts)
            labels.append(str(s_label))
        return [{"url": _png_data_url(canvas),
                 "label": "parent + layouts",
                 "geom": _geom(parent, origin=(0, _bar_h(canvas.shape[1])),
                               composite=canvas,
                               layouts=layouts or None,
                               layout_labels=labels or None)}]

    canvas = _to_bgr(img).copy()
    if roi:
        pts = np.array(roi, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], True, (0, 200, 0), 2, cv2.LINE_AA)
    txt = "PageDetector | child (no parent)"
    if page_nums:
        txt += f" | page#={page_nums}"
    canvas = _label_bar(canvas, txt)
    return [{"url": _png_data_url(canvas), "label": "child + ROI",
             "geom": _geom(img, origin=(0, _bar_h(canvas.shape[1])),
                           composite=canvas, roi=_roi_pts)}]


_SPAN_COLORS = [
    (255, 80, 80),   (80, 200, 80),  (80, 160, 240), (240, 200, 60),
    (200, 80, 220),  (80, 220, 220), (240, 140, 60), (160, 100, 200),
]


def _overlay_spans(canvas: np.ndarray, spans: list,
                   used_idxs: Optional[set] = None,
                   alpha: float = 0.45) -> np.ndarray:
    if not spans:
        return canvas
    overlay = canvas.copy()
    for i, span in enumerate(spans):
        if used_idxs is not None and i not in used_idxs:
            color = (160, 160, 160)
        else:
            color = _SPAN_COLORS[i % len(_SPAN_COLORS)]
        for ci in span:
            try:
                cv2.drawContours(overlay, [ci.contour], -1, color, -1)
            except Exception:
                pass
    cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0, canvas)
    return canvas


def _trap_renderer(img: np.ndarray, parent: Optional[np.ndarray],
                   meta: dict) -> list[dict]:
    quad = meta.get("column_quad")
    H = meta.get("H") or (meta.get("replay_params") or {}).get("H")

    if parent is not None:
        src_canvas = _to_bgr(parent).copy()
    else:
        src_canvas = _to_bgr(img).copy()

    try:
        from aglaia.processors.geometry import (
            baseline_from_ink, select_per_side_anchors,
        )
        from aglaia.processors.utils import binarize_fixed, to_gray
        from page_dewarp.contours import get_contours
        from page_dewarp.spans import assemble_spans
        from page_dewarp.options import cfg as pd_cfg

        gray_src = to_gray(parent) if parent is not None else to_gray(img)
        bw = binarize_fixed(gray_src, 127)
        ink = cv2.bitwise_not(bw) if bw.mean() > 127 else bw

        H_img, W_img = ink.shape
        dpi = 300
        cc_h_min = max(3, int(round(dpi * 0.04)))
        cc_h_max = max(cc_h_min + 1, int(round(dpi * 0.45)))
        cc_w_min = max(2, int(round(dpi * 0.02)))
        cc_w_max = max(cc_w_min + 1, int(round(dpi * 0.60)))
        n_cc, _, _stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=4)
        _char_h = [int(s[3]) for s in _stats[1:]
                   if cc_h_min <= s[3] <= cc_h_max
                   and cc_w_min <= s[2] <= cc_w_max]
        if len(_char_h) >= 30:
            _h_med = float(np.median(_char_h))
            kw = max(9, int(round(2.0 * _h_med)))
        else:
            _h_med = 0.0
            kw = max(9, int(round(4.0 * dpi / 25.4)))
        vbreak = max(3, int(round(_h_med / 6))) if _h_med > 0 else 3
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vbreak))
        ink_clean = cv2.morphologyEx(ink, cv2.MORPH_OPEN, vk)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1))
        morphed = cv2.morphologyEx(ink_clean, cv2.MORPH_CLOSE, kernel, iterations=1)
        _, morphed = cv2.threshold(morphed, 127, 255, cv2.THRESH_BINARY)
        saved = {k: getattr(pd_cfg, k) for k in (
            "TEXT_MAX_THICKNESS", "TEXT_MIN_WIDTH", "TEXT_MIN_HEIGHT",
            "EDGE_MAX_LENGTH", "EDGE_MAX_OVERLAP", "EDGE_MAX_ANGLE",
            "SPAN_MIN_WIDTH",
        )}
        if _h_med > 0:
            pd_cfg.TEXT_MAX_THICKNESS = max(10, int(round(3.0 * _h_med)))
            pd_cfg.TEXT_MIN_WIDTH = max(8, int(round(0.5 * _h_med)))
            pd_cfg.TEXT_MIN_HEIGHT = max(2, int(round(0.5 * _h_med)))
            pd_cfg.EDGE_MAX_LENGTH = max(20, int(round(3.0 * _h_med)))
            pd_cfg.EDGE_MAX_OVERLAP = max(2.0, 0.1 * _h_med)
            pd_cfg.SPAN_MIN_WIDTH = max(30, int(round(10.0 * _h_med)))
        else:
            pd_cfg.TEXT_MAX_THICKNESS = max(10, int(round(dpi * 0.25)))
            pd_cfg.TEXT_MIN_WIDTH = max(8, int(round(dpi * 0.10)))
            pd_cfg.TEXT_MIN_HEIGHT = max(2, int(round(dpi * 0.05)))
            pd_cfg.EDGE_MAX_LENGTH = max(100, int(round(dpi * 0.5)))
            pd_cfg.EDGE_MAX_OVERLAP = max(2.0, dpi * 0.02)
            pd_cfg.SPAN_MIN_WIDTH = max(30, W_img // 20)
        pd_cfg.EDGE_MAX_ANGLE = 7.5
        try:
            rgb = cv2.cvtColor(ink, cv2.COLOR_GRAY2BGR)
            cinfos = get_contours("trap", rgb, morphed)
            pagemask = np.full((H_img, W_img), 255, dtype=np.uint8)
            spans = assemble_spans("trap", rgb, pagemask, cinfos)
        finally:
            for k, v in saved.items():
                setattr(pd_cfg, k, v)

        baselines = []
        bbox_by_span = []
        for span in spans:
            xs, ys = [], []
            sm = np.zeros(ink.shape, dtype=np.uint8)
            for ci in span:
                x, y, w, h = ci.rect
                xs += [x, x + w]; ys += [y, y + h]
                sub = sm[y:y + h, x:x + w]
                tm = ci.mask
                if tm.dtype != np.uint8:
                    tm = tm.astype(np.uint8) * 255
                sub |= tm
            bb = (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
            bbox_by_span.append(bb)
            bl = baseline_from_ink(ink, bb, span_mask=sm)
            baselines.append(bl)

        valid_idxs = [i for i, bl in enumerate(baselines) if bl is not None]
        used_idxs = set()
        if len(valid_idxs) >= 3:
            bls = [baselines[i] for i in valid_idxs]
            l_idxs, r_idxs, _ = select_per_side_anchors(bls)
            for j in set(l_idxs) | set(r_idxs):
                used_idxs.add(valid_idxs[j])

        _overlay_spans(src_canvas, spans, used_idxs)

        if len(valid_idxs) >= 3:
            bls = [baselines[i] for i in valid_idxs]
            l_idxs, r_idxs, fw_idxs = select_per_side_anchors(bls)
            fw_set = set(fw_idxs)
            for j, (pL, pR) in enumerate(bls):
                if j in fw_set:
                    color = (0, 220, 60); thick = 2
                else:
                    color = (220, 120, 0); thick = 1
                cv2.line(src_canvas,
                         (int(pL[0]), int(pL[1])),
                         (int(pR[0]), int(pR[1])),
                         color, thick, cv2.LINE_AA)
    except Exception:
        pass

    if quad is not None:
        pts = np.array(quad, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(src_canvas, [pts], True, (0, 0, 220), 3, cv2.LINE_AA)
        for i, p in enumerate(np.array(quad, dtype=int)):
            cv2.circle(src_canvas, tuple(p), 6, (0, 0, 220), -1)
            cv2.putText(src_canvas, ["TL", "TR", "BR", "BL"][i],
                        tuple(p + 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 220), 2, cv2.LINE_AA)

    aspect = meta.get("recovered_aspect_w_h")
    asp_str = f" | aspect={aspect:.3f}" if aspect else ""
    src_lbl = meta.get("column_edge_source", "?")
    nb = meta.get("n_baselines", 0)
    nfw = meta.get("n_full_width", 0)
    src_canvas = _label_bar(
        src_canvas,
        f"Trap source | {src_lbl} | baselines={nb} fw={nfw}{asp_str}")

    out_canvas = _to_bgr(img).copy()
    if quad is not None and H is not None:
        try:
            H_arr = np.array(H, dtype=np.float64)
            quad_arr = np.array(quad, dtype=np.float32).reshape(-1, 1, 2)
            out_quad = cv2.perspectiveTransform(quad_arr, H_arr)
            pts = out_quad.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(out_canvas, [pts], True, (0, 0, 220), 2, cv2.LINE_AA)
        except Exception:
            pass
    roi = meta.get("roi")
    if roi:
        pts = np.array(roi, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(out_canvas, [pts], True, (0, 200, 0), 2, cv2.LINE_AA)
    out_canvas = _label_bar(out_canvas, "Trap output | projected quad + ROI")

    h_src = src_canvas.shape[0]
    h_out = out_canvas.shape[0]
    target_h = max(h_src, h_out)

    def _pad_to(img2, target_h):
        if img2.shape[0] == target_h:
            return img2
        pad = np.full((target_h - img2.shape[0], img2.shape[1], 3),
                      245, dtype=np.uint8)
        return np.vstack([img2, pad])
    src_padded = _pad_to(src_canvas, target_h)
    out_padded = _pad_to(out_canvas, target_h)
    sep_w = src_canvas.shape[1]
    sep = np.full((target_h, max(6, sep_w // 200), 3), 60, dtype=np.uint8)
    composite = np.hstack([src_padded, sep, out_padded])

    # The column quad, in the coordinates of the step's INPUT image — the
    # left half of the composite, under its label bar. Four points, never
    # more: a keystone is a projective map from four, and a fifth would have
    # no meaning (M9 #100).
    quad_pts = None
    if quad is not None:
        try:
            quad_pts = [[float(x), float(y)] for x, y in quad]
        except (TypeError, ValueError):
            quad_pts = None
    edit_frame = parent if parent is not None else img
    if quad_pts is None or len(quad_pts) != 4:
        # The step FELL BACK — no quad was found. That is exactly the page a
        # user wants to draw one on, so seed the corners from the frame
        # instead of leaving nothing to grab.
        fh, fw = edit_frame.shape[:2]
        ix, iy = fw * 0.08, fh * 0.08
        quad_pts = [[ix, iy], [fw - 1 - ix, iy],
                    [fw - 1 - ix, fh - 1 - iy], [ix, fh - 1 - iy]]
    return [{"url": _png_data_url(composite),
             "label": "source <-> output",
             "geom": _geom(edit_frame,
                           origin=(0, _bar_h(src_canvas.shape[1])),
                           composite=composite, quad=quad_pts)}]


def dewarp_grid_lattice(rp: dict, n_grid_x: int,
                        n_grid_y: int) -> np.ndarray:
    """The dewarp overlay grid, in the coordinates of the step's INPUT image.

    Returns an ``(n_grid_y, n_grid_x, 2)`` lattice of pixel positions: the
    page lattice the remap samples, projected back onto the un-padded source.

    This has to mirror `PageDewarper._sample_grid` term for term. Anything it
    feeds the projection and this does not draws a grid for a DIFFERENT
    surface than the one that was fitted — the overlay then reads as a broken
    dewarp although the output is correct. Two terms were being dropped: the
    10-param camera's principal point (#60) and the fitted spine curl, worth
    several hundred px of offset on a curled page. The twist/spline keywords
    that stood in their place described a sheet model retired in 2026-08;
    `project_xy_model` only swallowed them.
    """
    from aglaia.processors.lm_solver import SpineCurl
    from aglaia.processors.PageDewarper import PageDewarper
    from aglaia.processors.residual_mesh import ResidualMesh
    from aglaia.processors.sheet_models import arclength_x

    pw, ph = float(rp["page_dims"][0]), float(rp["page_dims"][1])
    params = np.asarray(rp["params"], dtype=np.float64)
    # Pre-#60 stamps carry neither `camera_np` nor `spine`: the 8-param
    # pinhole with no spine term is exactly the surface they were fitted on.
    spine = SpineCurl.from_dict(rp.get("spine"))
    # Arc-length-uniform x, weighted toward the steep zones, as the remap
    # builds it. Absent on pre-#70 stamps -> 0.0, i.e. plain arc length.
    # Bounded extrapolation (#252): absent on older stamps -> unbounded.
    x_support = rp.get("x_support")
    # Sheet shape (#259): absent on older stamps → raw-x cubic, hard clip.
    shape = {"cubic_w": rp.get("cubic_w"),
             "soft_clip": bool(rp.get("soft_clip", False))}
    axs, asd = arclength_x(params, pw, spine=spine, x_support=x_support,
                           **shape)
    asd = PageDewarper._emphasise(
        axs, asd, float(rp.get("slope_emphasis", 0.0) or 0.0))
    gx = np.interp(np.linspace(0.0, float(asd[-1]), n_grid_x), asd, axs)
    gy = np.linspace(0, ph, n_grid_y)
    xs, ys = np.meshgrid(gx, gy)
    # Straightening mesh (#276): absent on older stamps → no offset.
    mesh = ResidualMesh.from_dict(rp.get("residual"))
    if mesh is not None:
        ys = ys + mesh.grid(gx, gy)
    xy = np.column_stack([xs.ravel(), ys.ravel()])
    return dewarp_project_page(rp, xy).reshape(n_grid_y, n_grid_x, 2)


def dewarp_project_page(rp: dict, xy) -> np.ndarray:
    """Model page points ``(N, 2)`` (page-x, page-y) of the sheet stamped in
    `rp`, projected onto the step's un-padded INPUT image: ``(N, 2)`` px.
    The projection `dewarp_grid_lattice` draws its grid with; the debug view
    places the spine handle with it too (#278)."""
    from aglaia.processors.lm_solver import SpineCurl
    from aglaia.processors.sheet_models import project_xy_model

    params = np.asarray(rp["params"], dtype=np.float64)
    shape = {"cubic_w": rp.get("cubic_w"),
             "soft_clip": bool(rp.get("soft_clip", False))}
    xy = np.asarray(xy, dtype=np.float32).reshape(-1, 2)
    proj_norm = project_xy_model(
        xy, params, focal_length=float(rp.get("focal_length", 1.2)),
        n_cam=int(rp.get("camera_np", 8)),
        spine=SpineCurl.from_dict(rp.get("spine")),
        x_support=rp.get("x_support"), **shape).reshape(-1, 2)
    # norm2pix: scale is 0.5 * max(h, w), offset is the image centre.
    src_h, src_w = int(rp["src_shape"][0]), int(rp["src_shape"][1])
    half_max = max(src_h, src_w) / 2.0
    pad_px = int(rp.get("pad_px", 0))
    pixel = np.empty_like(proj_norm)
    pixel[:, 0] = proj_norm[:, 0] * half_max + src_w / 2.0 - pad_px
    pixel[:, 1] = proj_norm[:, 1] * half_max + src_h / 2.0 - pad_px
    return pixel


def _dewarp_renderer(img: np.ndarray, parent: Optional[np.ndarray],
                     meta: dict) -> list[dict]:
    rp = meta.get("replay_params") or {}
    params = rp.get("params")
    page_dims = rp.get("page_dims")
    src_shape = rp.get("src_shape")

    if parent is not None:
        src_canvas = _to_bgr(parent).copy()
    else:
        src_canvas = _to_bgr(img).copy()
    sh, sw = src_canvas.shape[:2]

    n_grid_x = 18
    n_grid_y = 28
    grid_color = (60, 220, 60)
    grid_thickness = 1

    spans_used = []
    spans_out: list = []
    try:
        from page_dewarp.contours import get_contours
        from page_dewarp.spans import assemble_spans
        from page_dewarp.options import cfg as pd_cfg
        from aglaia.processors.utils import to_gray, binarize_fixed

        gray = to_gray(parent) if parent is not None else to_gray(img)
        bw = binarize_fixed(gray, 127)
        ink = cv2.bitwise_not(bw) if bw.mean() > 127 else bw
        dpi = 300

        cc_h_min = max(3, int(round(dpi * 0.04)))
        cc_h_max = max(cc_h_min + 1, int(round(dpi * 0.45)))
        cc_w_min = max(2, int(round(dpi * 0.02)))
        cc_w_max = max(cc_w_min + 1, int(round(dpi * 0.60)))
        n_cc, _, _stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=4)
        _char_h = [int(s[3]) for s in _stats[1:]
                   if cc_h_min <= s[3] <= cc_h_max
                   and cc_w_min <= s[2] <= cc_w_max]
        if len(_char_h) >= 30:
            _h_med = float(np.median(_char_h))
            kw = max(9, int(round(2.0 * _h_med)))
        else:
            _h_med = 0.0
            kw = max(9, int(round(4.0 * 300.0 / 25.4)))
        vbreak = max(3, int(round(_h_med / 6))) if _h_med > 0 else 3
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vbreak))
        ink_clean = cv2.morphologyEx(ink, cv2.MORPH_OPEN, vk)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1))
        morphed = cv2.morphologyEx(ink_clean, cv2.MORPH_CLOSE, kernel, iterations=1)
        _, morphed = cv2.threshold(morphed, 127, 255, cv2.THRESH_BINARY)

        saved = {k: getattr(pd_cfg, k) for k in (
            "TEXT_MAX_THICKNESS", "TEXT_MIN_WIDTH", "TEXT_MIN_HEIGHT",
            "EDGE_MAX_LENGTH", "EDGE_MAX_OVERLAP", "EDGE_MAX_ANGLE",
            "SPAN_MIN_WIDTH",
        )}
        if _h_med > 0:
            pd_cfg.TEXT_MAX_THICKNESS = max(10, int(round(3.0 * _h_med)))
            pd_cfg.TEXT_MIN_WIDTH = max(8, int(round(0.5 * _h_med)))
            pd_cfg.TEXT_MIN_HEIGHT = max(2, int(round(0.5 * _h_med)))
            pd_cfg.EDGE_MAX_LENGTH = max(20, int(round(3.0 * _h_med)))
            pd_cfg.EDGE_MAX_OVERLAP = max(2.0, 0.1 * _h_med)
            pd_cfg.SPAN_MIN_WIDTH = max(30, int(round(10.0 * _h_med)))
        else:
            pd_cfg.TEXT_MAX_THICKNESS = max(10, int(round(dpi * 0.25)))
            pd_cfg.TEXT_MIN_WIDTH = max(8, int(round(dpi * 0.10)))
            pd_cfg.TEXT_MIN_HEIGHT = max(2, int(round(dpi * 0.01)))
            pd_cfg.EDGE_MAX_LENGTH = max(100, int(round(dpi * 0.5)))
            pd_cfg.EDGE_MAX_OVERLAP = max(2.0, dpi * 0.02)
            pd_cfg.SPAN_MIN_WIDTH = max(30, sw // 20)
        pd_cfg.EDGE_MAX_ANGLE = 7.5
        try:
            rgb = cv2.cvtColor(ink, cv2.COLOR_GRAY2BGR)
            cinfos = get_contours("dewarp", rgb, morphed)
            pagemask = np.full((sh, sw), 255, dtype=np.uint8)
            spans = assemble_spans("dewarp", rgb, pagemask, cinfos)
        finally:
            for k, v in saved.items():
                setattr(pd_cfg, k, v)

        spans_used = list(range(len(spans)))
        spans_out = spans
        _overlay_spans(src_canvas, spans,
                       used_idxs=set(spans_used), alpha=0.5)

        from aglaia.processors.geometry import (xband_baseline_per_col,
                                             span_bottom_series,
                                             fit_span_baseline)
        step_px = max(4, int(pd_cfg.SPAN_PX_PER_STEP))
        baseline_color = (0, 0, 255)
        for sp in spans:
            xs_b, ys_b, hs_b = span_bottom_series(sp)
            poly = fit_span_baseline(xs_b, ys_b, hs_b)
            polypts: list[tuple[int, int]] = []
            for ci in sp:
                tm = ci.mask
                if tm is None or tm.size == 0:
                    continue
                xmin, ymin = ci.rect[0], ci.rect[1]
                if poly is not None:
                    for col in range(0, tm.shape[1], step_px):
                        gx = int(xmin + col)
                        polypts.append((gx, int(round(float(poly(gx))))))
                    continue
                means = xband_baseline_per_col(tm)
                for col in range(0, tm.shape[1], step_px):
                    m = means[col]
                    if not np.isfinite(m):
                        continue
                    polypts.append((int(xmin + col),
                                    int(ymin + round(float(m)))))
            if len(polypts) >= 2:
                cv2.polylines(src_canvas,
                              [np.array(polypts, dtype=np.int32)],
                              False, baseline_color, 2, cv2.LINE_AA)
    except Exception:
        pass

    try:
        if params and page_dims and src_shape:
            lattice = dewarp_grid_lattice(rp, n_grid_x, n_grid_y)
            for row in lattice:
                cv2.polylines(src_canvas, [row.astype(np.int32)],
                              False, grid_color,
                              grid_thickness, cv2.LINE_AA)
            for col in lattice.transpose(1, 0, 2):
                cv2.polylines(src_canvas, [col.astype(np.int32)],
                              False, grid_color,
                              grid_thickness, cv2.LINE_AA)
    except Exception:
        pass

    span_widths = []
    for sp in spans_out:
        xs: list[float] = []
        for c in sp:
            xs.extend(c.local_xrng)
        if xs:
            span_widths.append(max(xs) - min(xs))
    med_w = int(np.median(span_widths)) if span_widths else 0
    src_canvas = _label_bar(
        src_canvas,
        f"Dewarp source | warped | spans={len(spans_used)} "
        f"med_w={med_w}px")

    out_canvas = _to_bgr(img).copy()
    oh, ow = out_canvas.shape[:2]
    gxs = np.linspace(0, ow - 1, n_grid_x).astype(np.int32)
    gys = np.linspace(0, oh - 1, n_grid_y).astype(np.int32)
    for x in gxs:
        cv2.line(out_canvas, (int(x), 0), (int(x), oh - 1),
                 grid_color, grid_thickness, cv2.LINE_AA)
    for y in gys:
        cv2.line(out_canvas, (0, int(y)), (ow - 1, int(y)),
                 grid_color, grid_thickness, cv2.LINE_AA)
    suc = meta.get("dewarp_success") or meta.get("success")
    suc_str = "ok" if suc else "FALLBACK"
    out_canvas = _label_bar(
        out_canvas, f"Dewarp output | unwarped | {suc_str}")

    target_h = max(src_canvas.shape[0], out_canvas.shape[0])

    def _pad_to(arr, target_h):
        if arr.shape[0] == target_h:
            return arr
        pad = np.full((target_h - arr.shape[0], arr.shape[1], 3),
                      245, dtype=np.uint8)
        return np.vstack([arr, pad])
    src_p = _pad_to(src_canvas, target_h)
    out_p = _pad_to(out_canvas, target_h)
    sep_w = src_canvas.shape[1]
    sep = np.full((target_h, max(6, sep_w // 200), 3), 60, dtype=np.uint8)
    side_by_side = np.hstack([src_p, sep, out_p])

    # The curl the fit landed on, in the frame the grid is drawn on — the
    # step's INPUT image, un-padded. alpha/beta are pvec[6:8]; gamma lives in
    # the stamped spine.
    curl = None
    if params is not None and len(params) > 7:
        spine = rp.get("spine") or {}
        curl = {"alpha": float(params[6]), "beta": float(params[7]),
                "gamma": float(spine.get("gamma", 0.0) or 0.0)}
        if rp.get("cubic_w"):
            # α, β of the page-width cubic (#259): a curl edited from these
            # must be re-fitted on that cubic.
            curl["cubic_w"] = float(rp["cubic_w"])
    edit_frame = parent if parent is not None else img
    # Where the output picture sits in the composite (below its label bar),
    # so the debug view can lay the live result of a curl edit over it (#273).
    output_rect = [int(src_p.shape[1] + sep.shape[1]), int(_bar_h(ow)),
                   int(ow), int(oh)]
    return [{"url": _png_data_url(side_by_side),
             "label": "source <-> output",
             "geom": _geom(edit_frame,
                           origin=(0, _bar_h(src_canvas.shape[1])),
                           composite=side_by_side, curl=curl,
                           output_rect=output_rect)}]


def _joint_keystone_renderer(src: np.ndarray, meta: dict) -> list[dict]:
    """PageRectifier's keystone row on a joint page (#322): the outline the
    fitted page has on the step's input, as a quad the user can take over.
    Dragging it sends the page to the keystone + dewarp pair."""
    canvas = _to_bgr(src).copy()
    h, w = canvas.shape[:2]
    quad = None
    rp = meta.get("replay_params") or {}
    if rp.get("params") and rp.get("page_dims"):
        g = dewarp_grid_lattice(rp, 2, 2)
        quad = np.clip(np.array([g[0, 0], g[0, 1], g[1, 1], g[1, 0]]),
                       0, [w - 1, h - 1])
        cv2.polylines(canvas, [quad.astype(np.int32)], True, (60, 220, 60), 2,
                      cv2.LINE_AA)
    canvas = _label_bar(canvas, "Page outline of the joint fit | drag a "
                                "corner to set the keystone by hand")
    return [{"url": _png_data_url(canvas), "label": "page outline",
             "geom": _geom(src, origin=(0, _bar_h(w)), composite=canvas,
                           quad=None if quad is None else quad.tolist())}]


def _default_renderer(img: np.ndarray, parent: Optional[np.ndarray],
                      meta: dict) -> list[dict]:
    canvas = _to_bgr(img)
    canvas = _label_bar(canvas, "no debug renderer for this step")
    return [{"url": _png_data_url(canvas), "label": "output"}]


def _guarded(fn, processor_name: str):
    def _run(img, parent, meta):
        try:
            panes = fn(img, parent, meta)
        except Exception as e:  # noqa: BLE001 — someone else's code
            print(f"[debug-renderer] {processor_name}: "
                  f"{type(e).__name__}: {e}")
            canvas = _label_bar(_to_bgr(img),
                                f"{processor_name} could not draw this step")
            return [{"url": _png_data_url(canvas), "label": "output"}]
        return panes if isinstance(panes, list) and panes else \
            _default_renderer(img, parent, meta)
    return _run


# ── DB helpers + entry point ──────────────────────────────────────


def _fetch_parent_image(conn: sqlite3.Connection,
                        parent_id: Optional[int]) -> Optional[np.ndarray]:
    if not parent_id:
        return None
    row = conn.execute(
        "SELECT i.blob FROM nodes n JOIN images i ON i.id = n.image_id "
        "WHERE n.id = ?",
        (parent_id,),
    ).fetchone()
    if row is None:
        return None
    return _decode_image(bytes(row["blob"]))


def _fetch_siblings(conn: sqlite3.Connection, parent_id: Optional[int],
                    step_idx: int) -> list[dict]:
    if parent_id is None:
        return []
    rows = conn.execute(
        "SELECT n.id, n.branch_label, n.meta_json, i.blob "
        "FROM nodes n JOIN images i ON i.id = n.image_id "
        "WHERE n.parent_id = ? AND n.step_idx = ? "
        "ORDER BY n.branch_label",
        (parent_id, step_idx),
    ).fetchall()
    out = []
    for r in rows:
        try:
            m = json.loads(r["meta_json"]) if r["meta_json"] else {}
        except Exception:
            m = {}
        out.append({
            "branch_label": r["branch_label"],
            "meta": m,
            "image": _decode_image(bytes(r["blob"])),
        })
    return out


def _walk_chain(conn: sqlite3.Connection, leaf_node_id: int) -> list[dict]:
    chain: list[dict] = []
    cur_id = leaf_node_id
    seen: set[int] = set()
    while cur_id and cur_id not in seen:
        seen.add(int(cur_id))
        row = conn.execute(
            "SELECT n.id, n.processor_name, n.step_name, n.branch_label, "
            "       n.image_id, n.meta_json, n.scan_id, n.parent_id, "
            "       n.step_idx "
            "  FROM nodes n WHERE n.id = ?",
            (cur_id,),
        ).fetchone()
        if row is None:
            break
        chain.append(dict(row))
        cur_id = row["parent_id"]
    chain.reverse()
    return chain


def _resolve_renderer(proc: str):
    """Renderer for a node's ``processor_name``: its class's ``render_debug``.

    A node may store an ALIAS of the processor name (a pipeline naming its
    PageDetector step "LayoutDetector"); the registry resolves it to the
    class. A function registered with ``plugin_api.register_debug_renderer``
    for the node's name or its class comes first. A processor that is no
    longer installed gets the default."""
    cls = None
    if proc:
        try:
            from aglaia.processors.registry import get_processor
            info = get_processor(proc)
            cls = info.processor_cls if info is not None else None
        except Exception:
            cls = None
    # Plugin renderers first: a function registered for a built-in's name
    # wins over that class's own `render_debug` override.
    try:
        from aglaia.plugin_api import DEBUG_RENDERER_REGISTRY
    except Exception:  # noqa: BLE001
        DEBUG_RENDERER_REGISTRY = {}
    keys = [proc]
    if cls is not None:
        keys += [cls.REGISTRY_NAME, cls.__name__, getattr(cls, "name", None)]
    for key in keys:
        fn = DEBUG_RENDERER_REGISTRY.get(key) if key else None
        if fn is not None:
            return _guarded(fn, str(key))
    if cls is None:
        return _default_renderer
    return cls.render_debug


def _render_one(conn: sqlite3.Connection, node: dict) -> list[dict]:
    img_row = ImageRepo(conn).get(node["image_id"])
    if img_row is None:
        return []
    img = _decode_image(bytes(img_row["blob"]))
    parent_img = _fetch_parent_image(conn, node.get("parent_id"))
    siblings = _fetch_siblings(conn, node.get("parent_id"),
                               node.get("step_idx"))
    meta = {}
    if node.get("meta_json"):
        try:
            meta = json.loads(node["meta_json"])
        except Exception:
            meta = {}
    proc = node.get("processor_name") or ""
    renderer = _resolve_renderer(proc)
    try:
        try:
            images = renderer(img, parent_img, meta, siblings=siblings)
        except TypeError:
            images = renderer(img, parent_img, meta)
    except Exception as e:
        images = _default_renderer(img, parent_img, meta)
        images.append({"url": "", "label": f"renderer error: {e}"})
    step_label = (node.get("step_name") or proc or "step").lstrip("0123456789_")
    for im in images:
        im["label"] = f"{step_label} | {im['label']}"
    return images


def render_chain_overlays(conn: sqlite3.Connection,
                          leaf_node_id: int) -> list[dict]:
    """Walk ``leaf_node_id`` to root, render per-step debug images.

    Returns list of ``{label, url}`` dicts ordered raw → leaf. Skips
    the root (no processor). Heavy: trap + dewarp recompute spans on
    the source ink each time."""
    chain = _walk_chain(conn, leaf_node_id)
    if not chain:
        return []
    out: list[dict] = []
    for node in chain:
        if node.get("processor_name") is None:
            continue
        out.extend(_render_one(conn, node))
    return out
