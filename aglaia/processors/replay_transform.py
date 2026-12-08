# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Replay contract types shared by the processors and the replay engine.

A COORDINATE processor describes its transform as a *composable geometric
primitive* — without touching pixels — by returning one of these from
``replay_transform(params, in_wh)``:

  * ``AffineTransform``     — a forward (src→dst) 3×3 homography + output canvas.
    Contiguous affines compose into ONE 3×3 the engine applies in a single
    interpolation (uniform DPI scale, skew rotate, keystone perspective).
  * ``SampleMapTransform``  — a nonlinear backward sampling map (dewarp). The
    engine folds any pending upstream affine into the map's source coords so
    a warp-then-dewarp run still costs one ``cv2.remap``.

PIXEL_VALUE / ROI processors instead implement ``apply_replay(buf, mask,
params, ctx)`` and act on pixels directly; ``ReplayContext`` carries the bits
they need (DPI for binarisation, debug dump dir/tag).

Keeping these primitives here — not in ``Replay.py`` — is what lets a plugin
processor join replay by implementing the method on its own class, with no
edit to the central engine.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class AffineTransform:
    """Forward (src→dst) 3×3 homography computed for the input size the engine
    passed to ``replay_transform``, plus the output canvas ``(w, h)``."""
    H: np.ndarray                       # 3×3 float64, forward src→dst
    out_wh: tuple[int, int]

    def map_points(self, pts: np.ndarray) -> np.ndarray:
        """(N, 2) points in the input frame → the output frame. The forward
        pass carries coordinate meta through this (#139), so it is the same
        geometry the replay fuses."""
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, np.asarray(self.H, np.float64)).reshape(-1, 2)

    @staticmethod
    def translation(dx: float, dy: float, out_wh: tuple[int, int]) -> AffineTransform:
        H = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])
        return AffineTransform(H, (int(out_wh[0]), int(out_wh[1])))


#: ``(in_hw) -> (map_x, map_y, pad_px, scale_x, scale_y)`` — a backward map
#: sampled on a COARSER output grid; ``scale_*`` take its pixels to the full
#: output's. Enough to carry a polygon, at a fraction of the full map's cost.
CoarseMap = Callable[[tuple[int, int]],
                     tuple[np.ndarray, np.ndarray, int, float, float]]


@dataclass(frozen=True)
class SampleMapTransform:
    """Nonlinear backward map. ``make_map(in_hw) -> (im_x, im_y, pad_px)``:
    for each output pixel, the float coordinate to sample in the input padded
    by ``pad_px`` white px on every side. Analytic in the fitted params (no
    pixel reads), so an upstream affine can be folded into its coords.

    ``make_coarse_map`` (optional) is the same map on a decimated output grid;
    `polygon_mapper` prefers it — a polygon needs no sub-pixel edges."""
    make_map: Callable[[tuple[int, int]], tuple[np.ndarray, np.ndarray, int]]
    make_coarse_map: CoarseMap | None = None

    def polygon_mapper(self, in_hw: tuple[int, int]
                       ) -> Callable[[list], list[list[list[float]]]]:
        """A function taking one polygon in the (unpadded) input frame to the
        polygons it becomes in the output frame — usually one; none if it
        left the page; several if the map tore it.

        There is no closed form to push a point through a backward sampling
        grid, so each polygon is rasterised on the padded source, remapped
        with the grid, and its contours read back. The map is built once per
        mapper, not per polygon."""
        h, w = int(in_hw[0]), int(in_hw[1])
        if self.make_coarse_map is not None:
            map_x, map_y, pad, sx, sy = self.make_coarse_map((h, w))
        else:
            map_x, map_y, pad = self.make_map((h, w))
            sx = sy = 1.0
        return lambda poly: remap_polygon(poly, (h + 2 * pad, w + 2 * pad),
                                          map_x, map_y, offset=pad,
                                          scale_x=sx, scale_y=sy)


def remap_polygon(poly, src_hw: tuple[int, int], map_x: np.ndarray,
                  map_y: np.ndarray, *, offset: float = 0.0,
                  scale_x: float = 1.0, scale_y: float = 1.0) -> list:
    """Carry one polygon through a backward sampling grid: rasterise it on a
    ``src_hw`` canvas (after shifting by ``offset`` — the map's padding),
    remap the raster with ``(map_x, map_y)``, read the external contours back
    and scale them by ``scale_*``. Nearest-neighbour throughout: a carried
    polygon needs no sub-pixel edges."""
    if poly is None or len(poly) < 3:
        return []
    src = np.zeros((int(src_hw[0]), int(src_hw[1])), dtype=np.uint8)
    pts = (np.asarray(poly, dtype=np.float64) + offset).astype(np.int32)
    cv2.fillPoly(src, [pts.reshape(-1, 1, 2)], 255, lineType=cv2.LINE_8)
    warped = cv2.remap(src, map_x, map_y, cv2.INTER_NEAREST, None,
                       cv2.BORDER_CONSTANT, 0)
    cnts, _ = cv2.findContours(warped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        if len(c) < 3:
            continue
        pf = c.reshape(-1, 2).astype(np.float64)
        pf[:, 0] *= scale_x
        pf[:, 1] *= scale_y
        out.append(pf.tolist())
    return out


# Either kind a COORDINATE processor may return.
ReplayTransform = "AffineTransform | SampleMapTransform"


@dataclass(frozen=True)
class ReplayContext:
    """Side inputs an ``apply_replay`` step may need beyond (buf, mask,
    params): output DPI (binariser window sizing) and an optional debug dump
    location + per-step tag."""
    dpi: float = 300.0
    debug_dir: Optional[str] = None
    debug_tag: Optional[str] = None


def interp_for(buf: np.ndarray) -> int:
    """NN for binary buffers (no smudging across the 0/255 jump); cubic for
    grayscale / colour where smooth resampling beats stair-stepping."""
    if buf.ndim == 2:
        uniq = np.unique(buf[::8, ::8])
        if uniq.size <= 2:
            return cv2.INTER_NEAREST
    return cv2.INTER_CUBIC


def remap_by_coords(buf: np.ndarray, mask: np.ndarray,
                    sx: np.ndarray, sy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample buf/mask at per-output-pixel source coords (sx, sy)."""
    border_val = (255, 255, 255) if buf.ndim == 3 else 255
    out = cv2.remap(buf, sx, sy, interp_for(buf), None,
                    cv2.BORDER_CONSTANT, border_val)
    out_mask = cv2.remap(mask, sx, sy, cv2.INTER_NEAREST, None,
                         cv2.BORDER_CONSTANT, 0)
    return out, out_mask
