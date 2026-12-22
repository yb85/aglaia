# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Unclip of DBnet's text kernels (`PageDetector.unclip_kernels`).

DBnet returns a text KERNEL, shrunk from the glyphs by a margin that grows
with their height. The constant 2 mm hull pad covers body text, not a title,
which lost its first and last letters. Each box is grown back to a margin of
max(pad, PaddleOCR's unclip offset), after page grouping."""

import numpy as np
import pytest

import aglaia.processors.PageDetector as pd_mod
from aglaia.processors.PageDetector import (
    PageDetector,
    PageOption,
    unclip_distance,
    unclip_kernels,
)


def test_unclip_distance_matches_paddle():
    """PaddleOCR (`DBPostProcess.unclip`): distance = area × ratio / length,
    on the box polygon. A 100×20 rectangle: 2000 × 1.5 / 240 = 12.5."""
    assert unclip_distance((100, 20), 1.5) == pytest.approx(12.5)
    # Long line: D tends to ratio × h / 2, i.e. proportional to glyph height.
    assert unclip_distance((100000, 40), 1.5) == pytest.approx(30.0, rel=1e-3)
    assert unclip_distance((0, 20), 1.5) == 0.0


def _body(n=10, h=20):
    return [(100, 100 + 40 * i, 600, 100 + 40 * i + h) for i in range(n)]


def test_title_grows_by_the_margin_past_the_pad_body_does_not():
    """Body text: D (~0.75 × 20 px) is under the pad, nothing moves. The
    title's D is past it, and the box grows by the difference."""
    title = (80, 20, 640, 60)
    out = unclip_kernels([title] + _body(), ratio=1.5, keep=20)
    d = round(unclip_distance((560, 40), 1.5) - 20)
    assert d > 0
    assert out[0] == (80 - d, 20 - d, 640 + d, 60 + d)
    assert out[1:] == _body()


def test_kernel_thickness_not_slant_sets_the_distance():
    """A body line slanted by the page curl has a tall axis-aligned box but a
    body-thick kernel: with the kernel sizes it is left alone, and so are the
    fingers next to it."""
    slanted = (100, 500, 600, 560)                  # 60 px AABB, 20 px thick
    assert unclip_kernels([slanted], ratio=1.5, keep=20,
                          sizes=[(503, 20)]) == [slanted]
    assert unclip_kernels([slanted], ratio=1.5, keep=20)[0] != slanted


def test_ratio_zero_and_frame_clamp():
    title = (5, 5, 640, 45)
    assert unclip_kernels([title] + _body(), ratio=0.0) == [title] + _body()
    out = unclip_kernels([title], ratio=1.5, frame_wh=(650, 1000))
    assert out[0][0] == 0 and out[0][1] == 0 and out[0][2] == 650


def test_page_roi_covers_the_unclipped_title(monkeypatch):
    """End to end: a backend with `unclip_ratio` gets its title kernel grown
    in the child ROI; the body is padded as before."""
    title = (300, 200, 1300, 260)
    body = [(400, 320 + 40 * i, 1200, 340 + 40 * i) for i in range(20)]

    class _Kernels:
        unclip_ratio = 1.5

        def detect(self, img):
            return [title] + body

    monkeypatch.setattr(pd_mod, "get_backend", lambda name: _Kernels())
    pd = PageDetector(PageOption(max_pages=1, processing_dpi=None,
                                 min_contrast=0.0))
    from aglaia.ImageBuffer import ImageBuffer, ImageType
    buf = ImageBuffer(np.full((1400, 1600, 3), 255, np.uint8),
                      ImageType.COLOR, dpi=254.0, filestem="t")
    res = pd.process(buf)
    child = res.children[0] if hasattr(res, "children") and res.children else res[0]
    x, _y = child.meta["parent_crop_xywh"][:2]
    xs = [p[0] + x for p in child.meta["roi"]]
    d = unclip_distance((1000, 60), 1.5)            # 2 mm pad = 20 px here
    assert min(xs) <= title[0] - d + 1 and max(xs) >= title[2] + d - 1
