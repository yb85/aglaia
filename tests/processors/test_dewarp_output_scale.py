# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Output sizing of the dewarp remap grid.

`page_dims` lives in norm2pix units, whose scale is 0.5 * max(h, w). Upstream
page-dewarp sized the output height against `img.shape[0]` instead, which is
the same number only while the crop is portrait. On a LANDSCAPE crop — a
chapter opening, a part-title, any short page whose text block is wider than
tall — the whole remap came out scaled by ref_h / ref_w, and the node was
still stamped 300 dpi. A 1289x533 page landed at 520x224.
"""
import numpy as np
import pytest

from aglaia.processors.PageDewarper import PageDewarper


def _params():
    params = np.zeros(20, dtype=np.float32)
    params[0:3] = [0.02, -0.03, 0.01]        # rvec
    params[3:6] = [-0.6, -0.45, 1.9]         # tvec
    params[6], params[7] = 0.05, -0.02       # curl
    return params


def _target(ref_h, ref_w, page_dims_h):
    _pts, _shp, target_w, target_h, _ws, _hs = PageDewarper._sample_grid(
        ref_h, ref_w, params=_params(), page_dims_w=1.3,
        page_dims_h=page_dims_h, decimate=4, zoom=1.0, focal=1.3)
    return target_w, target_h


def test_landscape_page_keeps_its_resolution():
    """The regression. A wide-and-short crop must be measured against the
    long side, exactly as norm2pix scales the projected points."""
    _w, target_h = _target(653, 1409, 0.6827)
    assert abs(target_h - 0.5 * 0.6827 * 1409) <= 4  # decimate rounding


def test_portrait_sizing_is_unchanged():
    """Parity: on a portrait crop max(h, w) IS ref_h, so every already
    stamped project replays to the pixel size it has today."""
    _w, target_h = _target(2400, 1600, 0.95)
    assert target_h == 1140


def test_output_scale_does_not_depend_on_crop_orientation():
    """Same page height in norm units, same reference long side → same
    output height, whichever way round the crop happens to be."""
    assert _target(1400, 900, 0.8)[1] == _target(900, 1400, 0.8)[1]


# ── #202: the output keeps the input's pixel scale ──────────────────────────
#
# `page_dims` is FITTED, and the fit trades camera depth against page size:
# on two facing pages of one book (book C, scan 4) it came out 1.758 and
# 2.126 high while the height measured in the image (`rough_dims`, stamped as
# `model_dims`) was 1.960 on both. Sized from page_dims alone, the left page
# shrank 11 % and the right one grew 9 %.

def _height(ref_h, ref_w, rough_h, page_h):
    zoom = PageDewarper._scale_zoom((1.1, rough_h), (1.1, page_h))
    _pts, _shp, _w, target_h, _ws, _hs = PageDewarper._sample_grid(
        ref_h, ref_w, params=_params(), page_dims_w=1.1,
        page_dims_h=page_h, decimate=4, zoom=zoom, focal=1.3)
    return target_h


def test_facing_pages_come_out_at_the_same_scale():
    """The regression: same input, same measured height, different fitted
    heights → same output height (within decimate rounding). Before #202
    these came out 2424 and 2932 px."""
    left = _height(2758, 1569, 1.9599, 1.7582)
    right = _height(2758, 1569, 1.9598, 2.1259)
    assert abs(left - right) <= 4


def test_output_height_is_the_measured_page_height():
    """The output is sized from the height measured in the image."""
    assert abs(_height(2758, 1569, 1.96, 1.758) - 0.5 * 1.96 * 2758) <= 4


def test_zoom_is_one_when_the_fit_fell_back_to_rough_dims():
    assert PageDewarper._scale_zoom((1.1, 1.96), (1.1, 1.96)) == 1.0


def test_zoom_ignores_degenerate_dims():
    assert PageDewarper._scale_zoom((1.1, 0.0), (1.1, 1.9)) == 1.0
    assert PageDewarper._scale_zoom((1.1, 1.9), (1.1, -1.0)) == 1.0


@pytest.mark.parametrize("drift", [4.403 / 1.965, 12.0, 1 / 2.6, 1 / 12.0])
def test_a_large_drift_of_the_page_unit_is_corrected(drift):
    """#387: the fitted page drifted by more than a factor 2, both sides
    alike (page and distance scaled together: the same image). The output
    keeps the measured height; it was clipped, 12 % too large at 2.24."""
    rough_w, rough_h = 1.3, 1.965
    page_w, page_h = rough_w * drift * 0.9, rough_h * drift   # 0.9: real fits
    zoom = PageDewarper._scale_zoom((rough_w, rough_h), (page_w, page_h))
    params = _params()
    params[6:8] = 0.0       # a flat sheet: the width is the page's own
    _pts, _shp, w, h, _ws, _hs = PageDewarper._sample_grid(
        2758, 1569, params=params, page_dims_w=page_w, page_dims_h=page_h,
        decimate=4, zoom=zoom, focal=1.3)
    assert abs(h - 0.5 * rough_h * 2758) <= 4
    assert w < 1.2 * 0.5 * rough_w * 2758


def test_an_absurd_page_is_contained():
    """A page 100 times too flat: following its height would ask for a remap
    100 times too wide."""
    rough, page = (1.3, 1.965), (1.3, 0.01965)
    zoom = PageDewarper._scale_zoom(rough, page)
    assert zoom == PageDewarper._ZOOM_MAX
    _pts, _shp, w, h, _ws, _hs = PageDewarper._sample_grid(
        2758, 1569, params=_params(), page_dims_w=page[0], page_dims_h=page[1],
        decimate=4, zoom=zoom, focal=1.3)
    assert w < 3 * 0.5 * rough[0] * 2758 and h < 0.5 * rough[1] * 2758


@pytest.mark.parametrize("scale, reasons, height", [
    ((3.0, 3.0), None, 1.0),                        # the unit drifted
    ((1.0, 3.0), ["dewarp:page_size"], 1.5),        # the height is wrong
])
def test_only_a_clipped_page_is_flagged(monkeypatch, scale, reasons, height):
    """Through the step: the fitted page is replaced by a scaled rough page
    (the remap then reads outside the crop: `max_oob` is lifted)."""
    from aglaia.processors import sheet_models
    from aglaia.processors.PageDewarper import DewarpOption
    from tests.processors.test_dewarp_lm_backend import BASE, _buf
    monkeypatch.setattr(
        sheet_models, "get_page_dims_model",
        lambda _c, rough, _p, **_k: np.asarray(rough) * scale)
    out = PageDewarper(DewarpOption(**{
        **BASE, "max_oob": 1e9, "review_max_stretch": 1e9})).process(_buf("left"))
    rp = out.meta["replay_params"]
    measured = 0.5 * rp["model_dims"][1] * max(rp["src_shape"])
    assert out.buffer.shape[0] == pytest.approx(height * measured, abs=16)
    assert out.meta.get("review_reasons") == reasons


def test_zoom_is_clamped():
    assert PageDewarper._scale_zoom((1, 10.0), (1, 1.0)) == PageDewarper._ZOOM_MAX
    assert PageDewarper._scale_zoom((1, 0.1), (1, 1.0)) == PageDewarper._ZOOM_MIN


def test_replay_reads_the_stamped_zoom():
    """Replay sizes from the stamped zoom: an old stamp (1.0) keeps its
    size, a new stamp reproduces the forward size."""
    base = {"params": _params().tolist(), "src_shape": [2758, 1569],
            "pad_px": 0, "decimate": 4, "focal_length": 1.3,
            "page_dims": [1.1, 1.758], "model_dims": [1.1, 1.96],
            "sheet_model": "cylindrical"}
    old = PageDewarper._replay_sample_map((2758, 1569), {**base, "zoom": 1.0})
    zoom = PageDewarper._scale_zoom((1.1, 1.96), (1.1, 1.758))
    new = PageDewarper._replay_sample_map((2758, 1569), {**base, "zoom": zoom})
    assert old[0].shape[0] == _target_h_plain(1.758)
    assert abs(new[0].shape[0] - _height(2758, 1569, 1.96, 1.758)) == 0


def _target_h_plain(page_h):
    _pts, _shp, _w, target_h, _ws, _hs = PageDewarper._sample_grid(
        2758, 1569, params=_params(), page_dims_w=1.1, page_dims_h=page_h,
        decimate=4, zoom=1.0, focal=1.3)
    return target_h
