# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/
"""The glyph ruler (#320): local scale of a page, read from its letters."""

import dataclasses

import cv2
import numpy as np
import pytest

from aglaia.processors import glyph_ruler
from tests.dewarp_page import harness

gh = harness()
DPI = 300.0
SC = gh.Scene("t", page_w=120.0, page_h=170.0, dpi=DPI, font_pt=11.0)


def _page(notes: float | None = None) -> np.ndarray:
    """A flat text page; `notes`: the lower part set in this relative size."""
    px = DPI / 25.4
    page, box = gh._text_texture(SC, SC.page_w, px)
    if notes:
        small, _ = gh._text_texture(
            dataclasses.replace(SC, font_pt=SC.font_pt * notes, seed=5), SC.page_w, px)
        lead = SC.font_pt * 1.25 / 72 * 25.4
        cut = box[1] + round(0.6 * (box[3] - box[1]) / lead) * lead
        a, top, gap = int(cut * px), int(box[1] * px), int(3 * px)
        n = int((box[3] - cut) * px) - gap
        page = page.copy()
        page[a:] = 238
        page[a + gap:a + gap + n] = small[top:top + n]
    return page


def _shrink_to_bottom(page: np.ndarray, ratio: float) -> np.ndarray:
    """Keystone: the bottom edge is `ratio` times as wide as the top one."""
    h, w = page.shape
    d = w * (1 - ratio) / 2
    H = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
        np.float32([[0, 0], [w, 0], [w - d, h], [d, h]]))
    return cv2.warpPerspective(page, H, (w, h), borderValue=238)


def _stretch(page: np.ndarray, k: float) -> tuple[np.ndarray, float]:
    """x-scale growing linearly by a factor 1 ± k across the page. Returns
    the page and the true RMS x error, mm, over the text block."""
    h, w = page.shape
    s = np.linspace(-1, 1, w)
    out = s + k * (s**2 - 1) / 2                    # edges stay in place
    src = np.interp(s, out, np.arange(w)).astype(np.float32)
    img = cv2.remap(page, np.tile(src, (h, 1)),
                    np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w)),
                    cv2.INTER_LINEAR)
    x = s[int(18 * DPI / 25.4):-int(15 * DPI / 25.4)]
    e = k * x**2 / 2
    e = e - np.polyval(np.polyfit(x, e, 1), x)
    return img, float(np.sqrt(np.mean(e**2)) * SC.page_w / 2)


def test_even_page_reads_zero():
    f = glyph_ruler.measure(_page(), DPI)
    assert f is not None and f.blocks == 1
    assert f.x_error_mm() < 0.02
    assert abs(f.v_change_pct()) < 0.5


def test_horizontal_stretch_is_recovered():
    img, truth = _stretch(_page(), 0.08)
    f = glyph_ruler.measure(img, DPI)
    assert truth > 0.2
    assert f.x_error_mm() == pytest.approx(truth, rel=0.3)


def test_keystone_is_read_as_a_size_change():
    f = glyph_ruler.measure(_shrink_to_bottom(_page(), 0.92), DPI)
    assert -16 < f.v_change_pct() < -5


@pytest.mark.parametrize("notes", [0.9, 0.8])
def test_footnotes_are_not_a_tilt(notes):
    """A size STEP is typography; only the slow variation counts, and it is
    still read through the step."""
    f = glyph_ruler.measure(_page(notes), DPI)
    assert f.blocks == 2
    assert abs(f.v_change_pct()) < 1.0
    tilted = glyph_ruler.measure(_shrink_to_bottom(_page(notes), 0.92), DPI)
    assert -16 < tilted.v_change_pct() < -5


def test_aspect_error_is_invisible():
    """Documented limit: a uniform stretch along one axis changes no ratio."""
    wide = cv2.resize(_page(), None, fx=1.05, fy=1.0, interpolation=cv2.INTER_AREA)
    assert glyph_ruler.measure(wide, DPI).x_error_mm() < 0.03


@pytest.mark.parametrize("img", [
    np.full((800, 600), 255, np.uint8),
    np.zeros((800, 600), np.uint8),
])
def test_page_without_text_gives_no_reading(img):
    assert glyph_ruler.measure(img, DPI) is None


def test_title_page_gives_no_reading():
    page = _page().copy()
    page[int(35 * DPI / 25.4):] = 238
    assert glyph_ruler.measure(page, DPI) is None


def test_look_alikes_are_the_brute_force_ones():
    rng = np.random.default_rng(0)
    proto = rng.normal(size=(12, 256))
    shapes = (proto[rng.integers(0, 12, 300)] + 0.4 * rng.normal(size=(300, 256))
              ).astype(np.float32)
    shapes -= shapes.mean(1, keepdims=True)
    shapes /= np.linalg.norm(shapes, axis=1, keepdims=True)
    among = np.flatnonzero(rng.random(300) < 0.7)
    for ids in (None, among):
        got = glyph_ruler._LookAlikes(shapes).pairs(5, ids)
        on = np.arange(300) if ids is None else ids
        want = []
        for i in on:
            d = np.linalg.norm(shapes[on] - shapes[i], axis=1)
            d[on == i] = np.inf
            want += [(i, on[k]) for k in np.argsort(d)[:5]
                     if d[k] < glyph_ruler._SHAPE_TOL]
        assert want and set(zip(*got)) == set(want)


def test_pair_differences_equal_their_dense_matrix():
    rng = np.random.default_rng(1)
    a, b, x = rng.integers(0, 9, 80), rng.integers(0, 9, 80), rng.normal(size=(80, 2))
    D = np.zeros((80, 9))
    np.add.at(D, (np.arange(80), a), 1.0)
    np.add.at(D, (np.arange(80), b), -1.0)
    dense = glyph_ruler._Dense(np.hstack([D, x]))
    fast = glyph_ruler._Differences(a, b, 9, x)
    w, c, t = rng.random(80), rng.normal(size=11), rng.normal(size=80)
    assert np.allclose(fast.gram(w), dense.gram(w))
    assert np.allclose(fast @ c, dense @ c)
    assert np.allclose(fast.rhs(t), dense.rhs(t))
