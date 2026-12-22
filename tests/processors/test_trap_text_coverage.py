# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Text-coverage rule of the trap (#253).

The trap used to refuse any column quad thinner than w/h 0.5 ("column too
thin"), meant to catch a collapsed edge fit. It also refused every legitimate
narrow column — a body column beside a dates margin, D08 and ~60 pages of the
same book: 55 % of the trap fallbacks of the Dec 2026 corpus screen. The rule
that replaces it asks what the aspect stood in for: does the quad hold the
text? A narrow body column next to short marginalia holds nearly all the line
length; a quad latched onto one column of an index holds about half (D06:
48 %). Below `min_text_coverage` (0.7) the quad is refused, through the same
path and meta list as the #247 keystone gate (`text_coverage`).
"""
from __future__ import annotations

import cv2
import numpy as np

import aglaia.processors.TrapezoidalCorrection as TC
from aglaia.processors.TrapezoidalCorrection import (
    TrapezoidalCorrection,
    TrapezoidalOption,
    _text_coverage,
)

from .test_trapezoidal_processor import _make_text_page, _perspective_warp, _wrap_bw


def _line(x0, x1, y):
    return (np.array([x0, y], float), np.array([x1, y], float))


def _narrow_column_page(w: int = 1200, h: int = 1600) -> np.ndarray:
    """A justified body column of w/h ≈ 0.42 (every 5th line a paragraph
    end), with a few short "dates" in the left margin — the D08 layout."""
    img = np.full((h, w), 255, dtype=np.uint8)
    x0, x1 = 420, 420 + 552
    for i in range(24):
        by = 100 + i * 56
        lw = (x1 - x0) if i % 5 != 4 else int(0.6 * (x1 - x0))
        x = x0
        while x + 70 <= x0 + lw:
            cv2.rectangle(img, (x, by), (x + 70, by + 8), 0, cv2.FILLED)
            x += 92
    for y in (300, 700, 1100):
        cv2.rectangle(img, (120, y), (190, y + 8), 0, cv2.FILLED)
        cv2.rectangle(img, (212, y), (282, y + 8), 0, cv2.FILLED)
    return img


def test_text_coverage_counts_the_line_length_inside_the_quad_x_range():
    quad = np.array([[100, 0], [300, 0], [300, 500], [100, 500]], float)
    assert _text_coverage([_line(100, 300, 50)], quad) == 1.0
    # Outside in y only (a running head, a footnote): not a miss.
    assert _text_coverage([_line(120, 280, 900)], quad) == 1.0
    # Half of a line beside the quad, and a whole line in the other column.
    assert _text_coverage([_line(200, 400, 50)], quad) == 0.5
    assert _text_coverage([_line(100, 300, 50), _line(400, 600, 50)], quad) == 0.5
    # Uses the quad's outer x-range, so a keystoned quad's wider side counts.
    keyst = np.array([[120, 0], [280, 0], [300, 500], [100, 500]], float)
    assert _text_coverage([_line(100, 300, 10)], keyst) == 1.0
    assert _text_coverage([], quad) == 1.0


def test_a_narrow_body_column_is_corrected():
    # w/h ≈ 0.42: refused as "column too thin" before #253.
    for img in (_narrow_column_page(),
                _perspective_warp(_narrow_column_page(), tilt_deg=15.0,
                                  direction="horizontal")[0]):
        out = TrapezoidalCorrection(TrapezoidalOption()).run(_wrap_bw(img))
        assert out.meta.get("trapezoid_success") is True
        assert out.meta.get("recovered_aspect_w_h") < 0.5
        assert out.meta.get("text_coverage") >= 0.9   # the dates are short
        assert out.meta.get("keystone_refusal") == []


def _latch_left(fraction):
    """Wrap the quad estimator so the quad keeps only the left `fraction` of
    the column — a quad latched onto one column of a two-column page, which
    the synthetic pages do not produce on their own."""
    orig = TC.detect_column_quad_from_baselines

    def detect(baselines, **kw):
        res = orig(baselines, **kw)
        if res is None:
            return None
        quad, info = res
        quad = quad.copy()
        for r, l in ((1, 0), (2, 3)):
            quad[r, 0] = quad[l, 0] + fraction * (quad[r, 0] - quad[l, 0])
        return quad, info
    return detect


def test_a_quad_missing_the_text_is_refused(monkeypatch):
    img = _make_text_page()
    monkeypatch.setattr(TC, "detect_column_quad_from_baselines", _latch_left(0.45))
    out = TrapezoidalCorrection(TrapezoidalOption()).run(_wrap_bw(img))
    assert out.meta.get("trapezoid_success") is False
    assert out.meta.get("mode_used") == "fallback_passthrough"
    assert out.meta.get("text_coverage") < 0.7
    # The shape is plausible: the coverage rule alone refuses, by its name,
    # in the gate's list.
    assert out.meta.get("keystone_refusal") == ["text_coverage"]
    assert out.meta.get("keystone_plausible") is False
    assert "quad misses the text" in out.meta.get("fallback_reason")
    assert "implausible keystone" not in out.meta.get("fallback_reason")
    assert np.array_equal(out.buffer, img)

    # The rule does not depend on the keystone gate…
    off = TrapezoidalCorrection(TrapezoidalOption(keystone_gate=False)).run(_wrap_bw(img))
    assert off.meta.get("keystone_refusal") == ["text_coverage"]
    assert off.meta.get("trapezoid_success") is False
    assert "keystone_shear_deg" not in off.meta
    # …and 0 turns it off.
    kept = TrapezoidalCorrection(TrapezoidalOption(min_text_coverage=0)).run(_wrap_bw(img))
    assert kept.meta.get("trapezoid_success") is True
    assert kept.meta.get("keystone_refusal") == []


def test_coverage_and_gate_refusals_are_reported_together(monkeypatch):
    img = _make_text_page()
    monkeypatch.setattr(TC, "detect_column_quad_from_baselines", _latch_left(0.45))
    out = TrapezoidalCorrection(TrapezoidalOption(
        keystone_min_full_width=1000)).run(_wrap_bw(img))
    assert out.meta.get("keystone_refusal") == ["full_width", "text_coverage"]
    reason = out.meta.get("fallback_reason")
    assert reason.startswith("implausible keystone: full_width; quad misses the text")
