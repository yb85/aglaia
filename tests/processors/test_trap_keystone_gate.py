# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Keystone plausibility gate (#247).

The trap builds the page's side edges from where text lines END. On a
centred or ragged layout those ends are not aligned, and the fit used to
return a phantom keystone or shear with SUCCESS (D01 part title: conv
−11.5°, top/bottom 0.69; D02 copyright page: shear 7.8°). The gate refuses
a quad with < 3 full-width lines, an implausible side ratio, or a strong
convergence or shear on weak justified support (< 5 full-width lines); the
page then passes through, with the reason in the meta. On strong support a
shear only flags the page for review.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from aglaia.processors.TrapezoidalCorrection import (
    TrapezoidalCorrection,
    TrapezoidalOption,
    _quad_shape,
)

from .test_trapezoidal_processor import _make_text_page, _perspective_warp, _wrap_bw


def _centred_page(w: int = 1200, h: int = 1600, pitch: int = 56) -> np.ndarray:
    """A title / contents-like page: every line CENTRED, widths varying, so
    no left or right margin is shared by the lines."""
    img = np.full((h, w), 255, dtype=np.uint8)
    fracs = [0.40, 0.72, 0.55, 0.85, 0.46, 0.63, 0.38, 0.78, 0.50, 0.68,
             0.43, 0.81, 0.58, 0.36, 0.74, 0.52, 0.66, 0.41, 0.83, 0.48]
    for i, f in enumerate(fracs):
        lw = int(f * (w - 160))
        x0 = (w - lw) // 2
        by = 80 + i * pitch + 22
        x = x0
        while x + 70 <= x0 + lw:
            cv2.rectangle(img, (x, by), (x + 70, by + 10), 0, cv2.FILLED)
            x += 92
    return img


def test_centred_layout_gets_no_keystone():
    img = _centred_page()
    # Without the gate the estimator returns a quad and "succeeds".
    off = TrapezoidalCorrection(TrapezoidalOption(keystone_gate=False)).run(_wrap_bw(img))
    assert off.meta.get("trapezoid_success") is True
    out = TrapezoidalCorrection(TrapezoidalOption()).run(_wrap_bw(img))
    assert out.meta.get("trapezoid_success") is False
    assert out.meta.get("mode_used") == "fallback_passthrough"
    assert out.meta.get("keystone_plausible") is False
    # This page reproduces D01: the line ends trace a phantom trapezoid
    # (sides converging ~17°, top ~0.57 of the bottom).
    assert set(out.meta.get("keystone_refusal")) >= {"convergence", "side_ratio"}
    assert "implausible keystone" in out.meta.get("fallback_reason")
    assert np.array_equal(out.buffer, img)          # passed through untouched


@pytest.mark.parametrize("tilt, direction", [(18.0, "horizontal"), (12.0, "vertical")])
def test_a_real_keystone_is_still_corrected(tilt, direction):
    warped, _ = _perspective_warp(_make_text_page(), tilt_deg=tilt, direction=direction)
    out = TrapezoidalCorrection(TrapezoidalOption()).run(_wrap_bw(warped))
    assert out.meta.get("trapezoid_success") is True
    assert out.meta.get("keystone_plausible") is True
    assert out.meta.get("keystone_refusal") == []
    for k in ("keystone_shear_deg", "keystone_convergence_deg",
              "keystone_tb_ratio", "keystone_lr_ratio"):
        assert isinstance(out.meta.get(k), float)


def test_strong_convergence_is_kept_on_strong_justified_support():
    # A 15° vertical tilt converges the sides by ~4.5° (past the 4° bound),
    # but 18 full-width lines carry it: a real keystone, corrected.
    warped, _ = _perspective_warp(_make_text_page(), tilt_deg=15.0, direction="vertical")
    out = TrapezoidalCorrection(TrapezoidalOption()).run(_wrap_bw(warped))
    assert abs(out.meta.get("keystone_convergence_deg")) > 4.0
    assert out.meta.get("n_full_width") >= 5
    assert out.meta.get("trapezoid_success") is True
    assert out.meta.get("keystone_refusal") == []
    # The same quad on weak support (threshold raised past its 18 lines) is refused.
    weak = TrapezoidalCorrection(TrapezoidalOption(
        keystone_weak_support_full_width=30)).run(_wrap_bw(warped))
    assert weak.meta.get("keystone_refusal") == ["convergence"]
    assert weak.meta.get("trapezoid_success") is False
    off = TrapezoidalCorrection(TrapezoidalOption(keystone_gate=False)).run(_wrap_bw(warped))
    assert off.meta.get("trapezoid_success") is True
    assert "keystone_plausible" not in off.meta


def test_shear_on_strong_support_only_flags_the_page():
    # Both sides leaning ~5.7° together. (A synthetic sheared IMAGE does not
    # get here: with level baselines the estimator re-tilts parallel margins
    # itself; the field cases are D02 / D13, in the real-data test below.)
    gate = TrapezoidalCorrection(TrapezoidalOption())._keystone_gate
    sheared = np.array([[0, 0], [100, 0], [120, 200], [20, 200]], float)
    for n_full in (5, 10):                         # 5 = the boundary: strong
        g = gate(sheared, n_full)
        assert g["keystone_review"] == ["shear"]
        assert g["keystone_refusal"] == [] and g["keystone_plausible"] is True


def test_shear_on_weak_support_refuses():
    gate = TrapezoidalCorrection(TrapezoidalOption())._keystone_gate
    sheared = np.array([[0, 0], [100, 0], [120, 200], [20, 200]], float)
    g = gate(sheared, 4)
    assert g["keystone_refusal"] == ["shear"] and g["keystone_review"] == []
    assert g["keystone_plausible"] is False
    assert gate(sheared, 2)["keystone_refusal"] == ["full_width", "shear"]
    # Convergence follows the same weak-support rule; side ratio always refuses.
    top_narrow = np.array([[20, 0], [80, 0], [100, 200], [0, 200]], float)
    assert gate(top_narrow, 4)["keystone_refusal"] == ["convergence", "side_ratio"]
    assert gate(top_narrow, 8)["keystone_refusal"] == ["side_ratio"]


def test_quad_shape_measures_shear_convergence_and_ratios():
    rect = np.array([[0, 0], [100, 0], [100, 200], [0, 200]], float)
    s = _quad_shape(rect)
    assert s["shear_deg"] == 0 and s["convergence_deg"] == 0
    assert s["tb_ratio"] == 1 and s["lr_ratio"] == 1
    # Both sides leaning right by the same amount: pure shear.
    sheared = np.array([[0, 0], [100, 0], [120, 200], [20, 200]], float)
    s = _quad_shape(sheared)
    assert s["shear_deg"] == pytest.approx(5.71, abs=0.01)
    assert s["convergence_deg"] == pytest.approx(0.0, abs=1e-9)
    # Narrower at the top (D01-like): negative convergence, tb < 1.
    top_narrow = np.array([[20, 0], [80, 0], [100, 200], [0, 200]], float)
    s = _quad_shape(top_narrow)
    assert s["convergence_deg"] < 0 and s["tb_ratio"] == pytest.approx(0.6)
