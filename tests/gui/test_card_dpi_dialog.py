# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The card-DPI dialog measures in the capture geometry (offscreen)."""

from __future__ import annotations

import os

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from aglaia.gui.CalibrationDialogs import DpiCalibrationDialog
from aglaia.workers.CreditCardDPI import ID1_LONG_MM, ID1_SHORT_MM


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class _Cam:
    current_zoom = 1.0

    def __init__(self, frame):
        self.frame = frame

    def get_frame(self):
        return self.frame.copy()


def _dialog(frame, undistort=None):
    return DpiCalibrationDialog(_Cam(frame), id1_long_mm=ID1_LONG_MM,
                                id1_short_mm=ID1_SHORT_MM, undistort=undistort)


def test_frames_are_undistorted_like_a_capture(qapp):
    from aglaia.workers.Calibrator import CaptureUndistorter
    raw = np.random.default_rng(0).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    K = np.array([[240.0, 0, 160], [0, 240.0, 120], [0, 0, 1]])
    und = CaptureUndistorter(K, np.array([-0.1, 0.0, 0.0, 0.0, 0.0]))
    dlg = _dialog(raw, und)
    try:
        dlg._tick_preview()
        assert np.array_equal(dlg._live_frame, und(raw))
    finally:
        dlg.reject()
        dlg.deleteLater()


def test_without_calibration_frames_pass_through(qapp):
    raw = np.zeros((120, 160, 3), np.uint8)
    dlg = _dialog(raw)
    try:
        dlg._tick_preview()
        assert np.array_equal(dlg._live_frame, raw)
    finally:
        dlg.reject()
        dlg.deleteLater()


# ── confidence gate ────────────────────────────────────────────────────────

def _quad_with_side_ratio(r):
    """A card-aspect quad whose left side is `r` times its right side."""
    w, h = 300.0, 300.0 / 1.586
    return np.array([[100, 100], [100 + w, 100 + (h - h / r) / 2],
                     [100 + w, 100 + (h + h / r) / 2], [100, 100 + h]], np.float32)


def test_assess_quad_rejects_a_1_06_side_ratio(qapp):
    dlg = _dialog(np.zeros((600, 800, 3), np.uint8))
    try:
        dlg._live_frame = np.zeros((600, 800, 3), np.uint8)
        assert dlg._assess_quad(_quad_with_side_ratio(1.02))[0] is True
        assert dlg._assess_quad(_quad_with_side_ratio(1.06))[0] is False
    finally:
        dlg.reject()
        dlg.deleteLater()


@pytest.mark.parametrize("manual", [False, True])
def test_a_tilted_capture_cannot_be_confirmed_unless_traced(qapp, manual):
    """A captured frame whose long and short sides disagree > 2 % is not
    committed; a manual trace may be, with the warning."""
    from tests.fixtures.card_synth import render
    f = render(seed=0, bg="grey", card="colour", tilt_y=15, dpi=130)
    dlg = _dialog(f.bgr)
    try:
        dlg._captured_frame = f.bgr
        dlg._finalize(f.quad.astype(np.float32), manual=manual)
        assert dlg._btn_confirm.isEnabled() is manual
        assert "disagree" in dlg._status.text()
    finally:
        dlg.reject()
        dlg.deleteLater()


def test_a_flat_capture_can_be_confirmed(qapp):
    from tests.fixtures.card_synth import render
    f = render(seed=1, bg="grey", card="colour", dpi=130)
    dlg = _dialog(f.bgr)
    try:
        dlg._captured_frame = f.bgr
        dlg._finalize(f.quad.astype(np.float32))
        assert dlg._btn_confirm.isEnabled()
        assert dlg._pending_dpi == pytest.approx(f.dpi, rel=0.01)
    finally:
        dlg.reject()
        dlg.deleteLater()
