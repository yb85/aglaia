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

from PySide6.QtWidgets import QApplication                     # noqa: E402

from aglaia.gui.CalibrationDialogs import DpiCalibrationDialog  # noqa: E402
from aglaia.workers.CreditCardDPI import ID1_LONG_MM, ID1_SHORT_MM  # noqa: E402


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
