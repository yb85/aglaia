# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Focal length with two cards in the DPI dialog, and the camera distance in
the capture panel (#391). Rendered photographs, offscreen."""

from __future__ import annotations

import os

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QMainWindow

from aglaia.app_data import db as cfg
from aglaia.gui.CalibrationDialogs import DpiCalibrationDialog
from aglaia.gui.MainWindow import MainWindow
from aglaia.workers.CreditCardDPI import ID1_LONG_MM, ID1_SHORT_MM
from tests.test_card_distance import HOLDS, _photo, _scene

DISTANCE = 400.0


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def photos():
    """The card on the table, then the T held by hand."""
    focal, cam, table, raised = _scene(8, DISTANCE, 53.98)
    table[0][:2] = 0.0, 5.0
    raised[0][:2] = 5.0, -10.0
    a, quads = _photo(8, [table], cam, focal)
    b, _ = _photo(9, [raised], cam, focal, HOLDS["thumb and finger on the short sides"])
    return focal, a, quads[0], b


@pytest.fixture(autouse=True)
def config(tmp_path, monkeypatch):
    path = tmp_path / "config.db"
    real = cfg.open_db
    monkeypatch.setattr(cfg, "open_db", lambda p=None: real(p or path))


class _Cam:
    current_zoom = 1.0

    def __init__(self, frame):
        self.frame = frame

    def get_frame(self):
        return self.frame.copy()


@pytest.fixture
def dialog(qapp, photos):
    _focal, a, quad, _b = photos
    dlg = DpiCalibrationDialog(_Cam(a), id1_long_mm=ID1_LONG_MM, id1_short_mm=ID1_SHORT_MM)
    dlg.show()
    dlg._on_method_card()
    dlg._preview_timer.stop()
    dlg._detect_timer.stop()
    dlg.sent = []
    dlg.calibration_committed.connect(lambda dpi, *_: dlg.sent.append(("dpi", dpi)))
    dlg.focal_committed.connect(lambda f, z: dlg.sent.append(("focal", f, z)))
    yield dlg
    dlg.reject()
    dlg.deleteLater()


def _measure_dpi(dlg, quad):
    dlg._tick_preview()
    dlg._captured_frame = dlg._live_frame.copy()
    dlg._finalize(quad.astype(np.float32), manual=True)


def test_the_button_waits_for_the_dpi(dialog, photos):
    assert dialog._btn_focal.isVisible() and not dialog._btn_focal.isEnabled()
    _measure_dpi(dialog, photos[2])
    assert dialog._btn_focal.isVisible() and dialog._btn_focal.isEnabled()
    dialog._on_recapture()
    assert not dialog._btn_focal.isEnabled()


def test_dpi_then_picture_then_live_then_focal(dialog, photos):
    focal, _a, quad, b = photos
    _measure_dpi(dialog, quad)
    dialog._btn_focal.click()
    # The DPI is registered at once; the picture takes the place of the camera.
    assert [k for k, *_ in dialog.sent] == ["dpi"]
    assert dialog.isVisible()
    assert dialog._stack.currentIndex() == dialog._PAGE_FOCAL_HELP
    assert dialog._btn_help_ok.isVisible() and dialog._chk_help_hidden.isVisible()

    dialog._btn_help_ok.click()
    assert dialog._stack.currentIndex() == dialog._PAGE_LIVE
    dialog._preview_timer.stop()
    dialog._detect_timer.stop()
    dialog._webcam.frame = b
    dialog._tick_preview()
    for _ in range(dialog.STEADY_TICKS + 1):     # held steady: no click needed
        assert dialog._pending_focal is None
        dialog._tick_detect()
    assert dialog._live_preview._card is not None
    assert dialog._btn_focal_confirm.isVisible()

    dialog._btn_focal_confirm.click()
    kind, measured, zoom = dialog.sent[-1]
    assert kind == "focal" and zoom == 1.0
    assert measured == pytest.approx(focal, rel=0.08)
    assert not dialog.isVisible()


def test_do_not_show_again(dialog, photos):
    _measure_dpi(dialog, photos[2])
    dialog._on_focal()
    dialog._chk_help_hidden.setChecked(True)
    dialog._btn_help_ok.click()
    dialog._focal_stage = False
    _measure_dpi(dialog, photos[2])
    dialog._on_focal()
    assert dialog._stack.currentIndex() == dialog._PAGE_LIVE
    dialog._btn_focal_help.click()               # still there on demand
    assert dialog._stack.currentIndex() == dialog._PAGE_FOCAL_HELP


def test_no_raised_card_no_capture(dialog, photos):
    """The table card alone is not taken for the raised one."""
    _measure_dpi(dialog, photos[2])
    dialog._on_focal()
    dialog._on_focal_help_ok()
    dialog._tick_detect()
    assert not dialog._btn_focal_capture.isEnabled()
    dialog._on_focal_capture()
    assert dialog._pending_focal is None


# ── the distance in the main window ────────────────────────────────────────

class _Tab:
    def set_distance(self, mm, calibrated):
        self.distance = (round(mm), calibrated)

    def set_dpi(self, *a, **k):
        pass


def _window(qapp):
    m = MainWindow.__new__(MainWindow)
    QMainWindow.__init__(m)
    m.webcam_thread = None
    m._dpi_base = m._focal_base = m._distance_mm = m.processing_queue = None
    m._dpi_cal_zoom = 1.0
    m._capture_tab = _Tab()
    m.toast = lambda *_: None
    m.args = type("A", (), {"options": {"general": {"input_dpi": 100.0}}})()
    return m


def test_the_distance_is_set_and_remembered_like_the_dpi(qapp):
    m = _window(qapp)
    assert m.camera_distance_mm() == 300.0 and m._distance_meta() == {}
    m._apply_dpi(200.0)
    m._on_focal_committed(400.0 * 200 / 25.4, 1.0)
    assert m._capture_tab.distance == (400, True)
    assert m._distance_meta() == {"camera_distance_mm": pytest.approx(400),
                                  "camera_distance_measured": True}
    # The next session starts from it, and does not take it for a measure.
    n = _window(qapp)
    assert n.camera_distance_mm() == pytest.approx(400)
    assert n._distance_meta()["camera_distance_measured"] is False


def test_a_new_dpi_moves_the_camera_not_its_focal_length(qapp):
    m = _window(qapp)
    m._apply_dpi(200.0)
    m._on_focal_committed(400.0 * 200 / 25.4, 1.0)
    m._apply_dpi(160.0)
    assert m.camera_distance_mm() == pytest.approx(500)


def test_the_distance_follows_neither_the_zoom(qapp):
    m = _window(qapp)
    m._apply_dpi(200.0, at_zoom=1.0)
    m._on_focal_committed(2 * 400.0 * 200 / 25.4, 2.0)      # measured at zoom 2
    assert m.camera_distance_mm() == pytest.approx(400)


def test_a_typed_distance(qapp, monkeypatch):
    from PySide6.QtWidgets import QInputDialog
    m = _window(qapp)
    m._apply_dpi(200.0)
    m._on_focal_committed(400.0 * 200 / 25.4, 1.0)
    monkeypatch.setattr(QInputDialog, "getDouble", lambda *a, **k: (350.0, True))
    m._prompt_manual_distance()
    m._apply_dpi(160.0)
    assert m._capture_tab.distance == (350, True)


def test_the_readout_flags_a_default(qapp):
    from aglaia.gui.sidebar.tabs.CaptureTab import CaptureTab
    tab = CaptureTab()
    tab.set_distance(300.0, calibrated=False)
    assert "300" in tab.distance_label.text() and "uncalibrated" in tab.distance_label.text()
    tab.set_distance(412.0, calibrated=True)
    assert "412" in tab.distance_label.text() and "uncal" not in tab.distance_label.text()
