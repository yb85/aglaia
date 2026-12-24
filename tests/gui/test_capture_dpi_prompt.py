# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Ask for the capture DPI while the rig is still in place (#174).

`effective_dpi()` falls back to `input_dpi` (100) until someone calibrates,
and nothing insists — so a whole book gets shot at the default, the chain
upsamples every page to 300, and the mistake is only visible once the export
is too big. By then the rig has moved and the pages have to be shot again.
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QMainWindow      # noqa: E402

from aglaia.gui.MainWindow import MainWindow                 # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _mw(qapp, *, camera: bool, dpi_base=None):
    m = MainWindow.__new__(MainWindow)
    QMainWindow.__init__(m)
    m.webcam_thread = object() if camera else None
    m._dpi_base = dpi_base
    m.opened = []
    # The prompt defers through QTimer; record the call instead of running it.
    m.calibrate_dpi = lambda: m.opened.append(True)
    return m


def test_a_camera_with_no_dpi_is_asked(qapp):
    m = _mw(qapp, camera=True)
    assert m.prompt_dpi_if_uncalibrated() is True


def test_an_already_calibrated_session_is_not(qapp):
    m = _mw(qapp, camera=True, dpi_base=287.0)
    assert m.prompt_dpi_if_uncalibrated() is False


def test_no_camera_asks_nothing(qapp):
    m = _mw(qapp, camera=False)
    assert m.prompt_dpi_if_uncalibrated() is False


def test_it_asks_once_per_activation(qapp):
    """A reminder, not a gate: closing the dialog without calibrating must
    not reopen it on the next frame."""
    m = _mw(qapp, camera=True)
    assert m.prompt_dpi_if_uncalibrated() is True
    assert m.prompt_dpi_if_uncalibrated() is False
    assert m.prompt_dpi_if_uncalibrated() is False


def test_a_new_camera_session_asks_again(qapp):
    """Deactivate/reactivate may mean a new distance, so a new DPI."""
    m = _mw(qapp, camera=True)
    m.prompt_dpi_if_uncalibrated()
    m._dpi_prompted = False          # what _deactivate_capture_clicked does
    assert m.prompt_dpi_if_uncalibrated() is True


# ── #208: the last DPI set is the next session's starting point ─────────────

def test_capture_dpi_default_is_100_until_one_is_set(tmp_path, monkeypatch):
    monkeypatch.setenv("AGLAIA_APP_DATA_DIR", str(tmp_path))
    from aglaia.app_data import db as cfg

    assert cfg.capture_dpi_default() == 100.0
    cfg.remember_capture_dpi(287.0)
    assert cfg.capture_dpi_default() == 287.0


def test_setting_the_dpi_remembers_it_but_the_next_session_is_uncalibrated(
        qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("AGLAIA_APP_DATA_DIR", str(tmp_path))
    from types import SimpleNamespace

    from aglaia.app_data import db as cfg

    m = _mw(qapp, camera=False)
    m.args = SimpleNamespace(options={"general": {"input_dpi": 100.0}})
    m.processing_queue = None
    m._refresh_dpi_readout = lambda: None
    m._apply_dpi(310.0, at_zoom=1.0)
    assert cfg.capture_dpi_default() == 310.0

    # Next session: starts from 310, but nothing was measured yet, so the
    # readout's "(uncalibrated)" flag holds and the #174 reminder still opens.
    nxt = _mw(qapp, camera=True)
    nxt.args = SimpleNamespace(
        options={"general": {"input_dpi": cfg.capture_dpi_default()}})
    assert nxt.effective_dpi() == 310.0
    assert nxt._dpi_base is None
    assert nxt.prompt_dpi_if_uncalibrated() is True


@pytest.mark.parametrize("calibrated", [False, True])
def test_a_capture_after_a_zoom_gets_the_dpi_of_the_panel(qapp, monkeypatch, calibrated):
    """150 dpi measured at 1x, zoom at 2x: the scan is stored at 300 (#392)."""
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    module = sys.modules[MainWindow.__module__]
    for name in ("db_session", "Persister", "ScanRepo", "CaptureUndistorter"):
        monkeypatch.setattr(module, name, MagicMock())
    module.CaptureUndistorter.return_value.side_effect = lambda frame: frame
    module.ScanRepo.return_value.get.return_value = {"idx": 1}
    module.ScanRepo.return_value.create.return_value = 1
    module.Persister.return_value.persist_node.return_value = 1
    window = MagicMock(calibration={"mtx": None, "dist": None} if calibrated else None,
                       _ocr_worker=None, current_idx=0, slug_name="s",
                       pipeline_version_id=1, _dpi_base=150.0)
    window.args.options = {"general": {"input_dpi": 150.0}}
    window.webcam_thread = SimpleNamespace(
        current_zoom=2.0, get_frame=lambda: np.zeros((8, 8, 3), np.uint8))
    window._current_zoom = lambda: MainWindow._current_zoom(window)
    window.effective_dpi = lambda: MainWindow.effective_dpi(window)

    MainWindow.capture(window)

    assert module.ScanRepo.return_value.create.call_args.kwargs["capture_dpi"] == 300.0
    assert window.processing_queue.put.call_args.args[0].dpi == 300.0
