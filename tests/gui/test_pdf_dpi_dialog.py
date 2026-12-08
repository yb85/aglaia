# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The New-project measuring step for scanned PDFs (#218)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pypdfium2")

from PIL import Image                                             # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog               # noqa: E402

from aglaia.gui import PdfDpiDialog as M                           # noqa: E402
from tests.text_pages import blank_page, text_page                # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _pdf(path, pages, resolution=72.0):
    ims = [Image.fromarray(p) for p in pages]
    ims[0].save(path, save_all=True, append_images=ims[1:], resolution=resolution)
    return path


@pytest.fixture
def suspicious(tmp_path):
    """Five pages scanned at 200 dpi, boxed at 72 pt/px; the middle one blank."""
    pages = [text_page(200, seed=i) for i in range(5)]
    pages[2] = blank_page(200)
    return _pdf(tmp_path / "book.pdf", pages)


@pytest.fixture
def born_digital(tmp_path):
    pikepdf = pytest.importorskip("pikepdf")
    p = tmp_path / "digital.pdf"
    doc = pikepdf.Pdf.new()
    doc.add_blank_page(page_size=(420, 595))
    doc.save(p)
    doc.close()
    return p


def test_line_dpi_is_in_native_pixels():
    # 400 native px over 25.4 mm = 400 dpi, whatever the preview scale.
    assert M.line_dpi((0, 0), (400, 0), 25.4, 1.0) == pytest.approx(400)
    assert M.line_dpi((0, 0), (100, 0), 25.4, 0.25) == pytest.approx(400)
    assert M.line_dpi((0, 0), (0, 0), 25.4, 1.0) is None
    assert M.line_dpi((0, 0), (10, 0), 0.0, 1.0) is None


def test_a_suspicious_pdf_opens_on_the_automatic_value(app, suspicious):
    dlg = M.PdfDpiDialog([suspicious])
    assert dlg._tabs.currentIndex() == M.TAB_AUTO
    d = dlg.current_dpi()
    assert d is not None and abs(d - 200) / 200 <= 0.15
    dlg.accept()
    assert dlg.result() == QDialog.DialogCode.Accepted
    assert dlg.results() == {str(suspicious): d}


def test_the_line_gives_the_same_dpi_at_any_zoom_and_on_any_page(app, suspicious):
    dlg = M.PdfDpiDialog([suspicious])
    dlg._tabs.setCurrentIndex(M.TAB_LINE)
    # Opens on the first page with text, middle-out: page 4 (index 3).
    assert dlg._line_page == 3
    dlg._mm_spin.setValue(50.8)          # 2 in
    got = []
    for page in (3, 0):
        for side in (800, 1600):
            dlg._show_line_page(page, max_side=side)
            s = dlg._preview_scale
            # A 400-native-px line, drawn in preview coordinates.
            dlg._line._points = [(10 * s, 20 * s), (410 * s, 20 * s)]
            got.append(dlg.current_dpi())
    assert got == pytest.approx([200.0] * 4)


def test_prev_next_walk_the_book(app, suspicious):
    dlg = M.PdfDpiDialog([suspicious])
    dlg._tabs.setCurrentIndex(M.TAB_LINE)
    dlg._step_page(+1)
    assert dlg._line_page == 4 and not dlg._next_btn.isEnabled()
    dlg._step_page(-4)
    assert dlg._line_page == 0 and not dlg._prev_btn.isEnabled()


def test_manual_and_the_page_size_shown(app, suspicious):
    dlg = M.PdfDpiDialog([suspicious])
    dlg._tabs.setCurrentIndex(M.TAB_MANUAL)
    dlg._manual_spin.setValue(200)
    assert dlg.current_dpi() == 200
    text = dlg._result_lbl.text()
    assert "200 dpi" in text and "14.8 × 21.0 cm" in text and "72 dpi" in text


def test_same_for_all_and_per_file(app, tmp_path, suspicious):
    other = _pdf(tmp_path / "vol2.pdf", [text_page(200, seed=9)])
    dlg = M.PdfDpiDialog([suspicious, other])
    dlg._tabs.setCurrentIndex(M.TAB_MANUAL)
    dlg._manual_spin.setValue(300)
    dlg.accept()
    assert dlg.results() == {str(suspicious): 300.0, str(other): 300.0}

    dlg = M.PdfDpiDialog([suspicious, other])
    dlg._same_chk.setChecked(False)
    dlg._tabs.setCurrentIndex(M.TAB_MANUAL)
    dlg._manual_spin.setValue(300)
    dlg._file_combo.setCurrentIndex(1)
    dlg._tabs.setCurrentIndex(M.TAB_MANUAL)
    dlg._manual_spin.setValue(250)
    dlg.accept()
    assert dlg.results() == {str(suspicious): 300.0, str(other): 250.0}


def test_born_digital_files_are_not_measured(app, born_digital, suspicious):
    dlg = M.PdfDpiDialog([born_digital, suspicious])
    assert dlg.scanned_files() == [suspicious]


# ── wiring in the New-project page ──────────────────────────────────

def _fake_dialog(accept: bool, value: float = 400.0):
    class _D:
        opened = []

        def __init__(self, paths, parent=None, *, scales=None):
            _D.opened.append([str(p) for p in paths])
            self._paths = paths

        def exec(self):
            return (QDialog.DialogCode.Accepted if accept
                    else QDialog.DialogCode.Rejected)

        def results(self):
            return {str(p): value for p in self._paths}
    return _D


def _window(monkeypatch, tmp_path):
    monkeypatch.setenv("AGLAIA_APP_DATA_DIR", str(tmp_path / "appdata"))
    from aglaia.gui.StartupWindow import StartupWindow
    w = StartupWindow()
    # Not the developer's QSettings.
    monkeypatch.setattr(w, "_remember_parent", lambda *a: None)
    w._new_name.setText("book")
    w._new_parent.setText(str(tmp_path))
    w._src_group.set_current_key("files")
    return w


def test_drop_measure_ok_reaches_the_choice(app, monkeypatch, tmp_path,
                                            suspicious, born_digital):
    fake = _fake_dialog(True, 400.0)
    monkeypatch.setattr(M, "PdfDpiDialog", fake)
    w = _window(monkeypatch, tmp_path)
    w._drop_zone._set_files([suspicious, born_digital])
    assert fake.opened == [[str(suspicious)]]
    w._on_create()
    c = w.choice()
    assert c.mode == "pdf" and c.pdf_dpi == {str(suspicious): 400.0}


def test_born_digital_only_skips_the_step(app, monkeypatch, tmp_path, born_digital):
    fake = _fake_dialog(True)
    monkeypatch.setattr(M, "PdfDpiDialog", fake)
    w = _window(monkeypatch, tmp_path)
    w._drop_zone._set_files([born_digital])
    assert fake.opened == []
    w._on_create()
    assert w.choice().pdf_dpi == {}


def test_cancel_keeps_the_files_and_the_box_value_with_a_warning(
        app, monkeypatch, tmp_path, suspicious):
    monkeypatch.setattr(M, "PdfDpiDialog", _fake_dialog(False))
    w = _window(monkeypatch, tmp_path)
    w._drop_zone._set_files([suspicious])
    assert w._drop_zone.files() == [suspicious]
    assert not w._pdf_dpi_lbl.isHidden()
    assert "not measured" in w._pdf_dpi_lbl.text()
    w._on_create()
    assert w.choice().pdf_dpi == {str(suspicious): pytest.approx(72.0)}
