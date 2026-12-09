# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The PDF card's "Match page size" controls (#225)."""
import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication                           # noqa: E402

from aglaia.gui.sidebar.tabs.ExportTab import ExportTab              # noqa: E402
from aglaia.workers.page_geometry import MatchPageSize               # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def fresh(app, tmp_path, monkeypatch):
    monkeypatch.setenv("AGLAIA_APP_DATA_DIR", str(tmp_path))
    import importlib
    import aglaia.app_data as ad
    importlib.reload(ad)
    return ExportTab


def test_off_by_default_and_hides_its_options(fresh):
    tab = fresh()
    assert not tab.chk_match_page.isChecked()
    assert tab._match_box.isHidden()
    assert tab.match_page_options() is None
    assert tab.edit_match_exclude.placeholderText() == "11a, 22, 34b, 40b-45a"
    assert tab.combo_match_valign.currentData() == "auto"
    assert tab.combo_match_halign.currentData() == "center"


def test_bad_exclude_list_blocks_export_until_fixed(fresh):
    tab = fresh()
    tab.chk_match_page.setChecked(True)
    assert not tab._match_box.isHidden()
    tab.edit_match_exclude.setText("11a, 4x4")
    assert not tab.btn_export.isEnabled()
    assert not tab.lbl_match_error.isHidden()
    tab.edit_match_exclude.setText("11a, 40b-45a")
    assert tab.btn_export.isEnabled()
    assert tab.lbl_match_error.isHidden()
    tab.combo_match_valign.setCurrentIndex(tab.combo_match_valign.findData("top"))
    assert tab.match_page_options() == MatchPageSize("11a, 40b-45a", "top",
                                                     "center")
    # a busy spell does not re-enable a refused export
    tab.edit_match_exclude.setText("nope")
    tab.set_busy("x")
    tab.set_busy("")
    assert not tab.btn_export.isEnabled()


def test_toggle_and_alignment_persist(fresh):
    tab = fresh()
    tab.chk_match_page.setChecked(True)
    tab.combo_match_halign.setCurrentIndex(tab.combo_match_halign.findData("left"))
    again = fresh()
    assert again.chk_match_page.isChecked()
    assert again.combo_match_halign.currentData() == "left"


# ── Inspect page sizes (#228) ─────────────────────────────────────────

def _rows():
    import io

    from PIL import Image
    rows = []
    for (scan, br), (w, h) in zip(
            [(1, ""), (2, "A"), (2, "B"), (3, "")],
            [(400, 600), (410, 590), (420, 900), (400, 600)]):
        buf = io.BytesIO()
        Image.new("L", (w // 4, h // 4), 200).save(buf, "PNG")
        rows.append({"scan_idx": scan, "branch_path": br, "width": w,
                     "height": h, "dpi": 72.0, "blob": buf.getvalue(),
                     "node_id": 100 + len(rows)})
    return rows


def test_inspect_click_adds_and_removes_the_page(fresh):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    tab = fresh()
    tab.chk_match_page.setChecked(True)
    tab.set_pages_provider(_rows)
    tab.btn_match_inspect.click()
    dlg = tab.inspector
    assert dlg is not None and dlg.isVisible() and dlg.isModal()
    plot = dlg.plot
    s = dlg.plot.summary
    assert s.sets_h == {2}                         # 2b, the 900-pt page
    tall = dlg.points[2]
    at = plot.to_screen(tall.w_mm, tall.h_mm).toPoint()
    QTest.mouseClick(plot, Qt.MouseButton.LeftButton, pos=at)
    assert tab.edit_match_exclude.text() == "2b"
    assert dlg.plot.summary.sets_h == {0, 3}       # recomputed live
    assert 2 in dlg.plot.excluded
    # hover shows the label and a thumbnail
    # (QTest.mouseMove does not reach a widget on the offscreen platform)
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QMouseEvent
    QApplication.sendEvent(plot, QMouseEvent(
        QEvent.Type.MouseMove, QPointF(at), plot.mapToGlobal(QPointF(at)),
        Qt.MouseButton.NoButton, Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier))
    assert dlg._tip.isVisible()
    assert not dlg._tip.pixmap().isNull()
    assert "2b" in dlg.tooltip_text(2)
    # and a second click takes it out again
    QTest.mouseClick(plot, Qt.MouseButton.LeftButton, pos=at)
    assert tab.edit_match_exclude.text() == ""
    dlg.close()


def test_inspect_says_why_it_will_not_cut_a_range(fresh):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    tab = fresh()
    tab.chk_match_page.setChecked(True)
    tab.edit_match_exclude.setText("1-3")
    tab.set_pages_provider(_rows)
    tab.btn_match_inspect.click()
    dlg = tab.inspector
    pt = dlg.points[1]
    QTest.mouseClick(dlg.plot, Qt.MouseButton.LeftButton,
                     pos=dlg.plot.to_screen(pt.w_mm, pt.h_mm).toPoint())
    assert tab.edit_match_exclude.text() == "1-3"
    assert not dlg.lbl_refused.isHidden()
    assert "1-3" in dlg.lbl_refused.text()
    dlg.close()


def test_exclude_errors_are_shown_through_tr(fresh):
    tab = fresh()
    tab.chk_match_page.setChecked(True)
    tab.edit_match_exclude.setText("11a, 4x4")
    assert tab.match_page_error() == "not a page label: “4x4”"


def test_inspect_right_click_opens_the_page_in_the_debug_view(fresh):
    """#233: right-click → the modal closes and the host is asked to open
    that page's node in the debug viewer; the miniature says so."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    tab = fresh()
    tab.chk_match_page.setChecked(True)
    tab.set_pages_provider(_rows)
    asked = []
    tab.inspect_page_requested.connect(lambda nid, lab: asked.append((nid, lab)))
    tab.btn_match_inspect.click()
    dlg = tab.inspector
    assert "Right-click" in dlg.tooltip_text(2)
    pt = dlg.points[2]
    at = dlg.plot.to_screen(pt.w_mm, pt.h_mm).toPoint()
    QTest.mouseClick(dlg.plot, Qt.MouseButton.RightButton, pos=at)
    assert asked == [(102, pt.label)]
    assert not dlg.isVisible()
    assert tab.edit_match_exclude.text() == ""      # right-click excludes nothing


def test_pdf_options_follow_the_cards_that_produce_a_pdf(fresh):
    """#234: one `pdf_options` widget, moved into the textpack card and into
    a destination card sending PDF/textpack; hidden for Markdown / slim."""
    tab = fresh()
    tab.show()
    opts = tab.pdf_options
    tab.set_markdown_available(True)          # textpack needs an OCR run

    def pick(key):
        # what a click does: select, then currentChanged
        assert tab.format_group.set_current_key(key), key
        tab.format_group.currentChanged.emit(key)
        QApplication.processEvents()    # a card added to a shown tab shows queued
    for key, shown in (("pdf", True), ("markdown", False), ("slim", False),
                       ("textpack", True)):
        pick(key)
        assert opts.isVisibleTo(tab) is shown, key
    assert opts.parentWidget() is tab._pdf_hosts["textpack"].parentWidget()
    # a destination card: fake one with two formats
    from types import SimpleNamespace
    dest = SimpleNamespace(name="corpus", display="Corpus", description="",
                           accepts=("pdf", "md", "textpack"),
                           missing_settings=lambda: [])
    tab._add_destination_card(dest)
    key = tab.SEND_PREFIX + "corpus"
    pick(key)
    assert opts.isVisibleTo(tab)
    assert opts.parentWidget() is tab._pdf_hosts[key].parentWidget()
    combo = tab._dest_formats["corpus"]
    combo.setCurrentIndex(combo.findData("md"))
    assert not opts.isVisibleTo(tab)
    combo.setCurrentIndex(combo.findData("textpack"))
    QApplication.processEvents()
    assert opts.isVisibleTo(tab)
    # one widget, same state everywhere
    assert tab.chk_match_page.parentWidget() is not None
    tab.refresh_destinations()            # deletes the fake card
    QApplication.processEvents()
    assert opts.parentWidget() is tab._pdf_hosts["pdf"].parentWidget()
    assert opts.isVisibleTo(tab)          # fell back to the PDF card
    # Markdown going away while textpack is selected falls back to PDF
    pick("textpack")
    tab.set_markdown_available(False)
    assert tab.current_format() == "pdf" and opts.isVisibleTo(tab)
