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
