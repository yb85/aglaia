"""The Settings view: every control writes a value that something reads."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from aglaia.app_data import db as cfg


@pytest.fixture
def tab(tmp_path, monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setenv("AGLAIA_APP_DATA_DIR", str(tmp_path))
    from aglaia.gui.SettingsTab import SettingsTab
    with cfg.session() as conn:
        cfg.set(conn, cfg.KEY_OCR_DEFAULTS,
                {"engine": "glm", "languages": ["la"], "complement": "none"})
        cfg.set(conn, cfg.KEY_INPUT_DPI, 138.16)
    t = SettingsTab()
    yield t
    t.deleteLater()


def test_apply_writes_the_settings_and_nothing_else(tab):
    with cfg.session() as conn:
        before = cfg.items(conn)
    tab.voice_check.setChecked(True)
    tab.tip_check.setChecked(False)
    tab.workers_slider.setValue(3)
    done = []
    tab.applied.connect(lambda: done.append(1))
    tab._save_and_apply()
    with cfg.session() as conn:
        after = cfg.items(conn)
    assert done == [1]
    changed = {k for k in after if after[k] != before.get(k)}
    assert changed == {cfg.KEY_VOICE_AT_STARTUP, cfg.KEY_DISABLE_TIP_BUTTONS,
                       cfg.KEY_WORKERS}
    assert after[cfg.KEY_OCR_DEFAULTS]["complement"] == "none"
    assert after[cfg.KEY_INPUT_DPI] == 138.16


def test_engines_have_their_plain_names(tab):
    assert tab.ocr_engine_combo.currentData() == "glm"
    assert tab.ocr_engine_combo.currentText() != "glm"


def test_the_sidebar_tip_button_can_be_hidden(tab):
    from aglaia.gui.sidebar.ActivityBar import ActivityBar
    bar = ActivityBar()
    bar.add_tip_button(lambda: None)
    bar.set_tip_visible(False)
    assert bar._mid_container.isHidden()
    bar.set_tip_visible(True)
    assert not bar._mid_container.isHidden()
