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
    from aglaia import app_data
    monkeypatch.setattr(app_data, "_pipelines_seeded", False)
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
    tab.workers_slider.setValue(3)
    done = []
    tab.applied.connect(lambda: done.append(1))
    tab._save_and_apply()
    with cfg.session() as conn:
        after = cfg.items(conn)
    assert done == [1]
    changed = {k for k in after if after[k] != before.get(k)}
    assert changed == {cfg.KEY_VOICE_AT_STARTUP, cfg.KEY_WORKERS}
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


def _stored(key):
    with cfg.session() as conn:
        return cfg.get(conn, key)


def test_a_supporter_key_hides_the_tip_buttons(tab, monkeypatch):
    from aglaia.app_data import supporter
    from aglaia.gui.SettingsTab import SettingsTab
    monkeypatch.setattr(supporter, "_KEY_SHA256", supporter._digest("TEST-KEY"))
    tab.supporter_edit.setText("TEST-KEX")
    assert "not a valid key" in tab._supporter_note.text()
    tab._save_and_apply()
    assert not _stored(cfg.KEY_DISABLE_TIP_BUTTONS) and not _stored(cfg.KEY_SUPPORTER)
    # As a mail program may give it: other dash, other case, spaces.
    tab.supporter_edit.setText("  test\u2013key \n")
    assert "Thank you" in tab._supporter_note.text()
    tab._save_and_apply()
    assert cfg.tip_buttons_disabled() and _stored(cfg.KEY_SUPPORTER)
    # From then on a switch, in both directions.
    again = SettingsTab()
    assert not again.tip_check.isChecked()
    again.tip_check.setChecked(True)
    again._save_and_apply()
    assert not cfg.tip_buttons_disabled() and _stored(cfg.KEY_SUPPORTER)


def test_who_hid_the_buttons_before_keeps_them_hidden(tab):
    from aglaia.gui.SettingsTab import SettingsTab
    with cfg.session() as conn:
        cfg.set(conn, cfg.KEY_DISABLE_TIP_BUTTONS, True)
    SettingsTab()._save_and_apply()
    assert cfg.tip_buttons_disabled()


def test_the_default_pipeline_is_selected_in_the_new_project_window(tab):
    from aglaia.gui.ModePicker import ModePickerPanel
    assert ModePickerPanel().current_path().name == "book_curved_joint.yaml"
    i = tab.pipeline_combo.findData("sheet_flat_x1.yaml")
    assert i > 0
    tab.pipeline_combo.setCurrentIndex(i)
    tab._save_and_apply()
    assert ModePickerPanel().current_path().name == "sheet_flat_x1.yaml"
    with cfg.session() as conn:
        cfg.set(conn, cfg.KEY_DEFAULT_PIPELINE, "deleted.yaml")
    assert ModePickerPanel().current_path().name == "book_curved_joint.yaml"


def test_restore_puts_the_original_back_and_keeps_the_changed_file(tab, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from aglaia.app_data import bundled_pipelines_dir, pipelines_dir
    assert not tab.restore_btn.isEnabled()
    name = "book_flat_x1.yaml"
    mine, own = pipelines_dir() / name, pipelines_dir() / "own.yaml"
    mine.write_text("name: changed\npipeline: []\n", encoding="utf-8")
    own.write_text("name: own\npipeline: []\n", encoding="utf-8")
    tab._sync_restore()
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: QMessageBox.StandardButton.No)
    tab.restore_btn.click()
    assert "changed" in mine.read_text(encoding="utf-8")
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: QMessageBox.StandardButton.Yes)
    tab.restore_btn.click()
    assert mine.read_bytes() == (bundled_pipelines_dir() / name).read_bytes()
    kept, = pipelines_dir().glob(f"replaced-*/{name}")
    assert "changed" in kept.read_text(encoding="utf-8")
    assert own.exists() and not tab.restore_btn.isEnabled()


def test_hidden_warnings_come_back(tab):
    from aglaia.gui.SettingsTab import SettingsTab
    assert not tab.warnings_btn.isEnabled()
    with cfg.session() as conn:
        cfg.set(conn, cfg.KEY_LAYOUT_HEURISTIC_NO_WARN, True)
    t = SettingsTab()
    t.warnings_btn.click()
    assert not _stored(cfg.KEY_LAYOUT_HEURISTIC_NO_WARN)
    assert not t.warnings_btn.isEnabled()


def test_the_shortcut_editor_is_in_both_places(tab):
    from PySide6.QtWidgets import QPushButton

    from aglaia.gui.sidebar.tabs import CaptureTab
    asked = []
    tab.edit_shortcuts_requested.connect(lambda: asked.append("settings"))
    next(b for b in tab.findChildren(QPushButton) if b.text() == "Edit…").click()
    capture = CaptureTab()
    capture.edit_shortcuts_requested.connect(lambda: asked.append("capture"))
    capture.btn_edit_shortcuts.click()
    assert asked == ["settings", "capture"]


def test_the_key_reaches_the_startup_screen_and_the_sidebar(tab, monkeypatch):
    from types import SimpleNamespace

    from aglaia.app_data import supporter
    from aglaia.gui.MainWindow import MainWindow
    from aglaia.gui.StartupWindow import TIPPING_URL, StartupWindow, _LinkItem

    def tips_shown():
        shown = []
        MainWindow._show_tip_button(SimpleNamespace(
            sidebar=SimpleNamespace(set_tip_visible=shown.append)))
        w = StartupWindow()
        links = [x for x in w.findChildren(_LinkItem) if x._url == TIPPING_URL]
        w.deleteLater()
        return shown[0], len(links)
    assert tips_shown() == (True, 1)
    monkeypatch.setattr(supporter, "_KEY_SHA256", supporter._digest("TEST-KEY"))
    tab.supporter_edit.setText("TEST-KEY")
    tab._save_and_apply()
    assert tips_shown() == (False, 0)
