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


def test_the_capture_sound_is_off_until_the_user_turns_it_on(tab, monkeypatch):
    from aglaia.gui import capture_sound
    played = []
    monkeypatch.setattr(capture_sound, "play", lambda: played.append(1))
    assert not tab.sound_check.isChecked()
    capture_sound.play_if_enabled()
    assert played == []
    tab.sound_check.setChecked(True)        # the preview
    assert played == [1]
    tab._save_and_apply()
    capture_sound.play_if_enabled()
    assert played == [1, 1]


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_the_sound_uses_the_player_of_the_system(monkeypatch, platform):
    import wave
    from types import SimpleNamespace

    from aglaia.gui import capture_sound as cs
    ran = []
    monkeypatch.setattr(cs, "sys", SimpleNamespace(platform=platform, frozen=True))
    monkeypatch.setattr(cs.shutil, "which", lambda n: n if n == "paplay" else None)
    monkeypatch.setattr(cs.subprocess, "run", lambda c, **k: ran.append((c, k["env"])))
    monkeypatch.setattr(cs.threading, "Thread", lambda target, args, daemon:
                        SimpleNamespace(start=lambda: target(*args)))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/bundle")
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "/system")
    cs.play()
    (command, env), = ran
    assert command[0] == {"darwin": "afplay", "linux": "paplay"}[platform]
    assert env["LD_LIBRARY_PATH"] == "/system"
    with wave.open(command[1]) as w:
        assert 0.05 < w.getnframes() / w.getframerate() < 0.5
    monkeypatch.setattr(cs.shutil, "which", lambda n: None)
    if platform == "linux":
        cs.play()                           # no player: no sound, no error
        assert len(ran) == 1


def test_the_export_tab_starts_with_the_pdf_defaults(tab, monkeypatch):
    from aglaia.gui.sidebar.tabs import ExportTab
    from aglaia.gui.SettingsTab import SettingsTab
    module = __import__("sys").modules[ExportTab.__module__]
    monkeypatch.setattr(module, "jbig2_available", lambda: True)
    export = ExportTab()
    export.set_ocr_layer_available(True)
    assert not export.chk_jbig2.isChecked() and export.chk_ocr_layer.isChecked()
    settings = SettingsTab()
    assert not settings.jbig2_check.isChecked()
    settings.jbig2_check.setChecked(True)
    settings._save_and_apply()
    export.chk_ocr_layer.setChecked(False)  # a choice for this export
    export.apply_pdf_defaults()
    assert export.chk_jbig2.isChecked()
    assert not export.chk_ocr_layer.isChecked()
    settings.ocr_layer_check.setChecked(False)
    settings._save_and_apply()
    fresh = ExportTab()
    fresh.set_ocr_layer_available(True)
    assert fresh.chk_jbig2.isChecked() and not fresh.chk_ocr_layer.isChecked()


def test_the_author_of_the_sound_is_credited():
    from aglaia.assets import asset_path
    from aglaia.gui.AboutDialog import build_about_html
    for text in (build_about_html(),
                 asset_path("sounds", "CREDITS.txt").read_text(encoding="utf-8")):
        assert "jacko4526" in text and "creativecommons.org/licenses/by/4.0" in text


def test_a_capture_sounds_only_when_a_page_was_saved(tab, monkeypatch):
    import sys
    from unittest.mock import MagicMock

    import numpy as np

    from aglaia.gui import capture_sound
    from aglaia.gui.MainWindow import MainWindow
    module = sys.modules[MainWindow.__module__]
    played = []
    monkeypatch.setattr(capture_sound, "play_if_enabled", lambda: played.append(1))
    for name in ("db_session", "Persister", "ScanRepo"):
        monkeypatch.setattr(module, name, MagicMock())
    module.ScanRepo.return_value.get.return_value = {"idx": 1}
    module.ScanRepo.return_value.create.return_value = 1
    module.Persister.return_value.persist_node.return_value = 1
    window = MagicMock(calibration=None, _ocr_worker=None, current_idx=0,
                       slug_name="s", pipeline_version_id=1)
    window.args.options = {"general": {"input_dpi": 300}}
    window.webcam_thread.get_frame.return_value = None
    MainWindow.capture(window)
    assert played == []
    window.webcam_thread.get_frame.return_value = np.zeros((8, 8, 3), np.uint8)
    MainWindow.capture(window)
    assert played == [1] and window.processing_queue.put.call_count == 1
