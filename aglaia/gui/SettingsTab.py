# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The Settings view: what no other place of the app can set.

One column of titled sections, one row per setting: its name and a short
explanation on the left, its control on the right. A setting that a tab of
the project window holds (export format, camera, capture dpi, thumbnail
size) is not repeated here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QScrollArea, QSlider, QVBoxLayout, QWidget,
)

from aglaia.app_data import db as cfg
from aglaia.app_data.supporter import is_supporter_key
from aglaia.gui.LanguageTagInput import LanguageTagInput
from aglaia.gui.colors import (
    COLOR_FONT_PRIMARY, COLOR_OUTLINE_SUBTLE, COLOR_SUCCESS, COLOR_WARNING,
)
from aglaia.gui.widgets import Switch

_HIDDEN_WARNINGS = (cfg.KEY_WORKERS_RAM_WARN_DISMISSED,
                    cfg.KEY_LAYOUT_HEURISTIC_NO_WARN,
                    cfg.KEY_MODELS_PROMPT_DISMISSED)

#: Wider, the eye loses the line between a name and its control.
_COLUMN_MAX_PX = 760
_CONTROL_PX = 300


def QT_TRANSLATE_NOOP(context: str, text: str) -> str:  # noqa: N802 — Qt naming
    """Local stand-in for Qt's macro: marks the string for lupdate while
    returning the raw English at module-load time. The actual translation
    is looked up at use time via `self.tr(label)`."""
    return text


THEMES = [
    (QT_TRANSLATE_NOOP("SettingsTab", "System"), "system"),
    (QT_TRANSLATE_NOOP("SettingsTab", "Light"), "light"),
    (QT_TRANSLATE_NOOP("SettingsTab", "Dark"), "dark"),
]


class _PathRow(QWidget):
    """Editable line edit + browse button → directory picker."""

    def __init__(self, initial: str, *, parent=None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.edit = QLineEdit(initial)
        browse = QPushButton(self.tr("Browse…"))
        browse.clicked.connect(self._pick)
        row.addWidget(self.edit, 1)
        row.addWidget(browse)

    def _pick(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, self.tr("Pick directory"),
                                                  self.edit.text() or str(Path.home()))
        if chosen:
            self.edit.setText(chosen)

    def value(self) -> str:
        return self.edit.text().strip()


class SettingsTab(QWidget):
    """Tab-hosted config editor. Saves on Apply, discards on Cancel.

    `applied` fires after the values are in the per-user config DB so the host
    (MainWindow) can re-read its caches; `cancel_requested` fires when the user
    backs out without saving. The host removes the tab on either signal.
    """

    applied = Signal()
    cancel_requested = Signal()
    open_downloader_requested = Signal()
    edit_shortcuts_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(540)
        with cfg.session() as conn:
            cfg.bootstrap(conn)
            self._values: dict[str, Any] = cfg.items(conn)

        column = QWidget()
        column.setMaximumWidth(_COLUMN_MAX_PX)
        self._column = QVBoxLayout(column)
        self._column.setContentsMargins(0, 0, 0, 0)
        self._column.setSpacing(14)
        self._build_general()
        self._build_scanning()
        self._build_ocr()
        self._build_export()
        self._build_files()
        self._build_updates()
        self._column.addStretch(1)

        body = QWidget()
        body_h = QHBoxLayout(body)
        body_h.setContentsMargins(8, 8, 8, 8)
        body_h.addStretch(1)
        body_h.addWidget(column, 100)
        body_h.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(body)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton(self.tr("Cancel"))
        cancel_btn.clicked.connect(self.cancel_requested)
        btn_row.addWidget(cancel_btn)
        apply_btn = QPushButton(self.tr("Apply"))
        apply_btn.setDefault(True)
        apply_btn.clicked.connect(self._save_and_apply)
        btn_row.addWidget(apply_btn)

        v = QVBoxLayout(self)
        v.setContentsMargins(16, 16, 16, 16)
        v.setSpacing(12)
        v.addWidget(scroll, 1)
        v.addLayout(btn_row)

    # ── layout ──────────────────────────────────────────────────

    def _section(self, title: str) -> None:
        if self._column.count():
            rule = QFrame()
            rule.setFixedHeight(1)
            rule.setStyleSheet(f"background-color: {COLOR_OUTLINE_SUBTLE};")
            self._column.addSpacing(6)
            self._column.addWidget(rule)
            self._column.addSpacing(6)
        head = QLabel(title)
        head.setStyleSheet(
            f"color: {COLOR_FONT_PRIMARY}; font-weight: 600; font-size: 15px;")
        self._column.addWidget(head)

    def _row(self, name: str, control: QWidget, help_text: str = "",
             *, width: int = _CONTROL_PX) -> QLabel | None:
        """One setting. Returns the label of the explanation, if any."""
        row = QHBoxLayout()
        row.setSpacing(24)
        text = QVBoxLayout()
        text.setSpacing(2)
        text.addStretch(1)
        text.addWidget(QLabel(name))
        note = None
        if help_text:
            note = QLabel(help_text)
            note.setObjectName("HelpText")
            note.setWordWrap(True)
            text.addWidget(note)
        text.addStretch(1)
        row.addLayout(text, 1)
        if isinstance(control, Switch):
            control.setAccessibleName(name)
        else:
            control.setFixedWidth(width)
        row.addWidget(control, 0, Qt.AlignmentFlag.AlignRight
                      | Qt.AlignmentFlag.AlignVCenter)
        self._column.addLayout(row)
        return note

    def _switch(self, key: str, default: bool) -> Switch:
        w = Switch()
        w.setChecked(bool(self._values.get(key, default)))
        return w

    # ── sections ────────────────────────────────────────────────

    def _build_general(self) -> None:
        self._section(self.tr("General"))
        self.theme_combo = QComboBox()
        for label, value in THEMES:
            self.theme_combo.addItem(self.tr(label), value)
        self._select_by_data(self.theme_combo, self._values.get(cfg.KEY_THEME, "system"))
        self._row(self.tr("Theme"), self.theme_combo,
                  self.tr("Changes at the next start."))

        from aglaia.i18n import SUPPORTED_LOCALES
        self.language_combo = QComboBox()
        for value, label in SUPPORTED_LOCALES:
            self.language_combo.addItem(self.tr(label), value)
        self._select_by_data(self.language_combo,
                             self._values.get(cfg.KEY_LANGUAGE, ""))
        self._row(self.tr("Language"), self.language_combo,
                  self.tr("Changes at the next start."))

        self.warnings_btn = QPushButton(self.tr("Show again"))
        self.warnings_btn.setEnabled(
            any(self._values.get(k) for k in _HIDDEN_WARNINGS))
        self.warnings_btn.clicked.connect(self._show_warnings_again)
        self._row(self.tr("Hidden warnings"), self.warnings_btn, self.tr(
            "The messages for which you chose not to be asked again."))

        # A tip buys the right to hide the tip buttons. Version 1.0.1 let
        # anybody hide them: who did keeps that choice.
        self._tips_hidden = bool(self._values.get(cfg.KEY_DISABLE_TIP_BUTTONS))
        self.supporter_edit = QLineEdit()
        self.tip_check = Switch()
        self.tip_check.setChecked(not self._tips_hidden)
        if self._values.get(cfg.KEY_SUPPORTER) or self._tips_hidden:
            self._row(self.tr("Show the tip buttons"), self.tip_check,
                      self.tr("Thank you for your support!"))
            return
        self.supporter_edit.setPlaceholderText(self.tr("Paste the key here"))
        self._supporter_note = self._row(
            self.tr("Supporter key"), self.supporter_edit, self._supporter_help())
        self.supporter_edit.textChanged.connect(self._check_supporter_key)

    def _supporter_help(self) -> str:
        return self.tr("You get it with a tip. It hides the tip buttons.")

    def _check_supporter_key(self, text: str) -> None:
        good = is_supporter_key(text)
        self.tip_check.setChecked(not good)
        assert self._supporter_note is not None
        self._supporter_note.setText(
            self.tr("Thank you for your support! Press Apply to hide the tip buttons.")
            if good else self.tr("This is not a valid key.") if text.strip()
            else self._supporter_help())
        self._supporter_note.setStyleSheet(
            f"color: {COLOR_SUCCESS};" if good else
            f"color: {COLOR_WARNING};" if text.strip() else "")

    def _show_warnings_again(self) -> None:
        with cfg.session() as conn:
            for key in _HIDDEN_WARNINGS:
                cfg.set(conn, key, False)
        self.warnings_btn.setEnabled(False)

    def _build_scanning(self) -> None:
        from aglaia.gui.ModePicker import pipeline_choices
        self._section(self.tr("Scanning"))
        self.pipeline_combo = QComboBox()
        for label, file_name in pipeline_choices():
            self.pipeline_combo.addItem(label, file_name)
        self._select_by_data(self.pipeline_combo,
                             self._values.get(cfg.KEY_DEFAULT_PIPELINE, ""))
        self._first_pipeline = self.pipeline_combo.currentData()
        self._row(self.tr("Pipeline for new projects"), self.pipeline_combo,
                  self.tr("Selected first when you create a project."))

        self.restore_btn = QPushButton(self.tr("Restore…"))
        self.restore_btn.clicked.connect(self._restore_pipelines)
        self._row(self.tr("Original pipelines"), self.restore_btn, self.tr(
            "Puts back the version of the app where you changed one."))
        self._sync_restore()

        keys_btn = QPushButton(self.tr("Edit…"))
        keys_btn.clicked.connect(self.edit_shortcuts_requested)
        self._row(self.tr("Keyboard shortcuts"), keys_btn,
                  self.tr("Also in the Capture tab."))

        self.voice_check = self._switch(cfg.KEY_VOICE_AT_STARTUP, False)
        self._row(self.tr("Voice commands"), self.voice_check,
                  self.tr("Listens as soon as a capture project opens."))

        from aglaia.gui import capture_sound
        self.sound_check = self._switch(cfg.KEY_CAPTURE_SOUND, False)
        # Hear it before you choose it.
        self.sound_check.toggled.connect(lambda on: on and capture_sound.play())
        self._row(self.tr("Sound at each capture"), self.sound_check, self.tr(
            "Tells you that the page is saved, without a look at the screen."))

        # Slider position 0 = AUTO (CPU-budget derived); 1..N = manual count.
        from aglaia.worker_count import auto_workers
        auto = auto_workers()

        def shown(v: int) -> str:
            return self.tr("auto ({n})").format(n=auto) if v == 0 else str(v)
        cur = max(0, min(16, int(self._values.get(cfg.KEY_WORKERS, 0))))
        self.workers_slider = QSlider(Qt.Orientation.Horizontal)
        self.workers_slider.setRange(0, 16)
        self.workers_slider.setValue(cur)
        self.workers_value = QLabel(shown(cur))
        self.workers_value.setMinimumWidth(64)
        self.workers_slider.valueChanged.connect(
            lambda v: self.workers_value.setText(shown(v)))
        wrap = QWidget()
        h = QHBoxLayout(wrap)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.workers_slider, 1)
        h.addWidget(self.workers_value)
        self._row(self.tr("Pages processed at the same time"), wrap, self.tr(
            "Automatic suits most computers. Changes at the next start."))

    def _build_ocr(self) -> None:
        self._section(self.tr("Text recognition (OCR)"))
        from aglaia.workers.ocr import ENGINE_REGISTRY
        from aglaia.workers.ocr.apple_caps import probe_apple_caps
        defaults = self._values.get(cfg.KEY_OCR_DEFAULTS) or {}
        chosen = defaults.get("engine", "apple_vision")
        mac = probe_apple_caps().is_macos
        self.ocr_engine_combo = QComboBox()
        for name, cls in ENGINE_REGISTRY.items():
            if name.startswith("apple_") and not mac and name != chosen:
                continue
            self.ocr_engine_combo.addItem(getattr(cls, "display", "") or name, name)
        self._select_by_data(self.ocr_engine_combo, chosen)
        self._row(self.tr("Default engine"), self.ocr_engine_combo)

        self.ocr_langs = LanguageTagInput()
        self.ocr_langs.set_tags(list(defaults.get("languages") or ["fr-FR"]))
        # Vision's actual supported set — only the Apple engines use it.
        try:
            from aglaia.workers.ocr.apple_vision import supported_languages
            self.ocr_langs.set_allowed_languages(supported_languages())
        except Exception:
            pass
        self._row(self.tr("Languages of the texts"), self.ocr_langs,
                  self.tr("For the Apple engines. The others find the language."))

    def _build_export(self) -> None:
        from aglaia.gui.sidebar.tabs.ExportTab import jbig2_available
        self._section(self.tr("PDF export"))
        self.jbig2_check = self._switch(cfg.KEY_PDF_JBIG2, True)
        self._row(self.tr("Smallest black and white pages (JBIG2)"),
                  self.jbig2_check, self.tr(
            "About 30% smaller. Turn it off if another program cannot read "
            "the PDF.") if jbig2_available() else self.tr(
            "Not available in this version of the app."))
        self.jbig2_check.setEnabled(jbig2_available())
        self.ocr_layer_check = self._switch(cfg.KEY_PDF_OCR_LAYER, True)
        self._row(self.tr("Searchable text"), self.ocr_layer_check, self.tr(
            "Adds the OCR text to the PDF, when the project has it."))

    def _build_files(self) -> None:
        from aglaia.app_data import app_data_dir
        from aglaia.app_data.filetype_register import filetype_registration_available
        from aglaia.gui.path_reveal import make_label_paths_clickable
        self._section(self.tr("Files"))
        self.models_dir_row = _PathRow(
            str(self._values.get(cfg.KEY_MODELS_DIR, "") or ""))
        self.models_dir_row.edit.setPlaceholderText(self.tr("Default folder"))
        note = self._row(self.tr("Folder of the models"), self.models_dir_row, "-")
        assert note is not None
        make_label_paths_clickable(note)
        self._models_effective_label = note
        self.models_dir_row.edit.textChanged.connect(self._refresh_models_effective)
        self._refresh_models_effective()

        open_btn = QPushButton(self.tr("Open model downloader…"))
        open_btn.clicked.connect(self._open_downloader)
        self._row(self.tr("Models"), open_btn, self.tr(
            "Page detection, voice commands and local OCR use them."))

        reg = QWidget()
        h = QHBoxLayout(reg)
        h.setContentsMargins(0, 0, 0, 0)
        reg_btn = QPushButton(self.tr("Register"))
        reg_btn.clicked.connect(self._register_filetype)
        unreg_btn = QPushButton(self.tr("Unregister"))
        unreg_btn.clicked.connect(self._unregister_filetype)
        # A source or CLI run has no app to bind the files to.
        if not filetype_registration_available():
            reg_btn.setEnabled(False)
            reg_btn.setToolTip(self.tr(
                "Available only from the installed Aglaïa.app — not a CLI / "
                "source run."))
        h.addWidget(reg_btn, 1)
        h.addWidget(unreg_btn)
        self._row(self.tr("Project files (.agl)"), reg, self.tr(
            "A double click on a project opens it in Aglaïa."))

        show_btn = QPushButton(self.tr("Show the folder"))
        show_btn.clicked.connect(self._show_data_folder)
        self._row(self.tr("Settings, pipelines and plugins"), show_btn,
                  str(app_data_dir()))

    def _build_updates(self) -> None:
        from aglaia.app_data import APP_NAME
        from aglaia.gui.AboutDialog import app_version
        self._section(self.tr("Updates"))
        self.update_check_box = self._switch(cfg.KEY_UPDATE_CHECK, True)
        self._row(self.tr("Look for a new version once a day"),
                  self.update_check_box, self.tr(
            "This sends the version of Aglaïa, the system and its version, and "
            "the processor type to aglaia.bibli.cc, which also records the "
            "country. Nothing is installed."))
        about_btn = QPushButton(self.tr("About Aglaïa…"))
        about_btn.clicked.connect(self._open_about)
        self._row(self.tr("{name} v{ver}").format(
            name=APP_NAME, ver=app_version()), about_btn)

    # ── actions ─────────────────────────────────────────────────

    def _sync_restore(self) -> None:
        from aglaia.app_data import bundled_pipelines_dir, pipelines_dir
        from aglaia.app_data.pipeline_copies import changed_copies
        self._changed = changed_copies(bundled_pipelines_dir(), pipelines_dir())
        self.restore_btn.setEnabled(bool(self._changed))

    def _restore_pipelines(self) -> None:
        from PySide6.QtWidgets import QMessageBox

        from aglaia.app_data import bundled_pipelines_dir, pipelines_dir
        from aglaia.app_data.pipeline_copies import restore_shipped
        names = "\n".join(p.stem for p in self._changed)
        ask = QMessageBox.question(
            self, self.tr("Original pipelines"), self.tr(
                "Replace these pipelines with the version of the app?\n\n{names}\n\n"
                "Your versions are kept in a folder beside them. Projects that "
                "exist do not change.").format(names=names))
        if ask != QMessageBox.StandardButton.Yes:
            return
        try:
            restore_shipped(bundled_pipelines_dir(), pipelines_dir())
        except OSError as e:
            QMessageBox.warning(self, self.tr("Original pipelines"), str(e))
        self._sync_restore()

    def _show_data_folder(self) -> None:
        from aglaia.app_data import app_data_dir
        from aglaia.gui.path_reveal import reveal_path
        reveal_path(app_data_dir())

    def _open_about(self) -> None:
        from aglaia.gui.AboutDialog import show_about
        show_about(self.window())

    def _refresh_models_effective(self) -> None:
        # Show what `models_dir()` *would* return given the live edit
        # (without persisting), so the user can sanity-check before Apply.
        from aglaia.app_data import app_data_dir
        raw = self.models_dir_row.edit.text().strip()
        if not raw:
            shown = app_data_dir() / "models"
        else:
            p = Path(raw).expanduser()
            shown = p if p.is_absolute() else app_data_dir() / p
        self._models_effective_label.setText(f'<a href="{shown}">{shown}</a>')

    def _open_downloader(self) -> None:
        self.open_downloader_requested.emit()

    def _register_filetype(self) -> None:
        from aglaia.app_data.filetype_register import register_filetype
        ok, msg = register_filetype()
        self._toast_or_message(ok, msg)

    def _unregister_filetype(self) -> None:
        from aglaia.app_data.filetype_register import unregister_filetype
        ok, msg = unregister_filetype()
        self._toast_or_message(ok, msg)

    def _toast_or_message(self, ok: bool, msg: str) -> None:
        # No toast service in SettingsTab — pop a simple message box.
        from PySide6.QtWidgets import QMessageBox
        QMessageBox.information(
            self,
            self.tr("File-type registration") if ok else self.tr("File-type registration failed"),
            msg,
        )

    # ── helpers ─────────────────────────────────────────────────

    @staticmethod
    def _select_by_data(combo: QComboBox, data: Any) -> None:
        for i in range(combo.count()):
            if combo.itemData(i) == data:
                combo.setCurrentIndex(i)
                return

    # ── save ────────────────────────────────────────────────────

    def _save_and_apply(self) -> None:
        with cfg.session() as conn:
            cfg.set(conn, cfg.KEY_THEME, self.theme_combo.currentData())
            cfg.set(conn, cfg.KEY_LANGUAGE,
                    self.language_combo.currentData() or "")
            cfg.set(conn, cfg.KEY_DISABLE_TIP_BUTTONS,
                    not self.tip_check.isChecked())
            if self._tips_hidden or is_supporter_key(self.supporter_edit.text()):
                cfg.set(conn, cfg.KEY_SUPPORTER, True)
            if self.pipeline_combo.currentData() != self._first_pipeline:
                cfg.set(conn, cfg.KEY_DEFAULT_PIPELINE,
                        self.pipeline_combo.currentData())
            cfg.set(conn, cfg.KEY_VOICE_AT_STARTUP, self.voice_check.isChecked())
            cfg.set(conn, cfg.KEY_CAPTURE_SOUND, self.sound_check.isChecked())
            cfg.set(conn, cfg.KEY_PDF_JBIG2, self.jbig2_check.isChecked())
            cfg.set(conn, cfg.KEY_PDF_OCR_LAYER, self.ocr_layer_check.isChecked())
            cfg.set(conn, cfg.KEY_WORKERS, int(self.workers_slider.value()))
            # The OCR tab keeps its own choices under this key ("complement").
            cfg.set(conn, cfg.KEY_OCR_DEFAULTS, {
                **(cfg.get(conn, cfg.KEY_OCR_DEFAULTS, {}) or {}),
                "engine": self.ocr_engine_combo.currentData(),
                "languages": self.ocr_langs.tags(),
            })
            cfg.set(conn, cfg.KEY_MODELS_DIR, self.models_dir_row.value())
            cfg.set(conn, cfg.KEY_UPDATE_CHECK, self.update_check_box.isChecked())
        from aglaia.gui.UpdateNotice import notifier
        notifier().changed.emit()
        self.applied.emit()
