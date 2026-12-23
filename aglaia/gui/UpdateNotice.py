# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""One discreet line: "Aglaïa X is available" (#370).

Shown on the startup screen and in the status bar. The check itself is in
`aglaia/update_check.py`; this file runs it off the GUI thread and shows what
it learned. Building the widget never starts a check: only `app.py` does.
"""

from __future__ import annotations

import os
import threading
from typing import Optional

from PySide6.QtCore import QObject, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (
    QHBoxLayout, QPushButton, QSizePolicy, QToolButton, QWidget,
)

from aglaia import update_check
from aglaia.gui.colors import (
    COLOR_BG_OVERLAY_SOFT, COLOR_FONT_LINK, COLOR_FONT_LINK_HOVER,
    COLOR_FONT_PLACEHOLDER,
)


class _Notifier(QObject):
    """Tells every notice, on the GUI thread, that the answer may differ."""

    changed = Signal()

    def start_check(self) -> None:
        # A benchmark or a screenshot run is not a user.
        if os.environ.get("AGLAIA_TEST") or os.environ.get("AGLAIA_UI_SHOT_DIR"):
            return
        # A daemon thread, not a QThread: quitting the app must not wait for a
        # server that does not answer.
        threading.Thread(target=self._run, name="UpdateCheck",
                         daemon=True).start()

    def _run(self) -> None:
        update_check.check()
        try:
            self.changed.emit()
        except RuntimeError:
            pass    # the app is quitting and the QObject is gone


_notifier: Optional[_Notifier] = None


def notifier() -> _Notifier:
    """The one notifier of the process. First call on the GUI thread."""
    global _notifier
    if _notifier is None:
        _notifier = _Notifier()
    return _notifier


class UpdateNotice(QWidget):
    """The line and its hide button. Not visible when there is nothing to say.

    `parent` is required: it shows itself, and without one that is a window."""

    def __init__(self, parent: QWidget, *, font_px: int = 13):
        super().__init__(parent)
        self._version: Optional[str] = None
        self._command = update_check.upgrade_command()
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)

        from aglaia.gui.theme import lucide
        self.link = QPushButton()
        self.link.setFlat(True)
        self.link.setAutoDefault(False)     # Enter in the launcher is not for it
        self.link.setCursor(Qt.CursorShape.PointingHandCursor)
        self.link.setIcon(lucide("download", color=COLOR_FONT_LINK, size=14))
        self.link.setIconSize(QSize(14, 14))
        self.link.setStyleSheet(
            f"QPushButton {{ color: {COLOR_FONT_LINK}; font-size: {font_px}px;"
            " font-weight: normal; background: transparent; border: none;"
            " padding: 0; min-height: 18px; }"
            f"QPushButton:hover, QPushButton:focus {{ color:"
            f" {COLOR_FONT_LINK_HOVER}; text-decoration: underline; }}")
        self.link.setToolTip(self.tr("Copy this command") if self._command
                             else self.tr("Open the download page"))
        self.link.clicked.connect(self._on_clicked)
        row.addWidget(self.link)

        self.hide_btn = QToolButton()
        self.hide_btn.setAutoRaise(True)
        self.hide_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.hide_btn.setIcon(lucide("x", color=COLOR_FONT_PLACEHOLDER, size=12))
        self.hide_btn.setIconSize(QSize(12, 12))
        self.hide_btn.setFixedSize(18, 18)
        self.hide_btn.setStyleSheet(
            "QToolButton { background: transparent; border: none;"
            " border-radius: 9px; padding: 0; }"
            f"QToolButton:hover {{ background: {COLOR_BG_OVERLAY_SOFT}; }}")
        self.hide_btn.setToolTip(self.tr("Hide until the next version"))
        self.hide_btn.setAccessibleName(self.hide_btn.toolTip())
        self.hide_btn.clicked.connect(self._on_hide)
        row.addWidget(self.hide_btn)

        self.hide()
        notifier().changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        self._version = update_check.available_version()
        if self._version is not None:
            text = self.tr("Aglaïa {version} is available").format(
                version=self._version)
            self.link.setText(f"{text}  ·  {self._command}" if self._command
                              else text)
        self.setVisible(self._version is not None)

    def _on_clicked(self) -> None:
        if self._command is None:
            QDesktopServices.openUrl(QUrl(update_check.RELEASES_URL))
            return
        QGuiApplication.clipboard().setText(self._command)
        self.link.setText(self.tr("Command copied. Run it in a terminal."))
        QTimer.singleShot(4000, self, self.refresh)

    def _on_hide(self) -> None:
        if self._version is not None:
            update_check.hide(self._version)
        notifier().changed.emit()
