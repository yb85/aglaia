# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Small custom widgets used by the modernized Qt UI.

Currently exposes:

  * `Switch` — animated toggle pill, drop-in replacement for QCheckBox
    where the boolean is a setting (persist, enabled, etc.). Painted
    manually because QSS can't draw the thumb circle reliably.
  * `Card` — rounded QFrame with `objectName == "Card"` so the QSS in
    `aglaia.gui.theme` styles it as an elevated container.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import (
    QEasingCurve, QEvent, QObject, QPropertyAnimation, QRectF, QSize, Qt,
    Property,
)
from PySide6.QtGui import QColor, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QAbstractButton, QFrame, QLabel, QPushButton, QSizePolicy, QVBoxLayout,
    QWidget,
)

from aglaia.gui.colors import (
    COLOR_FONT_INVERSE,
    COLOR_OUTLINE,
    COLOR_OUTLINE_BUTTON_STRONG,
    COLOR_PRIMARY,
    COLOR_REVIEW,
    qcolor,
)


#: Human-readable names for the manual-override fields, in the order a page
#: is processed. Used by every view's tooltip so the same page reads the same
#: way wherever the user meets it (M9 #102).
MANUAL_FIELD_LABELS = {
    "skew_deg": "deskew angle",
    "roi": "page ROI",
    "quad": "keystone quad",
    "curl": "dewarp curl",
    "binding_side": "binding side",
    "force": "forced dewarp",
}


def manual_tooltip(fields) -> str:
    """"Hand-tuned: deskew angle, dewarp curl" — or "" for no override."""
    names = [MANUAL_FIELD_LABELS[f] for f in MANUAL_FIELD_LABELS
             if f in set(fields or ())]
    if not names:
        return ""
    return "Hand-tuned: " + ", ".join(names)


class ManualPip(QLabel):
    """A mark on a page the user tuned by hand (M9 #102).

    A hand-edited page is not a warning: it reads as a MARK, not an alert, and
    must not compete with the disable strike or the trashed state. So: the
    primary accent, one glyph, no text — at a glance you see that a page
    differs from its neighbours, and the tooltip says how.

    It was a 7 px dot in the top-right corner, which was both too small to
    notice and sitting exactly where the next-page chevron is: the two
    overlapped, and the dot lost. Now it is a `hand` glyph on the bottom
    edge, centred — the same treatment as the OCR badge on the bottom right,
    which is the vocabulary for "state of this page" already established.
    """

    SIZE = 18

    def __init__(self, fields, parent=None):
        super().__init__(parent)
        self._fields = list(fields or [])
        self.setFixedSize(self.SIZE, self.SIZE)
        self.setScaledContents(True)
        self.setStyleSheet("background: transparent; border: none;")
        self.setToolTip(manual_tooltip(self._fields))
        try:
            from aglaia.gui.theme import lucide_pixmap
            self.setPixmap(lucide_pixmap("hand", color=COLOR_PRIMARY,
                                         size=self.SIZE))
        except Exception:
            pass


#: What each review code (#249, `meta["review_reasons"]`) means, in words a
#: user can act on. An unknown code (a plugin's) is shown as is.
REVIEW_REASON_LABELS = {
    "trap:full_width": "keystone skipped — too few full-width lines",
    "trap:shear": "keystone sheared",
    "trap:convergence": "keystone skipped — implausible convergence",
    "trap:side_ratio": "keystone skipped — implausible side ratio",
    "trap:text_coverage": "keystone skipped — it missed part of the text",
    "dewarp:curl_railed": "dewarp curl at its limit on a sparse page",
    "dewarp:stretch_weak": "dewarp stretches a sparse page",
    "dewarp:stretch_extreme": "dewarp stretches the page strongly",
    "dewarp:page_size": "page size doubtful — the output may be out of scale",
    # The joint fit was dropped and the page went through keystone + dewarp.
    "rectify:joint_failed": "page shape not found — used keystone and dewarp",
    "rectify:joint_review": "page shape doubtful — used keystone and dewarp",
    "rectify:focal": "camera distance implausible — used keystone and dewarp",
    "rectify:margins": "margins don't line up — used keystone and dewarp",
    "rectify:pose": "page tilt implausible — used keystone and dewarp",
}


def review_tooltip(reasons) -> str:
    """"Check this page: keystone sheared; …" — or "" when not flagged."""
    names = [REVIEW_REASON_LABELS.get(r, r) for r in (reasons or ())]
    if not names:
        return ""
    return "Check this page: " + "; ".join(names)


class ReviewBadge(QLabel):
    """The mark on a page a step flagged for review (#249).

    Worth a look rather than a problem — the step doubts its output, which is
    usually fine — so it takes its own yellowish green, not the warning amber;
    a glyph and no text, so a book with a few flagged pages does not turn into a wall of
    badges. The tooltip says which step doubts what."""

    SIZE = 18

    def __init__(self, reasons, parent=None):
        super().__init__(parent)
        self._reasons = list(reasons or [])
        self.setFixedSize(self.SIZE, self.SIZE)
        self.setScaledContents(True)
        # Scoped to the badge: a bare rule also styles its tooltip.
        self.setStyleSheet(
            "ReviewBadge { background: transparent; border: none; }")
        self.setToolTip(review_tooltip(self._reasons))
        try:
            from aglaia.gui.theme import lucide_pixmap
            self.setPixmap(lucide_pixmap("flag", color=COLOR_REVIEW,
                                         size=self.SIZE))
        except Exception:
            pass


def make_icon_button(
    icon_name: str,
    *,
    size: int = 24,
    icon_size: int = 16,
    color: str = COLOR_OUTLINE_BUTTON_STRONG,
    bg: str = "transparent",
    hover_bg: Optional[str] = None,
    hover_color: Optional[str] = None,
    border: str = "none",
    parent: Optional[QWidget] = None,
    tooltip: Optional[str] = None,
) -> QPushButton:
    """Round-pill icon button. Replaces the hand-rolled QPushButton +
    setIcon + setIconSize + setFixedSize + setStyleSheet recipes
    scattered through ScanItemWidget."""
    from aglaia.gui.theme import lucide

    btn = QPushButton("", parent)
    btn.setIcon(lucide(icon_name, color=color, size=icon_size))
    btn.setIconSize(QSize(icon_size, icon_size))
    btn.setFixedSize(size, size)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    if hover_color:
        # QSS cannot recolour an icon — it is a pixmap, not text — so the
        # tint is swapped on enter/leave. Lets a destructive button sit
        # quiet in a dense grid and go red only under the pointer, where it
        # is actually about to happen.
        rest = lucide(icon_name, color=color, size=icon_size)
        hot = lucide(icon_name, color=hover_color, size=icon_size)
        btn.installEventFilter(_IconHover(btn, rest, hot))
    radius = size // 2
    hover_rule = (
        f"QPushButton:hover {{ background-color: {hover_bg}; }}"
        if hover_bg else ""
    )
    btn.setStyleSheet(
        f"QPushButton {{ background-color: {bg}; border: {border};"
        f"  border-radius: {radius}px; }}"
        f"{hover_rule}"
    )
    if tooltip:
        btn.setToolTip(tooltip)
    return btn


class _IconHover(QObject):
    """Swap a button's icon on hover. Parented to the button so it lives
    exactly as long as it, and dies with it."""

    def __init__(self, btn: QPushButton, rest, hot):
        super().__init__(btn)
        self._rest, self._hot = rest, hot

    def eventFilter(self, obj, ev):  # noqa: N802 — Qt API
        t = ev.type()
        if t == QEvent.Type.Enter:
            obj.setIcon(self._hot)
        elif t == QEvent.Type.Leave:
            obj.setIcon(self._rest)
        return False


def place_overlay(btn: QPushButton, container: QWidget, x: int, y: int) -> None:
    """Reparent + position a button as an overlay on `container`. Used
    for the trash / nav buttons that float on top of thumbnails."""
    btn.setParent(container)
    btn.move(x, y)
    btn.show()


class Switch(QAbstractButton):
    """iOS/Material-style toggle pill.

    Inherits QAbstractButton.toggled(bool) — connect to it the same as
    QCheckBox. Animates thumb position when the state changes. Colors are
    exposed as Qt properties so the QSS in `aglaia.gui.theme` can theme them
    without touching this file.
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._track_off = qcolor(COLOR_OUTLINE)
        self._track_on = QColor(COLOR_PRIMARY)
        self._thumb = QColor(COLOR_FONT_INVERSE)
        self._offset = 2.0
        self._anim = QPropertyAnimation(self, b"offset", self)
        self._anim.setDuration(140)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.toggled.connect(self._on_toggled)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        return QSize(44, 24)

    # ── animated thumb position ─────────────────────────────────────
    def _on_toggled(self, on: bool):
        end = (self.width() - self.height() + 2) if on else 2.0
        self._anim.stop()
        self._anim.setStartValue(self._offset)
        self._anim.setEndValue(float(end))
        self._anim.start()

    def get_offset(self) -> float:
        return self._offset

    def set_offset(self, v: float):
        self._offset = float(v)
        self.update()

    offset = Property(float, fget=get_offset, fset=set_offset)

    # Theme-controlled colour properties
    def _get_track_off(self):
        return self._track_off

    def _set_track_off(self, c: QColor):
        self._track_off = QColor(c)
        self.update()

    trackOff = Property(QColor, fget=_get_track_off, fset=_set_track_off)

    def _get_track_on(self):
        return self._track_on

    def _set_track_on(self, c: QColor):
        self._track_on = QColor(c)
        self.update()

    trackOn = Property(QColor, fget=_get_track_on, fset=_set_track_on)

    def _get_thumb(self):
        return self._thumb

    def _set_thumb(self, c: QColor):
        self._thumb = QColor(c)
        self.update()

    thumb = Property(QColor, fget=_get_thumb, fset=_set_thumb)

    # ── paint ───────────────────────────────────────────────────────
    def paintEvent(self, _ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0, 0, self.width(), self.height())
        radius = rect.height() / 2.0
        # Track
        track = QColor(self._track_on if self.isChecked() else self._track_off)
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        p.fillPath(path, track)
        # Thumb (offset along x, slightly inset)
        thumb_size = rect.height() - 4
        x = self._offset
        thumb_rect = QRectF(x, 2, thumb_size, thumb_size)
        tpath = QPainterPath()
        tpath.addEllipse(thumb_rect)
        p.fillPath(tpath, self._thumb)
        p.end()

    def resizeEvent(self, ev):
        # Re-sync offset on size change so the thumb sits at the right edge.
        # An animation that runs already aims at the edge of the old size.
        super().resizeEvent(ev)
        self._anim.stop()
        self._offset = (self.width() - self.height() + 2) if self.isChecked() else 2.0
        self.update()


class Card(QFrame):
    """Rounded container styled via QSS in `aglaia.gui.theme` (selector
    `QFrame#Card`). Use for grouping a section of settings — pairs well
    with a `QLabel#SectionTitle` heading.

    Pass `elevated=True` for the slightly brighter background that signals
    the currently active card (e.g. the params panel).
    """

    def __init__(self, parent: QWidget | None = None, *, elevated: bool = False):
        super().__init__(parent)
        self.setObjectName("Card")
        self.setProperty("elevated", "true" if elevated else "false")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self._inner = QVBoxLayout(self)
        self._inner.setContentsMargins(14, 12, 14, 12)
        self._inner.setSpacing(8)

    def layout(self) -> QVBoxLayout:  # type: ignore[override]
        return self._inner
