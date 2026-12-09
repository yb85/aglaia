# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Inspect page sizes (#228): width × height of every exported page.

With match page size on, the PDF page is the largest width × the largest
height of the pages not excluded — so one oversized page (a mis-crop, a
fold-out) sets the size of the whole book. This plot shows it: one point per
page, the resulting W × H as reference lines, the points that set them
ringed. Hover a point for its label and thumbnail; click it to add it to the
exclude list or take it out. Plain QPainter.

The data side is pure (`page_geometry.page_points`, `matched_size`,
`toggle_page`); this file only draws it and forwards clicks.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QLabel, QVBoxLayout,
                               QWidget)

from aglaia.gui.colors import COLOR_ERROR, COLOR_FONT_DIM, COLOR_PRIMARY, qcolor
from aglaia.workers.page_geometry import (ExcludeListError, PagePoint,
                                          SizeSummary, ToggleRefused,
                                          matched_size, resolve_exclude,
                                          toggle_page)

_MARGIN_L, _MARGIN_R, _MARGIN_T, _MARGIN_B = 48, 16, 16, 42
_R = 4.0            # point radius, px
_HIT = 8.0          # hover / click distance, px


def _nice_step(span: float) -> float:
    for step in (1, 2, 5, 10, 20, 25, 50, 100, 200, 500):
        if span / step <= 8:
            return float(step)
    return 1000.0


class PageSizePlot(QWidget):
    """The scatter. Emits `clicked(point_index)` and `hovered(index | -1)`."""

    clicked = Signal(int)
    hovered = Signal(int)
    inspect_requested = Signal(int)

    def __init__(self, points: Sequence[PagePoint],
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.points = list(points)
        self.excluded: set[int] = set()
        self.summary: Optional[SizeSummary] = None
        self._hover = -1
        self.setMouseTracking(True)
        self.setMinimumSize(420, 320)
        ws = [p.w_mm for p in self.points] or [0.0]
        hs = [p.h_mm for p in self.points] or [0.0]
        pad_w = max(5.0, 0.08 * (max(ws) - min(ws)))
        pad_h = max(5.0, 0.08 * (max(hs) - min(hs)))
        self._x0, self._x1 = max(0.0, min(ws) - pad_w), max(ws) + pad_w
        self._y0, self._y1 = max(0.0, min(hs) - pad_h), max(hs) + pad_h

    # ── geometry ──────────────────────────────────────────────────
    def _plot_rect(self) -> QRectF:
        return QRectF(_MARGIN_L, _MARGIN_T,
                      max(1, self.width() - _MARGIN_L - _MARGIN_R),
                      max(1, self.height() - _MARGIN_T - _MARGIN_B))

    def to_screen(self, w_mm: float, h_mm: float) -> QPointF:
        r = self._plot_rect()
        x = r.left() + (w_mm - self._x0) / (self._x1 - self._x0) * r.width()
        y = r.bottom() - (h_mm - self._y0) / (self._y1 - self._y0) * r.height()
        return QPointF(x, y)

    def point_at(self, pos: QPointF) -> int:
        best, best_d = -1, _HIT
        for p in self.points:
            q = self.to_screen(p.w_mm, p.h_mm)
            d = ((q.x() - pos.x()) ** 2 + (q.y() - pos.y()) ** 2) ** 0.5
            if d <= best_d:
                best, best_d = p.index, d
        return best

    def set_state(self, excluded: set[int],
                  summary: Optional[SizeSummary]) -> None:
        self.excluded = set(excluded)
        self.summary = summary
        self.update()

    # ── events ────────────────────────────────────────────────────
    def mouseMoveEvent(self, ev) -> None:  # noqa: N802 — Qt API
        idx = self.point_at(ev.position())
        if idx != self._hover:
            self._hover = idx
            self.setCursor(Qt.CursorShape.PointingHandCursor if idx >= 0
                           else Qt.CursorShape.ArrowCursor)
            self.update()
            self.hovered.emit(idx)

    def leaveEvent(self, ev) -> None:  # noqa: N802 — Qt API
        if self._hover != -1:
            self._hover = -1
            self.update()
            self.hovered.emit(-1)

    def mousePressEvent(self, ev) -> None:  # noqa: N802 — Qt API
        idx = self.point_at(ev.position())
        if idx < 0:
            return
        if ev.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(idx)
        elif ev.button() == Qt.MouseButton.RightButton:
            self.inspect_requested.emit(idx)

    # ── painting ──────────────────────────────────────────────────
    def paintEvent(self, ev) -> None:  # noqa: N802 — Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self._plot_rect()
        dim = qcolor(COLOR_FONT_DIM)   # an rgba() token: QColor() reads it as black
        p.setPen(QPen(dim, 1))
        p.drawRect(r)
        # ticks
        for lo, hi, horizontal in ((self._x0, self._x1, True),
                                   (self._y0, self._y1, False)):
            step = _nice_step(hi - lo)
            v = (int(lo / step) + 1) * step
            while v < hi:
                if horizontal:
                    q = self.to_screen(v, self._y0)
                    p.drawLine(QPointF(q.x(), r.bottom()),
                               QPointF(q.x(), r.bottom() + 4))
                    p.drawText(QRectF(q.x() - 20, r.bottom() + 5, 40, 14),
                               Qt.AlignmentFlag.AlignHCenter, f"{v:g}")
                else:
                    q = self.to_screen(self._x0, v)
                    p.drawLine(QPointF(r.left() - 4, q.y()),
                               QPointF(r.left(), q.y()))
                    p.drawText(QRectF(0, q.y() - 7, r.left() - 6, 14),
                               Qt.AlignmentFlag.AlignRight, f"{v:g}")
                v += step
        p.drawText(QRectF(r.left(), r.bottom() + 22, r.width(), 16),
                   Qt.AlignmentFlag.AlignHCenter, self.tr("width (mm)"))
        p.save()
        p.translate(10, r.center().y())
        p.rotate(-90)
        p.drawText(QRectF(-60, -8, 120, 16), Qt.AlignmentFlag.AlignHCenter,
                   self.tr("height (mm)"))
        p.restore()
        # reference lines: the matched page size
        prim = QColor(COLOR_PRIMARY)
        if self.summary is not None:
            pen = QPen(prim, 1, Qt.PenStyle.DashLine)
            p.setPen(pen)
            x = self.to_screen(self.summary.w_mm, self._y0).x()
            y = self.to_screen(self._x0, self.summary.h_mm).y()
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        sets = set()
        if self.summary is not None:
            sets = set(self.summary.sets_w) | set(self.summary.sets_h)
        for pt in self.points:
            q = self.to_screen(pt.w_mm, pt.h_mm)
            if pt.index in self.excluded:
                p.setPen(QPen(dim, 1.5))
                p.setBrush(Qt.BrushStyle.NoBrush)
            else:
                p.setPen(QPen(prim, 1))
                p.setBrush(prim)
            p.drawEllipse(q, _R, _R)
            if pt.index in sets:
                p.setPen(QPen(QColor(COLOR_ERROR), 1.5))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(q, _R + 4, _R + 4)
            if pt.index == self._hover:
                p.setPen(QPen(dim, 1))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(q, _R + 7, _R + 7)
        p.end()


class PageSizeInspector(QDialog):
    """Modal: the plot, the resulting size, and the exclude list it edits.

    `thumbnail(index)` returns the page image's encoded bytes (or None).
    `exclude_changed(text)` fires on every click that changes the list."""

    exclude_changed = Signal(str)
    #: Right-click on a point: the dialog closes and the host opens that
    #: page in the debug viewer (the dialog is modal, the viewer is a tab).
    inspect_requested = Signal(int)

    def __init__(self, points: Sequence[PagePoint], exclude_text: str,
                 thumbnail: Callable[[int], Optional[bytes]],
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("Page sizes"))
        self.setModal(True)
        self.points = list(points)
        self.keys = [p.key for p in self.points]
        self.text = exclude_text
        self._thumb = thumbnail
        self._thumbs: dict[int, QPixmap] = {}

        lay = QVBoxLayout(self)
        intro = QLabel(self.tr(
            "One point per exported page. The dashed lines are the page size "
            "of the PDF: the largest width and the largest height of the pages "
            "not excluded; the ringed points set them. Click a point to "
            "exclude the page, or to include it again.") + " " + self.tr(
            "Right-click a point to open the page in the debug view."))
        intro.setWordWrap(True)
        intro.setStyleSheet(f"color: {COLOR_FONT_DIM};")
        lay.addWidget(intro)
        self.plot = PageSizePlot(self.points, self)
        lay.addWidget(self.plot, 1)
        self.lbl_size = QLabel("")
        lay.addWidget(self.lbl_size)
        self.lbl_exclude = QLabel("")
        self.lbl_exclude.setWordWrap(True)
        lay.addWidget(self.lbl_exclude)
        self.lbl_refused = QLabel("")
        self.lbl_refused.setWordWrap(True)
        self.lbl_refused.setStyleSheet(f"color: {COLOR_ERROR};")
        self.lbl_refused.setVisible(False)
        lay.addWidget(self.lbl_refused)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

        # The hover tooltip: label + thumbnail. A QToolTip cannot show an
        # in-memory image, so it is a tool-tip-flagged label of our own.
        self._tip = QLabel(self, Qt.WindowType.ToolTip)
        self._tip.setStyleSheet("padding: 4px;")

        self.plot.clicked.connect(self._on_click)
        self.plot.hovered.connect(self._on_hover)
        self.plot.inspect_requested.connect(self._on_inspect)
        self.resize(640, 520)
        self._refresh()

    # ── state ─────────────────────────────────────────────────────
    def excluded(self) -> set[int]:
        try:
            return resolve_exclude(self.text, self.keys)
        except ExcludeListError:
            return set()

    def _refresh(self) -> None:
        excluded = self.excluded()
        summary = matched_size(self.points, excluded)
        self.plot.set_state(excluded, summary)
        if summary is None:
            self.lbl_size.setText(self.tr("Every page is excluded."))
        else:
            lab = {p.index: p.label for p in self.points}
            self.lbl_size.setText(self.tr(
                "Page size: {w:.0f} × {h:.0f} mm — width set by {by_w}, "
                "height by {by_h}").format(
                    w=summary.w_mm, h=summary.h_mm,
                    by_w=", ".join(lab[i] for i in sorted(summary.sets_w)),
                    by_h=", ".join(lab[i] for i in sorted(summary.sets_h))))
        self.lbl_exclude.setText(self.tr("Exclude: {text}").format(
            text=self.text.strip() or self.tr("(none)")))

    def _on_click(self, index: int) -> None:
        try:
            new = toggle_page(self.text, self.keys, index)
        except ToggleRefused as e:
            self.lbl_refused.setText(self.tr(
                "Page {label} is excluded by “{entry}”. Edit the list to take "
                "it out of that range.").format(
                    label=self.points[index].label, entry=e.entry))
            self.lbl_refused.setVisible(True)
            return
        except ExcludeListError:
            return
        self.lbl_refused.setVisible(False)
        self.text = new
        self._refresh()
        self.exclude_changed.emit(new)

    def _on_inspect(self, index: int) -> None:
        self._tip.hide()
        self.accept()
        self.inspect_requested.emit(index)

    def _pixmap(self, index: int) -> Optional[QPixmap]:
        if index not in self._thumbs:
            pix = None
            try:
                data = self._thumb(index)
                if data:
                    img = QImage.fromData(data)
                    if not img.isNull():
                        pix = QPixmap.fromImage(img.scaled(
                            160, 160, Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation))
            except Exception:
                pix = None
            self._thumbs[index] = pix          # type: ignore[assignment]
        return self._thumbs[index]

    def tooltip_text(self, index: int) -> str:
        pt = self.points[index]
        text = self.tr("{label} — {w:.0f} × {h:.0f} mm").format(
            label=pt.label, w=pt.w_mm, h=pt.h_mm)
        if index in self.excluded():
            text += "\n" + self.tr("Excluded — click to include")
        else:
            text += "\n" + self.tr("Click to exclude")
        text += "\n" + self.tr("Right-click to inspect")
        return text

    def _on_hover(self, index: int) -> None:
        if index < 0:
            self._tip.hide()
            return
        pix = self._pixmap(index)
        # Text under the picture, in one label: a pixmap and a caption.
        text = self.tooltip_text(index)
        if pix is not None:
            canvas = QPixmap(max(pix.width(), 200), pix.height() + 40)
            canvas.fill(self.palette().toolTipBase().color())
            p = QPainter(canvas)
            p.drawPixmap((canvas.width() - pix.width()) // 2, 0, pix)
            p.setPen(self.palette().toolTipText().color())
            p.drawText(QRectF(0, pix.height() + 2, canvas.width(), 38),
                       Qt.AlignmentFlag.AlignHCenter, text)
            p.end()
            self._tip.setPixmap(canvas)
        else:
            self._tip.setText(text)
        self._tip.adjustSize()
        q = self.plot.to_screen(self.points[index].w_mm,
                                self.points[index].h_mm)
        g = self.plot.mapToGlobal(q.toPoint())
        self._tip.move(g.x() + 14, g.y() + 14)
        self._tip.show()
