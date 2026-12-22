# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Draggable 4-corner canvas used by the DPI calibration dialog's
"Trace manually" step (`aglaia/gui/CalibrationDialogs.py`).

The corner overlay is fully draggable: hover near a handle → cursor
turns into a size-all glyph, hold + move to reposition. Clicks outside
the existing handles seed new corners until 4 exist; thereafter only
drags work, so the user can't accidentally add a fifth.

(The tab that used to live here, `DpiCalibrationTab`, was replaced by
`DpiCalibrationDialog` and removed.)
"""

from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy


class _PickLabel(QLabel):
    """Scanned-frame canvas. Once 4 corners exist (auto-detect or manual
    click), they are draggable: hover near a handle, hold primary
    button, move. Clicks outside any handle add a corner until 4 exist."""

    HANDLE_R = 9

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self._base_pixmap: Optional[QPixmap] = None
        self._img_clicks: list[tuple[float, float]] = []
        self._image_size: tuple[int, int] = (0, 0)
        self._scale: float = 1.0
        self._offset: tuple[float, float] = (0.0, 0.0)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Expanding)
        self._drag_idx: Optional[int] = None
        self._on_change: Optional[Callable[[list[tuple[float, float]]], None]] = None

    def set_image(self, pix: QPixmap, image_size: tuple[int, int]) -> None:
        self._base_pixmap = pix
        self._image_size = image_size
        self._img_clicks = []
        self._drag_idx = None
        self.update()
        self._emit_change()

    def set_corners(self, corners) -> None:
        self._img_clicks = [(float(x), float(y)) for x, y in corners]
        self._drag_idx = None
        self.update()
        self._emit_change()

    def clear_clicks(self) -> None:
        self._img_clicks = []
        self._drag_idx = None
        self.update()
        self._emit_change()

    def corners(self) -> list[tuple[float, float]]:
        return list(self._img_clicks)

    def _emit_change(self) -> None:
        if self._on_change is not None:
            self._on_change(list(self._img_clicks))

    def _widget_to_image(self, wx: float, wy: float
                         ) -> Optional[tuple[float, float]]:
        ox, oy = self._offset
        if self._scale <= 0:
            return None
        ix = (wx - ox) / self._scale
        iy = (wy - oy) / self._scale
        iw, ih = self._image_size
        if 0 <= ix < iw and 0 <= iy < ih:
            return ix, iy
        return None

    def _hit_handle(self, wx: float, wy: float) -> Optional[int]:
        ox, oy = self._offset
        r2 = self.HANDLE_R * self.HANDLE_R * 2.25
        for i, (ix, iy) in enumerate(self._img_clicks):
            cx = ix * self._scale + ox
            cy = iy * self._scale + oy
            if (cx - wx) ** 2 + (cy - wy) ** 2 <= r2:
                return i
        return None

    def mousePressEvent(self, ev):  # noqa: N802
        if self._base_pixmap is None:
            return
        wx, wy = ev.position().x(), ev.position().y()
        idx = self._hit_handle(wx, wy)
        if idx is not None:
            self._drag_idx = idx
            return
        if len(self._img_clicks) >= 4:
            return
        ip = self._widget_to_image(wx, wy)
        if ip is None:
            return
        self._img_clicks.append(ip)
        self.update()
        self._emit_change()

    def mouseMoveEvent(self, ev):  # noqa: N802
        wx, wy = ev.position().x(), ev.position().y()
        if self._drag_idx is None:
            if self._hit_handle(wx, wy) is not None:
                self.setCursor(Qt.CursorShape.SizeAllCursor)
            else:
                self.unsetCursor()
            return
        ip = self._widget_to_image(wx, wy)
        if ip is None:
            ox, oy = self._offset
            iw, ih = self._image_size
            cx = max(ox, min(self.width() - ox, wx))
            cy = max(oy, min(self.height() - oy, wy))
            ip = ((cx - ox) / self._scale, (cy - oy) / self._scale)
            ip = (max(0.0, min(iw - 1.0, ip[0])),
                  max(0.0, min(ih - 1.0, ip[1])))
        self._img_clicks[self._drag_idx] = ip
        self.update()

    def mouseReleaseEvent(self, _ev):  # noqa: N802
        if self._drag_idx is not None:
            self._drag_idx = None
            self._emit_change()

    def paintEvent(self, ev):  # noqa: N802
        # Paint DIRECTLY onto the widget — never build a pixmap and call
        # setPixmap(). A QLabel carrying a pixmap reports minimumSizeHint =
        # pixmap size, so with an Expanding policy the layout grows the widget
        # → resize → bigger canvas → bigger hint → runaway width + a frozen UI
        # and unbounded QPixmap allocations (GUI RAM blow-up). Painting in
        # paintEvent (like the sibling _LivePreviewLabel/_LineMeasureLabel)
        # keeps the size hint independent of content.
        if self._base_pixmap is None:
            super().paintEvent(ev)
            return
        w = self.width() or self._base_pixmap.width()
        h = self.height() or self._base_pixmap.height()
        iw, ih = self._image_size
        self._scale = min(w / iw, h / ih) if iw and ih else 1.0
        disp_w = iw * self._scale
        disp_h = ih * self._scale
        self._offset = ((w - disp_w) / 2.0, (h - disp_h) / 2.0)

        scaled = self._base_pixmap.scaled(
            int(disp_w), int(disp_h),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(0, 0, 0))
        ox, oy = self._offset
        p.drawPixmap(int(ox), int(oy), scaled)

        def proj(ix, iy):
            return (ix * self._scale + ox, iy * self._scale + oy)
        projected = [proj(ix, iy) for ix, iy in self._img_clicks]

        if len(projected) >= 2:
            pen = QPen(QColor(255, 64, 64))
            pen.setWidth(2)
            p.setPen(pen)
            for i in range(len(projected)):
                j = (i + 1) % len(projected)
                if j == 0 and len(projected) < 4:
                    continue
                x0, y0 = projected[i]
                x1, y1 = projected[j]
                p.drawLine(int(x0), int(y0), int(x1), int(y1))

        for i, (cx, cy) in enumerate(projected):
            p.setPen(QPen(QColor(255, 255, 255), 2))
            p.setBrush(QColor(255, 64, 64))
            p.drawEllipse(QPoint(int(cx), int(cy)),
                          self.HANDLE_R, self.HANDLE_R)
            p.setPen(QPen(QColor(255, 255, 255)))
            p.drawText(int(cx) + self.HANDLE_R + 4,
                       int(cy) - self.HANDLE_R - 2, str(i + 1))
        p.end()

