# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Measuring step for scanned PDFs dropped in the New-project page (#218).

A scanned PDF's page box often comes from a producer default, so the DPI it
implies is meaningless (#217). This dialog sets the **true DPI** of each
file's page images, by one of three methods:

1. **Manual** — type the DPI the book was scanned at;
2. **On-screen line** — draw a line on a known length on a page and type
   that length; ``D = px_native / (mm / 25.4)``, computed in native pixels
   whatever the preview zoom (`line_dpi`). The page shown first is the one
   the automatic estimate would start from (`pdf_dpi.first_qualifying_page`),
   with Previous / Next for a page that is not representative;
3. **Automatic** — the x-height estimate (`pdf_dpi`), with its confidence;
   preselected when the box is suspicious.

It shows the resulting DPI, the page size that DPI implies, and the box value
it replaces. Born-digital PDFs never reach it (their box is real).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import cv2
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QTabWidget,
    QVBoxLayout, QWidget,
)

from aglaia.gui.CalibrationDialogs import _LineMeasureLabel
from aglaia.gui.colors import COLOR_FONT_MUTED
from aglaia.workers import pdf_extract as PE

#: Longest side of the on-screen preview, in screen pixels.
PREVIEW_MAX = 1600

TAB_MANUAL, TAB_LINE, TAB_AUTO = 0, 1, 2

_UNSET = object()


def line_dpi(p0: tuple[float, float], p1: tuple[float, float], mm: float,
             preview_scale: float) -> Optional[float]:
    """True DPI from a line drawn on a preview.

    `p0`, `p1` are in preview pixels; `preview_scale` is preview pixels per
    native pixel, so the length is brought back to the native image before
    dividing by the physical length. ``None`` for a degenerate line."""
    if mm <= 0 or preview_scale <= 0:
        return None
    px = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / preview_scale
    if px < 1.0:
        return None
    return px * 25.4 / mm


class _FileState:
    """What the dialog knows about one PDF."""

    def __init__(self, path: Path, scale: PE.PdfScale):
        self.path = Path(path)
        self.scale = scale
        self.estimate = _UNSET            # pdf_dpi.DpiEstimate | None, lazy
        self.first_page: Optional[int] = None


class PdfDpiDialog(QDialog):
    """Set the true DPI of the page images of one or more scanned PDFs."""

    def __init__(self, pdf_paths, parent: Optional[QWidget] = None, *,
                 scales: Optional[dict] = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Measure the scan resolution"))
        self.setModal(True)
        self.resize(760, 760)
        scales = scales or {}
        self._files: list[_FileState] = []
        for p in pdf_paths:
            sc = scales.get(str(p)) or PE.analyse_pdf(p)
            if sc.scanned:
                self._files.append(_FileState(Path(p), sc))
        self._cur = 0
        # path → dpi chosen for that file (when not "same for all").
        self._chosen: dict[str, Optional[float]] = {}
        self._line_page = 0
        self._preview_scale = 1.0
        self._results: dict[str, Optional[float]] = {}

        v = QVBoxLayout(self)
        intro = QLabel(self.tr(
            "The page size stored in a scanned PDF is often a placeholder, "
            "so the resolution it implies can be far off. Set the resolution "
            "the book was scanned at."))
        intro.setWordWrap(True)
        v.addWidget(intro)

        # File picker (several PDFs).
        self._file_combo = QComboBox()
        for f in self._files:
            self._file_combo.addItem(f.path.name)
        self._same_chk = QCheckBox(self.tr("Same resolution for all files"))
        self._same_chk.setChecked(True)
        if len(self._files) > 1:
            row = QHBoxLayout()
            row.addWidget(QLabel(self.tr("File")))
            row.addWidget(self._file_combo, 1)
            row.addWidget(self._same_chk)
            v.addLayout(row)
        self._file_combo.currentIndexChanged.connect(self._on_file_changed)

        self._box_lbl = QLabel()
        self._box_lbl.setWordWrap(True)
        self._box_lbl.setStyleSheet(f"color: {COLOR_FONT_MUTED};")
        v.addWidget(self._box_lbl)

        self._tabs = QTabWidget()
        self._tabs.addTab(self._build_manual(), self.tr("Manual"))
        self._tabs.addTab(self._build_line(), self.tr("On-screen line"))
        self._tabs.addTab(self._build_auto(), self.tr("Automatic"))
        self._tabs.currentChanged.connect(self._on_tab_changed)
        v.addWidget(self._tabs, 1)

        self._result_lbl = QLabel()
        self._result_lbl.setWordWrap(True)
        self._result_lbl.setTextFormat(Qt.TextFormat.RichText)
        v.addWidget(self._result_lbl)

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel)
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        v.addWidget(self._buttons)

        if self._files:
            self._load_file(0)

    # ── tabs ─────────────────────────────────────────────────────────
    def _build_manual(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(QLabel(self.tr("Resolution the book was scanned at")))
        self._manual_spin = QDoubleSpinBox()
        self._manual_spin.setRange(30.0, 4800.0)
        self._manual_spin.setDecimals(0)
        self._manual_spin.setSingleStep(50.0)
        self._manual_spin.setSuffix(" dpi")
        self._manual_spin.valueChanged.connect(lambda _v: self._refresh_result())
        v.addWidget(self._manual_spin)
        v.addStretch(1)
        return w

    def _build_line(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        hint = QLabel(self.tr(
            "Click two points on a length you know — a ruler in the scan, a "
            "printed rule, the width of the text block — then type that length."))
        hint.setWordWrap(True)
        v.addWidget(hint)
        nav = QHBoxLayout()
        self._prev_btn = QPushButton(self.tr("Previous"))
        self._next_btn = QPushButton(self.tr("Next"))
        self._page_lbl = QLabel()
        self._prev_btn.clicked.connect(lambda: self._step_page(-1))
        self._next_btn.clicked.connect(lambda: self._step_page(+1))
        nav.addWidget(self._prev_btn)
        nav.addWidget(self._page_lbl, 1, Qt.AlignmentFlag.AlignCenter)
        nav.addWidget(self._next_btn)
        v.addLayout(nav)
        self._line = _LineMeasureLabel()
        self._line.on_change = lambda _pts: self._refresh_result()
        v.addWidget(self._line, 1)
        row = QHBoxLayout()
        row.addWidget(QLabel(self.tr("Length of the line")))
        self._mm_spin = QDoubleSpinBox()
        self._mm_spin.setRange(0.0, 2000.0)
        self._mm_spin.setDecimals(1)
        self._mm_spin.setSuffix(" mm")
        self._mm_spin.valueChanged.connect(lambda _v: self._refresh_result())
        row.addWidget(self._mm_spin)
        row.addStretch(1)
        v.addLayout(row)
        self._line_ready = False
        return w

    def _build_auto(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        self._auto_lbl = QLabel()
        self._auto_lbl.setWordWrap(True)
        self._auto_lbl.setTextFormat(Qt.TextFormat.RichText)
        v.addWidget(self._auto_lbl)
        note = QLabel(self.tr(
            "Read from the height of the body text, assuming 11 pt type. "
            "A rough estimate, within about 20 %."))
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {COLOR_FONT_MUTED};")
        v.addWidget(note)
        v.addStretch(1)
        return w

    # ── file switching ───────────────────────────────────────────────
    def _state(self) -> _FileState:
        return self._files[self._cur]

    def _on_file_changed(self, idx: int) -> None:
        if idx < 0 or idx == self._cur:
            return
        self._chosen[str(self._state().path)] = self.current_dpi()
        self._load_file(idx)

    def _load_file(self, idx: int) -> None:
        self._cur = idx
        st = self._state()
        n = float(st.scale.native_box_dpi)
        w, h = st.scale.page_cm(None)
        text = self.tr("The page size in the file implies {dpi:.0f} dpi "
                       "(a {w:.1f} × {h:.1f} cm page).").format(dpi=n, w=w, h=h)
        if st.scale.suspicious:
            text += " " + self.tr("That looks like a placeholder.")
        self._box_lbl.setText(text)
        prev = self._chosen.get(str(st.path))
        self._manual_spin.blockSignals(True)
        self._manual_spin.setValue(prev if prev else n)
        self._manual_spin.blockSignals(False)
        self._line_ready = False
        self._line.set_frame(None)
        target = TAB_AUTO if st.scale.suspicious else TAB_MANUAL
        if self._tabs.currentIndex() == target:
            self._on_tab_changed(target)
        else:
            self._tabs.setCurrentIndex(target)
        self._refresh_result()

    def _on_tab_changed(self, idx: int) -> None:
        if idx == TAB_AUTO:
            self._ensure_estimate()
        elif idx == TAB_LINE and not self._line_ready:
            st = self._state()
            if st.first_page is None:
                st.first_page = self._busy(self._first_page, st)
            self._show_line_page(st.first_page)
            self._line_ready = True
        self._refresh_result()

    # ── automatic ────────────────────────────────────────────────────
    def _ensure_estimate(self) -> None:
        st = self._state()
        if st.estimate is _UNSET:
            st.estimate = self._busy(PE.estimate_pdf_dpi, st.path, st.scale)
        est = st.estimate
        if est is None:
            self._auto_lbl.setText(self.tr(
                "No body text found on the pages examined. Use another method."))
        else:
            self._auto_lbl.setText(self.tr(
                "Estimated <b>{dpi:.0f} dpi</b> (confidence {c:.0f} %), from "
                "{n} page(s).").format(dpi=est.dpi, c=est.confidence * 100,
                                        n=len(est.per_page)))

    # ── on-screen line ───────────────────────────────────────────────
    @staticmethod
    def _first_page(st: _FileState) -> int:
        from aglaia.workers.pdf_dpi import first_qualifying_page
        doc = PE.open_pdf(st.path)
        try:
            return first_qualifying_page(
                len(doc), lambda i: PE.render_native(
                    doc, i, fallback_box_dpi=st.scale.native_box_dpi)[0])
        finally:
            doc.close()

    def _step_page(self, delta: int) -> None:
        n = self._state().scale.n_pages
        self._show_line_page(max(0, min(n - 1, self._line_page + delta)))

    def _show_line_page(self, index: int, max_side: int = PREVIEW_MAX) -> None:
        """Show page `index` on the line tool. The preview renders at most
        `max_side` px on its longest side; `_preview_scale` (preview px per
        native px) brings a drawn line back to native pixels."""
        st = self._state()
        doc = PE.open_pdf(st.path)
        try:
            index = max(0, min(len(doc) - 1, int(index)))
            native = PE.page_native_dpi(doc, index) or float(st.scale.native_box_dpi)
            page = doc[index]
            try:
                pw, ph = page.get_size()
            finally:
                page.close()
            box_dpi = min(native, max_side / (max(pw, ph) / 72.0))
            rgb = PE.render_page(doc, index, box_dpi)
        finally:
            doc.close()
        self._line_page = index
        self._preview_scale = box_dpi / native
        self._line.set_frame(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        self._page_lbl.setText(self.tr("Page {i} of {n}").format(
            i=index + 1, n=st.scale.n_pages))
        self._prev_btn.setEnabled(index > 0)
        self._next_btn.setEnabled(index < st.scale.n_pages - 1)
        self._refresh_result()

    def _line_value(self) -> Optional[float]:
        pts = self._line.points()
        if len(pts) != 2:
            return None
        return line_dpi(pts[0], pts[1], float(self._mm_spin.value()),
                        self._preview_scale)

    # ── result ───────────────────────────────────────────────────────
    def current_dpi(self) -> Optional[float]:
        """DPI the active method gives for the current file, or None."""
        if not self._files:
            return None
        tab = self._tabs.currentIndex()
        if tab == TAB_MANUAL:
            return float(self._manual_spin.value())
        if tab == TAB_LINE:
            return self._line_value()
        est = self._state().estimate
        return None if est is _UNSET or est is None else float(est.dpi)

    def _refresh_result(self) -> None:
        if not self._files:
            return
        dpi = self.current_dpi()
        ok = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok.setEnabled(dpi is not None)
        st = self._state()
        if dpi is None:
            self._result_lbl.setText(self.tr("No resolution yet."))
            return
        w, h = st.scale.page_cm(dpi)
        self._result_lbl.setText(self.tr(
            "Result: <b>{dpi:.0f} dpi</b>, a <b>{w:.1f} × {h:.1f} cm</b> page "
            "(replaces {box:.0f} dpi from the page size in the file).").format(
            dpi=dpi, w=w, h=h, box=float(st.scale.native_box_dpi)))

    def results(self) -> dict[str, Optional[float]]:
        """str(path) → true DPI. With "same for all" every file gets the
        current value; otherwise a file never looked at maps to None (decided
        at import: estimated if its box is suspicious, else the box)."""
        return dict(self._results)

    def accept(self) -> None:
        dpi = self.current_dpi()
        if dpi is None:
            return
        if self._same_chk.isChecked() or len(self._files) <= 1:
            self._results = {str(f.path): dpi for f in self._files}
        else:
            self._chosen[str(self._state().path)] = dpi
            self._results = {str(f.path): self._chosen.get(str(f.path))
                             for f in self._files}
        super().accept()

    def scanned_files(self) -> list[Path]:
        return [f.path for f in self._files]

    @staticmethod
    def _busy(fn, *args):
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            return fn(*args)
        finally:
            QApplication.restoreOverrideCursor()
