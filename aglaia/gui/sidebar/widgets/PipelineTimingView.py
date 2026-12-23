# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Pipeline step list with optional live timing, and in-place editing.

One card per step. A click opens it on the step's main options with a "Set"
button: `options_set` asks the window to change this project's pipeline.

Left side: index + name (middle-ellipsis at half width when the row gets narrow). Right side: p5 · median · p95 in
milliseconds, separated by a centered dot, painted in a colour keyed
off the step's share of the total pipeline time. Until the first
timing sample arrives the timing column stays empty — the step list
itself is fully usable as a static index.

Public API:
  * ``set_steps(names, steps)`` — one card per step, in pipeline order.
    ``names`` are the chain's instance names (``04_pages_2ppf``), ``steps``
    the entries of the pipeline file.
  * ``record(name, elapsed_ms, success=True)`` — slot for
    ``ProcessMonitor.timing_signal``. Successful samples grow the
    rolling ``deque(maxlen=300)`` per step.
  * ``clear()`` — wipe samples (call when pipeline YAML swaps). Step
    rows remain so the list view stays consistent.
"""

from __future__ import annotations

import re
import statistics
from collections import deque
from functools import partial
from typing import Iterable, Optional

from PySide6.QtCore import Qt, QTimer, Signal, Slot
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from aglaia.processors import registry
from aglaia.gui.option_fields import (
    main_fields,
    main_values,
    option_editor,
    value_text,
)
from aglaia.gui.step_defaults import differences
from aglaia.gui.step_names import (
    block_description, step_title, stored_step_title,
)
from aglaia.gui.theme import icon
from aglaia.gui.colors import (
    COLOR_BG_OVERLAY_SOFT,
    COLOR_FONT_DIM,
    COLOR_FONT_DISABLED,
    COLOR_FONT_MUTED,
    COLOR_FONT_PRIMARY,
    COLOR_FONT_TIMING_NAME,
    COLOR_OUTLINE,
    COLOR_OUTLINE_SUBTLE,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_WARNING,
    COLOR_TIMING_FAST,
    COLOR_TIMING_MID,
    COLOR_TIMING_SLOW,
    COLOR_TIMING_STOP_CHARTREUSE,
    COLOR_TIMING_STOP_CRIMSON,
    COLOR_TIMING_STOP_DARK_ORANGE,
    COLOR_TIMING_STOP_DARK_RED,
    COLOR_TIMING_STOP_GREEN,
    COLOR_TIMING_STOP_RED,
)


_DEQUE_MAX = 300

# Ten-stop scale, 0–10 % → 90–100 % of total pipeline time.
_SCALE = [
    COLOR_TIMING_STOP_GREEN,
    COLOR_TIMING_FAST,
    COLOR_TIMING_STOP_CHARTREUSE,
    COLOR_TIMING_MID,
    COLOR_SECONDARY,
    COLOR_TIMING_SLOW,
    COLOR_TIMING_STOP_DARK_ORANGE,
    COLOR_TIMING_STOP_RED,
    COLOR_TIMING_STOP_CRIMSON,
    COLOR_TIMING_STOP_DARK_RED,
]

_IDLE_TIMING_COLOR = COLOR_FONT_DISABLED


#: A page under this resolution loses thin strokes in black and white.
_COARSE_DPI = 200


def _bw_resolution_step(steps: list[dict]) -> Optional[int]:
    """The index of the step that sets the resolution of the black and white
    step: the last "Set resolution" before it."""
    found = None
    for i, step in enumerate(steps):
        proc = step.get("processor")
        if proc == "DPIfixer":
            found = i
        elif (proc == "Binarizer"
              and (step.get("options") or {}).get("method") != "gray"):
            return found
    return None


def _colour_for_share(share: float) -> str:
    if share <= 0.0:
        return _SCALE[0]
    bucket = min(int(share * 10), 9)
    return _SCALE[bucket]


# Total row stays neutral — its number is the SUM of every step, so a
# share/wall-time-based colour always reads "slow" and adds no signal.
# Keep the per-step scale for the rows that actually compete for time.


class _StepRow(QFrame):
    """One card: ``NN  step name`` on the left, ``p5 · median · p95`` on the
    right, the main options below, as text or (open) as fields."""

    options_set = Signal(str, dict, bool)   # instance name, changes, redo pages
    edit_all = Signal(str)                  # instance name

    def __init__(self, index: int, name: str,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("PipelineStepRow")
        self._paint_frame(modified=False)
        self._name = name                       # the instance, as timed
        # What the row shows, until `set_step`: "03_pages_2ppf" → "Find pages".
        self._title = re.sub(r"^\d+ ", "", stored_step_title(name))
        self._step: dict = {}
        self._default: Optional[dict] = None    # the step of the saved pipeline
        self._changes: dict = {}
        self._reset: set = set()                # the changes "Reset" made
        self._form: Optional[QWidget] = None

        v = QVBoxLayout(self)
        v.setContentsMargins(10, 6, 10, 6)
        v.setSpacing(2)
        h = QHBoxLayout()
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(8)
        v.addLayout(h)

        self._num = QLabel(f"{index:02d}")
        self._num.setStyleSheet(
            f"color: {COLOR_FONT_DIM}; font-size: 11px;"
        )
        self._num.setFixedWidth(22)
        h.addWidget(self._num)

        self._name_lbl = QLabel(self._title)
        self._name_lbl.setStyleSheet(
            f"color: {COLOR_FONT_TIMING_NAME}; font-weight: 600;"
        )
        self._name_lbl.setSizePolicy(QSizePolicy.Policy.Expanding,
                                       QSizePolicy.Policy.Preferred)
        self._name_lbl.setMinimumWidth(0)
        # Middle-ellipsis at half row width handled in resizeEvent.
        h.addWidget(self._name_lbl, 1)

        self._timing_lbl = QLabel("")
        self._timing_lbl.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self._timing_lbl.setStyleSheet("font-size: 11px;")
        self._timing_lbl.setTextFormat(Qt.TextFormat.RichText)
        h.addWidget(self._timing_lbl)

        # Opens the card; a click anywhere on the closed card does it too.
        self._toggle = QToolButton()
        self._toggle.setAutoRaise(True)
        self._toggle.setStyleSheet(
            "QToolButton { border: none; background: transparent; padding: 0; }")
        self._toggle.clicked.connect(lambda: self.set_open(self._form is None))
        self._toggle.setVisible(False)
        h.addWidget(self._toggle)

        self._mod_lbl = QLabel("")
        self._mod_lbl.setWordWrap(True)
        self._mod_lbl.setStyleSheet(
            f"color: {COLOR_PRIMARY}; font-size: 11px; font-weight: 600;")
        self._mod_lbl.setSizePolicy(QSizePolicy.Policy.Ignored,
                                    QSizePolicy.Policy.Minimum)
        self._mod_lbl.setVisible(False)
        v.addWidget(self._mod_lbl)

        self._desc_lbl = QLabel("")
        self._desc_lbl.setStyleSheet(
            f"color: {COLOR_FONT_DIM}; font-size: 11px;")
        self._desc_lbl.setWordWrap(True)
        # Ignored horizontal policy: don't let the (single-line) sizeHint
        # widen the row — take the row's width and wrap to it, never
        # overflow the panel to the right.
        self._desc_lbl.setSizePolicy(QSizePolicy.Policy.Ignored,
                                     QSizePolicy.Policy.Minimum)
        self._desc_lbl.setMinimumWidth(0)
        self._desc_lbl.setVisible(False)
        v.addWidget(self._desc_lbl)

        self._feeds_bw = False
        self._dpi_lbl = QLabel(self.tr(
            "Lowest dpi under {dpi}: in black and white, the letters of a small "
            "image become coarse. 300 is the usual value.").format(dpi=_COARSE_DPI))
        self._dpi_lbl.setWordWrap(True)
        self._dpi_lbl.setStyleSheet(f"color: {COLOR_WARNING}; font-size: 11px;")
        self._dpi_lbl.setSizePolicy(QSizePolicy.Policy.Ignored,
                                    QSizePolicy.Policy.Minimum)
        self._dpi_lbl.setVisible(False)
        v.addWidget(self._dpi_lbl)

    def _paint_frame(self, *, modified: bool) -> None:
        edge = (f"  border-left: 3px solid {COLOR_PRIMARY};" if modified else "")
        self.setStyleSheet(
            f"QFrame#PipelineStepRow {{"
            f"  background: {COLOR_BG_OVERLAY_SOFT};"
            f"  border: 1px solid {COLOR_OUTLINE_SUBTLE};{edge}"
            f"  border-radius: 6px;"
            f"}}"
        )

    def set_step(self, step: dict, feeds_bw: bool = False,
                 default: Optional[dict] = None) -> None:
        """Show this entry of the pipeline file. Edits not yet set are lost.
        `feeds_bw`: this step sets the resolution of the black and white step.
        `default`: the same step in the saved pipeline."""
        self._step = step
        self._feeds_bw = feeds_bw
        self._default = default
        self._show_modified()
        self._title = step_title(step)
        self._name_lbl.setText(self._title)
        self._name_lbl.setToolTip("\n".join(
            x for x in (block_description(step.get("processor")),
                        str(step.get("processor") or "")) if x))
        self._desc_lbl.setText(" · ".join(
            f"{label} {value}" for label, value in main_values(step)))
        editable = bool(main_fields(step))
        self._toggle.setVisible(editable)
        self.setCursor(Qt.CursorShape.PointingHandCursor if editable
                       else Qt.CursorShape.ArrowCursor)
        was_open = self._form is not None
        self.set_open(False)
        self.set_open(was_open and editable)

    def _show_modified(self) -> None:
        diff = differences(self._step, self._default)
        labels = {k: label for k, label, _s in main_fields(self._step)}
        names = [labels.get(k, k) for k in diff]
        if len(names) > 3:
            names[3:] = ["…"]
        self._mod_lbl.setText(self.tr("Modified: {names}").format(
            names=", ".join(names)))
        self._mod_lbl.setToolTip("\n".join(
            self.tr("{name}: {value} (saved pipeline: {saved})").format(
                name=labels.get(k, k), value=value_text(new), saved=value_text(old))
            for k, (new, old) in diff.items()))
        self._mod_lbl.setVisible(bool(diff))
        self._paint_frame(modified=bool(diff))

    def set_open(self, on: bool) -> None:
        if self._form is not None:
            self._form.hide()
            self._form.deleteLater()
            self._form = None
        self._changes = {}
        self._reset = set()
        if on:
            self._form = self._build_form()
            self.layout().addWidget(self._form)
        self._desc_lbl.setVisible(not on and bool(self._desc_lbl.text()))
        self._sync_dpi_warning()
        self._toggle.setIcon(icon("chevron-up" if on else "chevron-down",
                                  color=COLOR_FONT_MUTED, size=14))
        self._toggle.setToolTip(self.tr("Close") if on
                                else self.tr("Change the main parameters"))

    def _build_form(self) -> QWidget:
        form = QWidget()
        form.setObjectName("StepForm")
        form.setStyleSheet("QWidget#StepForm, QWidget#StepForm > QWidget#StepCell"
                           " { background: transparent; }")
        form.setCursor(Qt.CursorShape.ArrowCursor)
        v = QVBoxLayout(form)
        v.setContentsMargins(0, 6, 0, 2)
        v.setSpacing(6)
        options = {**(self._step.get("options") or {}), **self._changes}
        self._cells: list[tuple] = []
        for key, label, spec in main_fields(self._step):
            cell = QWidget()
            cell.setObjectName("StepCell")
            h = QHBoxLayout(cell)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(8)
            lbl = QLabel(label)
            lbl.setWordWrap(True)
            lbl.setStyleSheet("font-size: 12px;")
            editor = option_editor(spec, options.get(key),
                                   partial(self._on_edited, key))
            cell.setToolTip(spec.help or "")
            lbl.setBuddy(editor)
            editor.setAccessibleName(label)
            h.addWidget(lbl, 1)
            h.addWidget(editor, 0 if spec.kind == "bool" else 1)
            v.addWidget(cell)
            self._cells.append((cell, spec, key, lbl))

        self._redo = QCheckBox(self.tr("Redo the existing pages"))
        self._redo.setToolTip(self.tr(
            "Off: only the next pages use the new values. On: all pages of "
            "this project are processed again."))
        v.addWidget(self._redo)
        row = QHBoxLayout()
        row.setSpacing(6)
        more = QPushButton(self.tr("All parameters…"))
        more.setObjectName("LinkButton")
        more.setFlat(True)
        more.setCursor(Qt.CursorShape.PointingHandCursor)
        more.setStyleSheet(
            f"QPushButton {{ color: {COLOR_PRIMARY}; background: transparent;"
            "  border: none; padding: 4px 0; text-align: left; }")
        more.clicked.connect(lambda: self.edit_all.emit(self._name))
        row.addWidget(more)
        row.addStretch(1)
        self._reset_btn = QPushButton(self.tr("Reset"))
        self._reset_btn.setToolTip(self.tr(
            "Put back all the values of the saved pipeline, also those of the "
            "parameters not shown here. \"Set\" then applies them."))
        self._reset_btn.clicked.connect(self._on_reset)
        row.addWidget(self._reset_btn)
        self._set_btn = QPushButton(self.tr("Set"))
        self._set_btn.setToolTip(self.tr(
            "Change the pipeline of this project only. The saved pipeline "
            "file does not change."))
        self._set_btn.clicked.connect(self._on_set)
        row.addWidget(self._set_btn)
        v.addLayout(row)
        self._sync_form()
        return form

    def _on_edited(self, key: str, value) -> None:
        self._changes[key] = value
        self._reset.discard(key)
        self._sync_form()
        self._sync_dpi_warning()

    def _sync_dpi_warning(self) -> None:
        low = False
        if self._feeds_bw:
            spec = registry.option_specs()["DPIfixer"]["min_dpi"]
            value = {**(self._step.get("options") or {}),
                     **self._changes}.get("min_dpi")
            low = (spec.default if value is None else value) < _COARSE_DPI
        self._dpi_lbl.setVisible(low)

    def _sync_form(self) -> None:
        """Show the fields that apply to the values as edited."""
        specs = {k: s for k, _l, s in main_fields(self._step)}
        options = {**(self._step.get("options") or {}), **self._changes}
        diff = differences({**self._step, "options": options}, self._default)
        for cell, spec, key, lbl in self._cells:
            cell.setVisible(spec.visible(options, specs))
            lbl.setStyleSheet("font-size: 12px;" + (
                f" color: {COLOR_PRIMARY}; font-weight: 600;" if key in diff else ""))
        self._reset_btn.setVisible(bool(diff))
        self._set_btn.setEnabled(bool(self._real_changes()))

    def _real_changes(self) -> dict:
        """The edits that differ from the pipeline: of visible fields only,
        and every value "Reset" put back."""
        specs = registry.option_specs().get(
            str(self._step.get("processor") or ""), {})
        old = self._step.get("options") or {}
        new = {**old, **self._changes}
        return {k: v for k, v in self._changes.items()
                if v != old.get(k, specs[k].default)
                and (k in self._reset or specs[k].visible(new, specs))}

    def _on_reset(self) -> None:
        """Show the saved values in the fields. "Set" applies them."""
        now = {**(self._step.get("options") or {}), **self._changes}
        back = {k: old for k, (_new, old) in differences(
            {**self._step, "options": now}, self._default).items()}
        redo = self._redo.isChecked()
        self._changes = {**self._changes, **back}
        self._reset |= set(back)
        self._form.hide()
        self._form.deleteLater()
        self._form = self._build_form()
        self._redo.setChecked(redo)
        self.layout().addWidget(self._form)
        self._sync_dpi_warning()

    def _on_set(self) -> None:
        changes = self._real_changes()
        if changes:
            self.options_set.emit(self._name, changes, self._redo.isChecked())

    def mousePressEvent(self, ev) -> None:  # noqa: N802 — Qt API
        inside_form = (self._form is not None
                       and ev.position().y() >= self._form.y())
        if (ev.button() == Qt.MouseButton.LeftButton and not inside_form
                and self._toggle.isVisibleTo(self)):
            self.set_open(self._form is None)
        super().mousePressEvent(ev)

    def set_index(self, index: int) -> None:
        self._num.setText(f"{index:02d}")

    def set_total_marker(self) -> None:
        """Style the TOTAL pseudo-row: drop the index number, use a Σ
        symbol instead, and bold the step name so it reads as a header."""
        self._num.setText("Σ")
        self._num.setStyleSheet(
            f"color: {COLOR_FONT_MUTED}; font-size: 12px;"
            f"font-weight: 700;"
        )
        self._name_lbl.setStyleSheet(
            f"color: {COLOR_FONT_PRIMARY}; font-weight: 700;"
        )
        # A header over the cards, not one of them: no box, a line below.
        self.setStyleSheet(
            f"QFrame#PipelineStepRow {{ background: transparent; border: none;"
            f" border-bottom: 2px solid {COLOR_OUTLINE}; border-radius: 0; }}")
        self.layout().setContentsMargins(10, 4, 10, 8)

    def step_name(self) -> str:
        return self._name

    def clear_timing(self) -> None:
        self._timing_lbl.setText("")

    def update_timing(self, p5: Optional[float], median: Optional[float],
                      p95: Optional[float], share: float,
                      *, colour_override: Optional[str] = None) -> None:
        if median is None:
            self._timing_lbl.setText("")
            return
        colour = colour_override or _colour_for_share(share)
        p5_s = f"{p5:.0f}" if p5 is not None else "—"
        med_s = f"{median:.0f}"
        p95_s = f"{p95:.0f}" if p95 is not None else "—"
        # Centered dot separator; the median takes the share-keyed
        # colour, the surrounding stats stay dim so the eye lands on
        # the central number.
        self._timing_lbl.setText(
            f"<span style='color:{_IDLE_TIMING_COLOR}'>{p5_s}</span>"
            f"<span style='color:{_IDLE_TIMING_COLOR}'> · </span>"
            f"<span style='color:{colour}; font-weight:700'>{med_s}</span>"
            f"<span style='color:{_IDLE_TIMING_COLOR}'> · {p95_s} ms</span>"
        )

    def resizeEvent(self, ev) -> None:  # noqa: N802 — Qt API
        super().resizeEvent(ev)
        # Middle-ellipsis at half the row width so the timing column
        # always has room. Skip when the row is wide enough to host
        # the full name.
        fm = QFontMetrics(self._name_lbl.font())
        full = fm.horizontalAdvance(self._title)
        budget = max(40, self._name_lbl.width())
        half_budget = max(40, self.width() // 2)
        if full <= budget:
            self._name_lbl.setText(self._title)
        else:
            self._name_lbl.setText(
                fm.elidedText(self._title, Qt.TextElideMode.ElideMiddle,
                               min(budget, half_budget))
            )


class PipelineTimingView(QWidget):
    """Vertical list of step rows. Rows are static cards; the timing
    column on each row updates live as samples arrive."""

    options_set = Signal(str, dict, bool)   # instance name, changes, redo pages
    edit_all = Signal(str)                  # instance name

    _REPAINT_INTERVAL_MS = 150

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(4)

        self._samples: dict[str, deque[float]] = {}
        self._rows: dict[str, _StepRow] = {}
        self._order: list[str] = []

        # Aggregate "TOTAL" row pinned above the step list. Shows p5 /
        # median / p95 over the sum-of-per-step pNs — approximate (a
        # true per-run sum would need run-id grouping the chain
        # doesn't currently emit) but useful for spotting whether the
        # whole pipeline regressed.
        self._total_row = _StepRow(0, "", self)
        self._total_row.set_step({"name": self.tr("Total pipeline")})
        self._total_row.set_total_marker()
        self._layout.addWidget(self._total_row)
        self._total_row.setVisible(False)

        self._locked = False
        self._lock_lbl = QLabel(self.tr(
            "The pipeline editor is open. Close it to change the steps here."))
        self._lock_lbl.setWordWrap(True)
        self._lock_lbl.setStyleSheet(
            f"color: {COLOR_PRIMARY}; font-size: 12px; padding: 4px 2px;")
        self._lock_lbl.setVisible(False)
        self._layout.insertWidget(0, self._lock_lbl)

        self._empty = QLabel(
            self.tr("No pipeline loaded — open one via Edit pipeline…")
        )
        self._empty.setStyleSheet(f"color: {COLOR_FONT_DIM};")
        self._empty.setWordWrap(True)
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._layout.addWidget(self._empty)

        self._dirty = False
        self._timer = QTimer(self)
        self._timer.setInterval(self._REPAINT_INTERVAL_MS)
        self._timer.timeout.connect(self._flush)
        self._timer.start()

    # ── public API ──────────────────────────────────────────────────

    def set_steps(self, names: Iterable[str], steps: Iterable[dict],
                  defaults: Iterable[Optional[dict]] = ()) -> None:
        """One card per step. Samples and open cards of the names that stay
        are kept. `defaults`: the same steps in the saved pipeline."""
        names = list(names)
        by_name = dict(zip(names, steps))
        default_of = dict(zip(names, defaults))
        names = list(by_name)
        # Drop rows for steps that left the pipeline.
        surviving = set(names)
        for n in list(self._rows):
            if n not in surviving:
                row = self._rows.pop(n)
                self._layout.removeWidget(row)
                row.deleteLater()
                self._samples.pop(n, None)
        self._order = list(names)
        # Wipe and re-add rows in the requested order.
        for n in names:
            row = self._rows.get(n)
            if row is None:
                row = self._new_row(0, n)
                self._rows[n] = row
            self._layout.removeWidget(row)
        # Re-attach in order, hiding the empty placeholder if any.
        self._empty.setVisible(not names)
        dpi_step = _bw_resolution_step([by_name[n] for n in names])
        for i, n in enumerate(names, 1):
            row = self._rows[n]
            row.set_index(i)
            row.set_step(by_name[n], feeds_bw=i - 1 == dpi_step,
                         default=default_of.get(n))
            self._layout.addWidget(row)
        self._dirty = True

    def set_locked(self, on: bool) -> None:
        """Gray the cards and say why: the open pipeline editor holds its own
        copy of the pipeline, and would write over a change made here."""
        self._locked = on
        self._lock_lbl.setVisible(on)
        for row in self._rows.values():
            self._apply_lock(row)

    def _apply_lock(self, row: _StepRow) -> None:
        row.setEnabled(not self._locked)
        effect = None
        if self._locked:
            effect = QGraphicsOpacityEffect(row)
            effect.setOpacity(0.45)
        row.setGraphicsEffect(effect)

    def _new_row(self, index: int, name: str) -> _StepRow:
        row = _StepRow(index, name, self)
        row.options_set.connect(self.options_set)
        row.edit_all.connect(self.edit_all)
        self._apply_lock(row)
        return row

    @Slot(str, float, bool)
    def record(self, name: str, elapsed_ms: float,
               success: bool = True) -> None:
        if not success:
            return
        dq = self._samples.get(name)
        if dq is None:
            dq = deque(maxlen=_DEQUE_MAX)
            self._samples[name] = dq
        dq.append(float(elapsed_ms))
        # Create a row on the fly if we get timing for a step we
        # didn't pre-seed (e.g. dynamic stage names from the chain
        # that aren't in the static YAML order).
        if name not in self._rows:
            row = self._new_row(len(self._order) + 1, name)
            self._rows[name] = row
            self._order.append(name)
            self._empty.setVisible(False)
            self._layout.addWidget(row)
        self._dirty = True

    def clear(self) -> None:
        """Wipe samples; keep the step rows so the list stays visible."""
        self._samples.clear()
        for row in self._rows.values():
            row.clear_timing()

    # ── internals ───────────────────────────────────────────────────

    def _flush(self) -> None:
        if not self._dirty:
            return
        self._dirty = False

        medians: dict[str, float] = {}
        for name, dq in self._samples.items():
            if dq:
                medians[name] = statistics.median(dq)
        total_median = sum(medians.values())
        # Avoid div-by-zero in per-step share when no samples yet.
        total_for_share = total_median or 1.0

        # Per-step rows.
        per_step_pcts: dict[str, tuple[float, float, float]] = {}
        for name, row in self._rows.items():
            dq = self._samples.get(name)
            if not dq:
                row.update_timing(None, None, None, 0.0)
                continue
            data = sorted(dq)
            n = len(data)

            def pct(p: float, data=data, n=n) -> float:
                if n == 1:
                    return data[0]
                idx = max(0, min(n - 1, int(round((p / 100.0) * (n - 1)))))
                return data[idx]

            p5 = pct(5)
            med = medians[name]
            p95 = pct(95)
            per_step_pcts[name] = (p5, med, p95)
            row.update_timing(p5, med, p95, med / total_for_share)

        # Aggregate TOTAL row — sum-of-pNs across all known steps. Not
        # statistically exact (sum(p95s) ≠ p95(sums)) but tracks the
        # same per-step trend the user just read above.
        if per_step_pcts and self._order:
            total_p5 = sum(v[0] for v in per_step_pcts.values())
            total_med = sum(v[1] for v in per_step_pcts.values())
            total_p95 = sum(v[2] for v in per_step_pcts.values())
            # Neutral colour on the total row — its number is by
            # definition the sum of every step, so any time-based scale
            # would always paint it as "slow" and the user would tune
            # it out.
            self._total_row.setVisible(True)
            self._total_row.update_timing(
                total_p5, total_med, total_p95, share=0.0,
                colour_override=_IDLE_TIMING_COLOR,
            )
        else:
            self._total_row.setVisible(False)
            self._total_row.update_timing(None, None, None, 0.0)
