# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""
Reusable pipeline editor widget for the Qt UI.

Shared between the StartupWindow (initial pipeline choice for a new project)
and the in-project "Edit Pipeline" dialog. Mirrors the web M11 editor but
native to Qt.

Layout: a header line (the saved pipeline), then columns the user can resize:

    ┌──────────────┬────────────────────┬──────────────────────────┐
    │  Steps       │  Parameters        │  Preview                 │
    │  Final pass  │  (main, or all)    │  (inside a project only) │
    └──────────────┴────────────────────┴──────────────────────────┘

Inputs/outputs are plain YAML text — same format the chain loader consumes.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Callable, Optional

import yaml
from PySide6.QtCore import QCoreApplication, Qt, QRect, QSize, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFrame, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QMenu, QMessageBox, QPushButton, QScrollArea, QSizePolicy, QSplitter, QStackedWidget, QStyle, QStyledItemDelegate, QToolButton,
    QVBoxLayout, QWidget,
)

from aglaia.processors import registry as _proc_registry
from aglaia.processors.option_specs import COMMON_OPTION_SPECS
from aglaia.gui.option_fields import main_fields, option_editor
from aglaia.gui.step_names import block_description, block_name, step_title
from aglaia.gui.colors import (
    COLOR_BG_OVERLAY_SOFT,
    COLOR_FONT_DIM,
    COLOR_FONT_DISABLED,
    COLOR_OUTLINE,
    COLOR_OUTLINE_FAINT,
    COLOR_OUTLINE_GHOST,
    COLOR_PRIMARY,
    COLOR_PRIMARY_BG_SOFT,
    COLOR_SECONDARY,
    COLOR_SECONDARY_BG_SOFT,
    qcolor,
)
from aglaia.gui.theme import icon
from aglaia.gui.widgets import Card, Switch


# User-editable pipelines live in APP_DATA, seeded from the bundle on first
# access (the CLI keeps reading the bundled config/pipelines independently).
from aglaia.app_data import bundled_pipelines_dir, pipelines_dir as _pipelines_dir
from aglaia.app_data.pipeline_copies import newer_shipped
from aglaia.assets import DEFAULT_PIPELINE
PIPELINES_DIR = _pipelines_dir()
DEFAULT_PIPELINE_PATH = PIPELINES_DIR / f"{DEFAULT_PIPELINE}.yaml"


def load_yaml_text(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def newer_version_note(path: Path) -> tuple[str, str]:
    """(label, tooltip) for a pipeline the user changed while the app ships
    a newer version of it (#368); two empty strings otherwise."""
    newer = newer_shipped(path)
    if newer is None:
        return "", ""
    if newer == "newer":
        label = QCoreApplication.translate(
            "PipelineCopies", "Newer version available")
    else:
        label = QCoreApplication.translate(
            "PipelineCopies", "A newer version may exist")
    return label, QCoreApplication.translate(
        "PipelineCopies",
        "You changed this pipeline, so Aglaïa kept your version. To use the "
        "one that comes with the app, rename or delete this file, then "
        "restart Aglaïa:\n{path}").format(path=path)


def parse_yaml(text: str) -> dict:
    return yaml.safe_load(text) or {}


def dump_yaml(doc: dict) -> str:
    return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)


def _name_of(path: Path) -> str:
    """What a saved pipeline is called: the name inside, else its file name."""
    try:
        inside = str(parse_yaml(path.read_text(encoding="utf-8")).get("name") or "")
    except Exception:
        inside = ""
    return inside.strip() or path.stem


def _section_label(text: str, *, object_name: str = "SectionTitle") -> QLabel:
    """Small uppercase section header used inside cards."""
    lbl = QLabel(text)
    lbl.setObjectName(object_name)
    return lbl


def _field_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("FieldLabel")
    return lbl


def _help_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("HelpText")
    lbl.setWordWrap(True)
    return lbl


def _field_cell(label: QLabel, editor: QWidget, help_text: str = "") -> QWidget:
    """One option: label and field on a line, the help below."""
    cell = QFrame()
    cell.setObjectName("FieldCell")
    cell.setStyleSheet(
        f"QFrame#FieldCell {{ border: none;"
        f"  border-bottom: 1px solid {COLOR_OUTLINE_FAINT}; }}")
    v = QVBoxLayout(cell)
    v.setContentsMargins(2, 6, 2, 8)
    v.setSpacing(4)
    h = QHBoxLayout()
    h.setSpacing(12)
    label.setWordWrap(True)
    h.addWidget(label, 1)
    h.addWidget(editor, 0 if isinstance(editor, Switch) else 1)
    v.addLayout(h)
    if help_text:
        v.addWidget(_help_label(help_text))
    return cell


class _StepDelegate(QStyledItemDelegate):
    """Custom row painter for the Steps list.

    Layout per row: `[01] [editable name] [· processor]`.

    Item data roles used:
      * `Qt.UserRole + 2` — block name, for a renamed step (string)
    The item's own `text()` carries the editable display name; double-
    click / SelectedClicked opens an in-place QLineEdit positioned over
    the name region only (see `updateEditorGeometry`).
    """

    PADDING_L = 10
    NAME_GAP = 14    # number → name
    PROC_GAP = 12    # name → processor
    ROW_H = 36

    def __init__(self, parent=None):
        super().__init__(parent)

    def sizeHint(self, opt, idx):  # noqa: N802 — Qt API
        sz = super().sizeHint(opt, idx)
        return QSize(sz.width(), self.ROW_H)

    def _name_rect(self, opt, num_w: int, proc_w: int) -> QRect:
        x = opt.rect.x() + self.PADDING_L + num_w + self.NAME_GAP
        w = opt.rect.right() - x - proc_w - self.PROC_GAP
        return QRect(x, opt.rect.y(), max(0, w), opt.rect.height())

    def paint(self, p: QPainter, opt, idx):  # noqa: N802
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        # Selection / hover background. Tints derived from canonical
        # palette tokens so the row colours follow the active theme.
        if opt.state & QStyle.StateFlag.State_Selected:
            p.fillRect(opt.rect, qcolor(COLOR_PRIMARY_BG_SOFT))
        elif opt.state & QStyle.StateFlag.State_MouseOver:
            p.fillRect(opt.rect, qcolor(COLOR_BG_OVERLAY_SOFT))

        proc = str(idx.data(Qt.ItemDataRole.UserRole + 2) or "")
        name = str(idx.data(Qt.ItemDataRole.DisplayRole) or "")
        row_num = idx.row() + 1

        fm = p.fontMetrics()
        num_str = f"{row_num:02d}"
        num_w = fm.horizontalAdvance(num_str)
        num_rect = QRect(opt.rect.x() + self.PADDING_L,
                         opt.rect.y(), num_w, opt.rect.height())
        p.setPen(qcolor(COLOR_FONT_DIM))
        p.drawText(num_rect, int(Qt.AlignmentFlag.AlignVCenter), num_str)

        # No leading "·" — the gap from right-alignment is enough of a
        # visual separator from the name.
        proc_str = proc
        proc_w = fm.horizontalAdvance(proc_str)
        proc_rect = QRect(opt.rect.right() - proc_w - self.PROC_GAP,
                          opt.rect.y(), proc_w, opt.rect.height())
        p.setPen(qcolor(COLOR_FONT_DISABLED))
        p.drawText(proc_rect, int(Qt.AlignmentFlag.AlignVCenter), proc_str)

        name_rect = self._name_rect(opt, num_w, proc_w)
        # Writeout state mirrored in name colour: dim when off, primary
        # when on. Primary (not INVERSE) so the active name stays
        # legible on both dark and light themes — INVERSE = white on
        # light, invisible against the row tint.
        from aglaia.gui.colors import COLOR_FONT_PRIMARY
        p.setPen(qcolor(COLOR_FONT_PRIMARY))
        p.drawText(name_rect, int(Qt.AlignmentFlag.AlignVCenter), name)

        p.restore()

    def updateEditorGeometry(self, editor, opt, idx):  # noqa: N802
        fm = editor.fontMetrics()
        num_w = fm.horizontalAdvance(f"{idx.row() + 1:02d}")
        proc = str(idx.data(Qt.ItemDataRole.UserRole + 2) or "")
        proc_w = fm.horizontalAdvance(proc) if proc else 0
        editor.setGeometry(self._name_rect(opt, num_w, proc_w))


class StepParamsForm(QWidget):
    """Edits one step's options: its main options, or all of them."""

    # A session-wide preference, remembered across steps.
    _show_all_pref: bool = False

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)
        head = QHBoxLayout()
        head.setSpacing(8)
        self._title = _section_label("")
        head.addWidget(self._title, 1)
        self._all_lbl = _field_label(self.tr("All parameters"))
        head.addWidget(self._all_lbl)
        self._all_switch = Switch()
        self._all_switch.setAccessibleName(self._all_lbl.text())
        self._all_switch.setChecked(StepParamsForm._show_all_pref)
        self._all_switch.toggled.connect(self._on_show_all)
        head.addWidget(self._all_switch)
        outer.addLayout(head)
        self._about = _help_label("")
        outer.addWidget(self._about)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        host = QWidget()
        self._rows = QVBoxLayout(host)
        self._rows.setContentsMargins(0, 0, 6, 0)
        self._rows.setSpacing(0)
        self._rows.addStretch(1)
        scroll.setWidget(host)
        outer.addWidget(scroll, 1)

        self._step: dict = {}
        #: `{option: (cell, ParamSpec, is a main option)}`
        self._cells: dict[str, tuple] = {}
        self._show_head(False)

    def _show_head(self, on: bool) -> None:
        for w in (self._about, self._all_lbl, self._all_switch):
            w.setVisible(on)

    def clear(self) -> None:
        """No step is selected."""
        self._empty_rows()
        self._step = {}
        self._title.setText(self.tr("Select a step on the left to edit its parameters."))
        self._show_head(False)

    def _empty_rows(self) -> None:
        for cell, *_ in self._cells.values():
            # hide() first — Qt re-shows a visible, implicitly-shown
            # widget after reparent (bare top-level window flash).
            cell.hide()
            cell.deleteLater()
        self._cells = {}

    def set_step(self, step: dict):
        self._empty_rows()
        self._step = step
        proc = step.get("processor") or ""
        self._title.setText(step_title(step))
        self._title.setToolTip(proc)
        self._about.setText(block_description(proc))
        self._show_head(True)

        specs = {**COMMON_OPTION_SPECS, **_proc_registry.option_specs().get(proc, {})}
        options = step.setdefault("options", {}) or {}
        labels = {k: label for k, label, _s in main_fields(step)}
        # Main options first, in their own order, then the everyday ones.
        order = list(labels) + sorted(
            (k for k in specs if k not in labels), key=lambda k: specs[k].advanced)
        for field in order:
            spec = specs[field]
            label = _field_label(labels.get(field, field))
            label.setToolTip(field)
            editor = option_editor(spec, options.get(field),
                                   lambda v, f=field: self._set_opt(f, v))
            editor.setAccessibleName(label.text())
            if proc == "PageDetector" and field == "backend":
                editor = self._wrap_page_backend_combo(editor)
            cell = _field_cell(label, editor, spec.help or "")
            self._rows.insertWidget(self._rows.count() - 1, cell)
            self._cells[field] = (cell, spec, field in labels)
        self._apply_visibility()

    def _apply_visibility(self) -> None:
        """Main options only, or all; and of these, the ones that apply to the
        present values (`visible_when`)."""
        show_all = self._all_switch.isChecked()
        options = self._step.get("options") or {}
        specs = {k: s for k, (_c, s, _m) in self._cells.items()}
        more = False
        for cell, spec, main in self._cells.values():
            applies = spec.visible(options, specs)
            more = more or (applies and not main)
            cell.setVisible((main or show_all) and applies)
        # Nothing behind the switch: hide it.
        self._all_lbl.setVisible(more)
        self._all_switch.setVisible(more)

    def _on_show_all(self, on: bool):
        StepParamsForm._show_all_pref = bool(on)
        self._apply_visibility()

    # ── editors ────────────────────────────────────────────────────
    def _wrap_page_backend_combo(self, combo: QWidget) -> QWidget:
        """Pack `combo` with a right-aligned download icon button that
        shows whenever the currently-selected backend has no model on
        disk. Click → open the Model Downloader tab."""
        from PySide6.QtWidgets import QToolButton
        from aglaia.gui.theme import lucide as _lucide
        host = QWidget()
        h = QHBoxLayout(host)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(4)
        h.addWidget(combo, 1)
        btn = QToolButton()
        btn.setIcon(_lucide("download", color=COLOR_SECONDARY, size=16))
        btn.setToolTip(self.tr(
            "No model installed for this backend — open the model downloader."
        ))
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet(f"QToolButton{{border:0;padding:2px;}}"
                          f"QToolButton:hover{{background:{COLOR_SECONDARY_BG_SOFT};"
                          f"border-radius:4px;}}")
        btn.clicked.connect(self._open_model_downloader)
        h.addWidget(btn)

        def _refresh():
            btn.setVisible(self._page_backend_missing(combo.currentText()))
        combo.currentTextChanged.connect(lambda _v: _refresh())
        _refresh()
        return host

    @staticmethod
    def _page_backend_missing(name: str) -> bool:
        """True if `name` would silently fall back to heuristic (i.e.
        no usable model on disk)."""
        try:
            from aglaia.processors.layout_backends.factory import probe_active_backend
            return (probe_active_backend(name) in ("heuristic", "none")
                    and name != "heuristic")
        except Exception:
            return False

    def _open_model_downloader(self) -> None:
        """Walk up to the MainWindow and invoke its tab opener. Decoupled
        from any direct import so this widget stays reusable in the
        standalone Pipeline Editor dialog."""
        w = self.window()
        opener = getattr(w, "_open_model_downloader", None)
        if callable(opener):
            opener()

    def _set(self, key: str, value):
        self._step[key] = value
        self.changed.emit()

    def _set_opt(self, key: str, value):
        self._step.setdefault("options", {})[key] = value
        # If this field is a dependency for any `visible_when` predicate,
        # other cells may need to show/hide. Cheap — runs over the
        # already-built `_field_meta` map.
        self._apply_visibility()
        self.changed.emit()


class PipelineEditorWidget(QWidget):
    """Edits a pipeline document (name + ordered list of steps).

    Emits `changed` whenever the in-memory doc mutates. Caller reads the
    current doc via `to_yaml()` / `to_doc()`.
    """

    changed = Signal()
    requested_close = Signal(str)  # action key: "apply" | "apply_reprocess" | "cancel"

    def __init__(self, initial_yaml: str | None = None,
                 saved_loader: Optional[Callable[[], list[dict]]] = None,
                 parent=None,
                 *,
                 db_path: Optional[str] = None,
                 default_scan_id: Optional[int] = None):
        super().__init__(parent)
        self._saved_loader = saved_loader or self._default_saved_loader
        self._db_path = db_path
        self._default_snap_id = default_scan_id

        if initial_yaml is None:
            initial_yaml = load_yaml_text(DEFAULT_PIPELINE_PATH)
        self._initial_yaml = initial_yaml
        self._doc = parse_yaml(initial_yaml)
        self._doc.setdefault("name", "pipeline")
        self._doc.setdefault("pipeline", [])

        self._build()
        self._refresh_steps()
        self._refresh_saved()
        # Initial preview run uses the loaded doc.
        if self._preview is not None:
            self._preview.set_pipeline_doc(self._doc)
        # Propagate every doc mutation to the preview (it debounces).
        self.changed.connect(self._push_doc_to_preview)

    # ── public API ─────────────────────────────────────────────────
    def to_doc(self) -> dict:
        return copy.deepcopy(self._doc)

    def to_yaml(self) -> str:
        return dump_yaml(self._doc)

    def load_yaml(self, text: str):
        self._doc = parse_yaml(text)
        self._doc.setdefault("name", "pipeline")
        self._doc.setdefault("pipeline", [])
        self._name_edit.setText(str(self._doc.get("name", "")))
        # Keep the replay toggle in sync with the freshly-loaded doc;
        # absent flag → default True.
        if hasattr(self, "_replay_switch"):
            self._replay_switch.blockSignals(True)
            self._replay_switch.setChecked(bool(self._doc.get("replay", True)))
            self._replay_switch.blockSignals(False)
        self._refresh_steps()
        self.changed.emit()

    # ── construction ───────────────────────────────────────────────
    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(12)

        # One line: which pipeline this is. Hosts put their back button first.
        self.header = QHBoxLayout()
        self.header.setSpacing(8)
        self.header.addWidget(_field_label(self.tr("Pipeline")))
        self._saved_combo = QComboBox()
        self._saved_combo.setMinimumWidth(220)
        self._saved_combo.setToolTip(self.tr("Load a saved pipeline"))
        self._saved_combo.activated.connect(
            lambda i: self._on_saved_selected(self._saved_combo.itemData(i)))
        self.header.addWidget(self._saved_combo)
        self.header.addStretch(1)
        outer.addLayout(self.header)
        # Hidden line edit retained so save_as / a load can mutate
        # the doc's name without a UI control.
        self._name_edit = QLineEdit(self._doc.get("name", ""))
        self._name_edit.hide()

        # Three columns the user can resize: steps | parameters | preview.
        body = QSplitter(Qt.Orientation.Horizontal)
        body.setChildrenCollapsible(False)

        steps_card = Card()
        left = steps_card.layout()
        left.setSpacing(6)
        steps_head = QHBoxLayout()
        steps_head.setSpacing(4)
        steps_head.addWidget(_section_label(self.tr("Steps")))
        steps_head.addStretch(1)
        for ico, slot, tip in [
            ("chevron-up",   self._move_step_up,   self.tr("Move up")),
            ("chevron-down", self._move_step_down, self.tr("Move down")),
            ("trash-2",      self._remove_step,    self.tr("Remove step")),
        ]:
            b = QToolButton()
            b.setIcon(icon(ico))
            b.setToolTip(tip)
            b.clicked.connect(slot)
            steps_head.addWidget(b)
        # Plus button → scrollable popup menu of all processors.
        self._add_btn = QToolButton()
        self._add_btn.setIcon(icon("plus"))
        self._add_btn.setToolTip(self.tr("Add step"))
        self._add_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._add_btn.setStyleSheet(
            "QToolButton::menu-indicator { image: none; width: 0; }"
        )
        self._build_add_menu()
        steps_head.addWidget(self._add_btn)
        left.addLayout(steps_head)

        self._steps_list = QListWidget()
        self._steps_list.setMinimumWidth(180)
        self._steps_list.currentRowChanged.connect(self._on_step_selected)
        self._steps_list.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._steps_list.setMouseTracking(True)
        self._steps_list.setEditTriggers(
            QListWidget.EditTrigger.DoubleClicked
            | QListWidget.EditTrigger.EditKeyPressed
        )
        self._step_delegate = _StepDelegate(self._steps_list)
        self._steps_list.setItemDelegate(self._step_delegate)
        # itemChanged fires when in-place rename commits — propagate to
        # the doc + UI badge.
        self._steps_list.itemChanged.connect(self._on_step_renamed)
        left.addWidget(self._steps_list, 1)

        # The final pass is always last, so it is a switch below the list.
        # The replay engine suppresses itself when no step contributed.
        final_row = QHBoxLayout()
        final_lbl = _field_label(block_name("Replay"))
        final_lbl.setToolTip(block_description("Replay"))
        self._replay_switch = Switch()
        self._replay_switch.setToolTip(final_lbl.toolTip())
        self._replay_switch.setAccessibleName(final_lbl.text())
        self._replay_switch.setChecked(bool(self._doc.get("replay", True)))
        self._replay_switch.toggled.connect(self._on_replay_toggled)
        final_row.addWidget(final_lbl, 1)
        final_row.addWidget(self._replay_switch)
        left.addLayout(final_row)
        body.addWidget(steps_card)

        params_card = Card(elevated=True)
        self._params_form = StepParamsForm()
        self._params_form.setMinimumWidth(280)
        self._params_form.changed.connect(self.changed)
        params_card.layout().addWidget(self._params_form)
        body.addWidget(params_card)

        # The preview needs the scans of a project.
        self._preview = None
        if self._db_path:
            from aglaia.gui.PipelinePreviewPanel import PipelinePreviewPanel
            self._preview = PipelinePreviewPanel(
                db_path=self._db_path,
                default_scan_id=self._default_snap_id,
            )
            body.addWidget(self._preview)
        body.setSizes([230, 380, 640][:body.count()])
        for i, stretch in enumerate((0, 1, 2)[:body.count()]):
            body.setStretchFactor(i, stretch)
        outer.addWidget(body, 1)

    def select_step(self, row: int) -> None:
        self._steps_list.setCurrentRow(row)

    def _push_doc_to_preview(self) -> None:
        if self._preview is not None:
            self._preview.set_pipeline_doc(self._doc)

    # ── steps list ─────────────────────────────────────────────────
    def _refresh_steps(self):
        prev = self._steps_list.currentRow()
        self._steps_list.blockSignals(True)
        self._steps_list.clear()
        for step in self._doc.get("pipeline", []):
            proc = step.get("processor") or ""
            title, block = step_title(step), block_name(proc)
            item = QListWidgetItem(title or self.tr("step"))
            item.setToolTip("\n".join(
                t for t in (block_description(proc), proc) if t))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
            # On the right, the block a step the user renamed belongs to.
            item.setData(Qt.ItemDataRole.UserRole + 2,
                         block if block != title else "")
            self._steps_list.addItem(item)
        self._steps_list.blockSignals(False)
        if 0 <= prev < self._steps_list.count():
            self._steps_list.setCurrentRow(prev)
        elif self._steps_list.count() > 0:
            self._steps_list.setCurrentRow(0)
        else:
            self._params_form.clear()

    def _on_step_renamed(self, item: QListWidgetItem):
        row = self._steps_list.row(item)
        steps = self._doc.get("pipeline", [])
        if not (0 <= row < len(steps)):
            return
        if item.text() == step_title(steps[row]):
            return  # opened and closed: keep the file's own name
        new_name = item.text().strip() or steps[row].get("processor", "step")
        steps[row]["name"] = new_name
        self._steps_list.blockSignals(True)
        block = block_name(steps[row].get("processor"))
        item.setText(step_title(steps[row]))
        item.setData(Qt.ItemDataRole.UserRole + 2,
                     block if block != item.text() else "")
        self._steps_list.blockSignals(False)
        if self._steps_list.currentRow() == row:
            self._params_form.set_step(steps[row])   # its title
        self.changed.emit()

    def _on_step_selected(self, row: int):
        steps = self._doc.get("pipeline", [])
        if not (0 <= row < len(steps)):
            self._params_form.clear()
            return
        self._params_form.set_step(steps[row])

    def _build_add_menu(self):
        """Populate the + button's popup menu with every available
        processor. The menu is set to scroll when it overflows the
        screen so long processor lists stay reachable."""
        menu = QMenu(self._add_btn)
        menu.setStyleSheet("QMenu { menu-scrollable: 1; }")
        menu.setToolTipsVisible(True)
        for p in _proc_registry.list_summaries():
            name = p["name"]
            act = menu.addAction(block_name(name).replace("&", "&&"))
            act.setToolTip("\n".join(
                t for t in (block_description(name), name) if t))
            act.triggered.connect(lambda _=False, n=name: self._add_step(n))
        self._add_btn.setMenu(menu)

    def _add_step(self, proc: str):
        if not proc:
            return
        defaults = {f: s.default for f, s in _proc_registry.option_specs().get(proc, {}).items()}
        self._doc["pipeline"].append({
            "name": proc,
            "processor": proc,
            "options": defaults,
        })
        self._refresh_steps()
        self._steps_list.setCurrentRow(len(self._doc["pipeline"]) - 1)
        self.changed.emit()

    def _remove_step(self):
        row = self._steps_list.currentRow()
        steps = self._doc.get("pipeline", [])
        if 0 <= row < len(steps):
            del steps[row]
            self._refresh_steps()
            self.changed.emit()

    def _move_step_up(self):
        row = self._steps_list.currentRow()
        steps = self._doc.get("pipeline", [])
        if row > 0:
            steps[row - 1], steps[row] = steps[row], steps[row - 1]
            self._refresh_steps()
            self._steps_list.setCurrentRow(row - 1)
            self.changed.emit()

    def _move_step_down(self):
        row = self._steps_list.currentRow()
        steps = self._doc.get("pipeline", [])
        if 0 <= row < len(steps) - 1:
            steps[row + 1], steps[row] = steps[row], steps[row + 1]
            self._refresh_steps()
            self._steps_list.setCurrentRow(row + 1)
            self.changed.emit()

    # ── header actions ─────────────────────────────────────────────
    def _on_name_changed(self, value: str):
        self._doc["name"] = value
        self.changed.emit()

    def _on_replay_toggled(self, on: bool) -> None:
        self._doc["replay"] = bool(on)
        self.changed.emit()

    def _default_saved_loader(self) -> list[dict]:
        """List yaml pipelines on disk under `config/pipelines/`. Each
        entry: {"name": stem, "path": Path}. Sorted by name."""
        try:
            paths = sorted(PIPELINES_DIR.glob("*.yaml"))
        except OSError:
            paths = []
        return [{"name": p.stem, "path": p} for p in paths]

    def _refresh_saved(self):
        self._saved_combo.clear()
        for r in self._saved_loader():
            self._saved_combo.addItem(r["name"], str(r["path"]))
        # The file just loaded or saved, else the one with the doc's name.
        name = str(self._doc.get("name") or "").strip()
        i = self._saved_combo.findData(getattr(self, "_loaded_path", None) or "")
        self._saved_combo.setCurrentIndex(
            i if i >= 0 else self._saved_combo.findText(name))
        self._saved_combo.setPlaceholderText(name)

    def _on_saved_selected(self, path_str: str):
        path = Path(path_str)
        if not path.is_file():
            return
        try:
            self.load_yaml(path.read_text(encoding="utf-8"))
            self._loaded_path = path_str
        except OSError as e:
            QMessageBox.warning(
                self, self.tr("Load failed"),
                self.tr("{path}: {err}").format(path=path, err=e),
            )
        self._refresh_saved()

    # ── save / restore (driven by the footer gear menu) ──────────────
    def save_current(self):
        """Update the on-disk yaml that matches the doc's current name."""
        name = (self._doc.get("name") or "pipeline").strip() or "pipeline"
        path = self._file_for(name)
        if path.exists() and name != _name_of(path) \
                and not self._confirm_replace(path):
            return
        self._write(path)

    def save_as(self):
        name, ok = QInputDialog.getText(
            self, self.tr("Save pipeline as…"), self.tr("Name:"),
            text=str(self._doc.get("name") or ""),
        )
        if ok and name.strip():
            self.save_under(name.strip())

    def save_under(self, name: str) -> bool:
        """Give the pipeline this name and save it. False if the user keeps
        the file that is already there."""
        path = self._file_for(name)
        if path.exists() and not self._confirm_replace(path):
            return False
        self._doc["name"] = name
        self._name_edit.setText(name)
        self._write(path)
        return True

    def restore_defaults(self):
        if QMessageBox.question(
            self, self.tr("Restore defaults"),
            self.tr("Replace the current pipeline with the bundled default?"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        ) == QMessageBox.StandardButton.Yes:
            # The app's own file: the user's copy may be changed.
            self.load_yaml(load_yaml_text(
                bundled_pipelines_dir() / DEFAULT_PIPELINE_PATH.name))

    def make_save_menu_button(self) -> QToolButton:
        """Build a gear-style button wired to a popup menu containing the
        Update / Save as / Restore actions. Hosts (PipelineEditorDialog,
        StartupWindow) drop this into their bottom-left button row so the
        verbs live next to Cancel/Apply, opposite them."""
        btn = QToolButton()
        btn.setIcon(icon("square-chart-gantt"))
        btn.setIconSize(QSize(22, 22))
        btn.setToolTip(self.tr("Pipeline file actions"))
        btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        btn.setStyleSheet(
            f"QToolButton {{"
            f"  background-color: {COLOR_BG_OVERLAY_SOFT};"
            f"  border: 1px solid {COLOR_OUTLINE};"
            f"  border-radius: 8px;"
            f"  padding: 6px 10px;"
            f"}}"
            f"QToolButton:hover {{ background-color: {COLOR_OUTLINE_GHOST}; }}"
            f"QToolButton::menu-indicator {{ image: none; width: 0; }}"
        )
        menu = QMenu(btn)
        current_name = (self._doc.get("name") or "pipeline").strip() or "pipeline"
        act_update = menu.addAction(
            icon("save"),
            self.tr("Update '{name}.yaml'").format(name=current_name),
        )
        act_update.triggered.connect(self.save_current)
        act_save_as = menu.addAction(icon("save"), self.tr("Save as…"))
        act_save_as.triggered.connect(self.save_as)
        menu.addSeparator()
        act_restore = menu.addAction(icon("undo"), self.tr("Restore defaults"))
        act_restore.triggered.connect(self.restore_defaults)
        btn.setMenu(menu)
        return btn

    def _file_for(self, name: str) -> Path:
        """The file of the pipeline called `name`: the one that is open, or the
        one with exactly that file name, else a new safe file name."""
        from slugify import slugify
        loaded = getattr(self, "_loaded_path", None)
        if loaded and Path(loaded).parent == PIPELINES_DIR \
                and name == _name_of(Path(loaded)):
            return Path(loaded)
        for path in PIPELINES_DIR.glob("*.yaml"):
            if path.stem == name:
                return path
        return PIPELINES_DIR / f"{slugify(name) or 'pipeline'}.yaml"

    def _confirm_replace(self, path: Path) -> bool:
        return QMessageBox.question(
            self, self.tr("Replace pipeline"),
            self.tr("The file “{file}” already exists. Replace it?").format(
                file=path.name),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) == QMessageBox.StandardButton.Yes

    def _write(self, path: Path) -> None:
        try:
            PIPELINES_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(self.to_yaml(), encoding="utf-8")
        except OSError as e:
            QMessageBox.warning(
                self, self.tr("Save failed"),
                self.tr("{path}: {err}").format(path=path, err=e),
            )
            return
        self._loaded_path = str(path)
        self._refresh_saved()


class PipelineEditorDialog(QDialog):
    """Modal wrapper: pipeline editor + buttons (Cancel / Apply / Apply + reprocess)."""

    APPLY = "apply"
    APPLY_REPROCESS = "apply_reprocess"
    CANCEL = "cancel"

    def __init__(self, initial_yaml: str, *, parent=None, allow_reprocess: bool = True,
                 title: Optional[str] = None,
                 db_path: Optional[str] = None,
                 default_scan_id: Optional[int] = None):
        super().__init__(parent)
        if title is None:
            title = self.tr("Edit pipeline")
        self.setWindowTitle(title)
        self.setModal(True)
        # Wider when the preview is enabled so the 3-column body breathes.
        self.resize(1400 if db_path else 1000, 720)
        self._action: str = self.CANCEL

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        self.editor = PipelineEditorWidget(
            initial_yaml=initial_yaml,
            db_path=db_path,
            default_scan_id=default_scan_id,
        )
        layout.addWidget(self.editor, 1)
        # On accept/reject, give the preview worker a beat to wind down
        # so its source ndarray doesn't get freed mid-process.
        self.finished.connect(self._stop_preview_worker)

        # Reprocess option
        if allow_reprocess:
            row = QHBoxLayout()
            row.setSpacing(8)
            lbl = QLabel(self.tr("Reprocess existing scans with new pipeline"))
            lbl.setObjectName("FieldLabel")
            row.addWidget(lbl)
            self.reprocess_box = Switch()
            self.reprocess_box.setToolTip(self.tr(
                "If on, every active scan is re-run through the updated pipeline."
            ))
            row.addWidget(self.reprocess_box)
            row.addStretch(1)
            layout.addLayout(row)
        else:
            self.reprocess_box = None

        # Buttons row — gear menu (Update / Save as / Restore) on the
        # left, Cancel + Apply on the right. QDialogButtonBox doesn't
        # accept widgets at custom positions, so the row is hand-built.
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        gear_btn = self.editor.make_save_menu_button()
        btn_row.addWidget(gear_btn, 0, Qt.AlignmentFlag.AlignLeft)
        btn_row.addStretch(1)
        cancel_btn = QPushButton(self.tr("Cancel"))
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)
        apply_btn = QPushButton(self.tr("Apply"))
        apply_btn.setDefault(True)
        apply_btn.clicked.connect(self._apply)
        btn_row.addWidget(apply_btn)
        layout.addLayout(btn_row)

    def _apply(self):
        if self.reprocess_box is not None and self.reprocess_box.isChecked():
            self._action = self.APPLY_REPROCESS
        else:
            self._action = self.APPLY
        self.accept()

    def action(self) -> str:
        return self._action

    def yaml_text(self) -> str:
        return self.editor.to_yaml()

    def _stop_preview_worker(self, _result: int = 0) -> None:
        prev = getattr(self.editor, "_preview", None)
        if prev is None:
            return
        try:
            alive = prev._is_worker_alive()
        except Exception:
            alive = False
        if alive:
            prev._worker.cancel()
            prev._worker.wait(2000)


class _SavedPipelinesListView(QWidget):
    """Landing page for `PipelineEditorTab`.

    Shows the list of yaml files in `config/pipelines/`. Each row is a
    card: title + step count, "Properties" button (→ editor view), and
    the active pipeline gets a primary frame + "Active" badge.

    Signals:
      * `open_editor(path)` — user clicked Properties on a row
      * `back_to_project()` — user dismissed the tab without picking
    """

    open_editor = Signal(str)
    back_to_project = Signal()

    def __init__(self, active_name: str, parent=None):
        super().__init__(parent)
        self._active_name = active_name or ""
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(8)
        title = QLabel(self.tr("Pipelines"))
        title.setObjectName("SectionTitle")
        head.addWidget(title)
        head.addStretch(1)
        new_btn = QPushButton(self.tr("New pipeline"))
        new_btn.setToolTip(self.tr("Start from the bundled default"))
        new_btn.clicked.connect(lambda: self.open_editor.emit(""))
        head.addWidget(new_btn)
        outer.addLayout(head)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._list_host = QWidget()
        self._list_v = QVBoxLayout(self._list_host)
        self._list_v.setContentsMargins(0, 0, 0, 0)
        self._list_v.setSpacing(8)
        scroll.setWidget(self._list_host)
        outer.addWidget(scroll, 1)

        self._refresh()

    def set_active_name(self, name: str) -> None:
        self._active_name = name or ""
        self._refresh()

    def _refresh(self) -> None:
        while self._list_v.count():
            it = self._list_v.takeAt(0)
            w = it.widget()
            if w is not None:
                # hide() first — Qt re-shows a visible, implicitly-shown
                # widget after reparent (bare top-level window flash).
                w.hide()
                w.setParent(None)
        try:
            paths = sorted(PIPELINES_DIR.glob("*.yaml"))
        except OSError:
            paths = []
        for p in paths:
            self._list_v.addWidget(self._make_row(p))
        self._list_v.addStretch(1)

    def _make_row(self, path: Path) -> QWidget:
        try:
            doc = parse_yaml(path.read_text(encoding="utf-8"))
        except OSError:
            doc = {}
        name = doc.get("name") or path.stem
        steps = doc.get("pipeline") or []
        is_active = (name.strip() == self._active_name.strip())

        row = QFrame()
        row.setObjectName("PipelineRow")
        border = COLOR_PRIMARY if is_active else COLOR_OUTLINE_FAINT
        row.setStyleSheet(
            f"QFrame#PipelineRow {{"
            f"  background-color: {COLOR_BG_OVERLAY_SOFT};"
            f"  border: 2px solid {border};"
            f"  border-radius: 8px;"
            f"}}"
        )
        h = QHBoxLayout(row)
        h.setContentsMargins(12, 10, 12, 10)
        h.setSpacing(10)

        col = QVBoxLayout()
        col.setSpacing(2)
        title = QLabel(name)
        title.setStyleSheet("font-weight: 600; font-size: 13px;")
        col.addWidget(title)
        if len(steps) == 1:
            sub = QLabel(self.tr("1 step  ·  {filename}").format(filename=path.name))
        else:
            sub = QLabel(
                self.tr("{n} steps  ·  {filename}").format(
                    n=len(steps), filename=path.name,
                )
            )
        sub.setObjectName("HelpText")
        col.addWidget(sub)
        newer, how = newer_version_note(path)
        if newer:
            note = QLabel(newer)
            note.setStyleSheet(f"color: {COLOR_PRIMARY}; font-size: 11px;")
            note.setToolTip(how)
            col.addWidget(note)
        h.addLayout(col, 1)

        if is_active:
            badge = QLabel(self.tr("Active"))
            badge.setObjectName("Badge")
            badge.setStyleSheet(
                f"QLabel {{ color: {COLOR_PRIMARY}; "
                f"border: 1px solid {COLOR_PRIMARY}; "
                f"border-radius: 9px; padding: 2px 8px; font-weight: 600; }}"
            )
            h.addWidget(badge)

        props_btn = QPushButton(self.tr("Properties"))
        props_btn.setToolTip(self.tr("Open this pipeline in the editor"))
        props_btn.clicked.connect(lambda _=False, p=str(path): self.open_editor.emit(p))
        h.addWidget(props_btn)
        return row


class PipelineEditorTab(QWidget):
    """Two-view stack hosted inside a MainWindow tab.

    * View 1 (landing) — full `PipelineEditorWidget` opened directly on
      the project's attached pipeline, with "Save as new" /
      "Update <name>" footer buttons.
    * View 0 — `_SavedPipelinesListView`: saved-pipelines browser,
      reached via the editor's "← All pipelines" button.

    Signals:
      * `apply_requested(yaml, reprocess)` — Update flow (writes file
        and applies to project).
      * `cancel_requested()` — user clicked Back to project.
    """

    apply_requested = Signal(str, bool)   # (yaml_text, reprocess)
    cancel_requested = Signal()

    def __init__(self, initial_yaml: str, *, parent=None, allow_reprocess: bool = True,
                 db_path: Optional[str] = None,
                 default_scan_id: Optional[int] = None):
        super().__init__(parent)
        self._initial_yaml = initial_yaml
        self._db_path = db_path
        self._default_snap_id = default_scan_id
        self._allow_reprocess = allow_reprocess

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        self._stack = QStackedWidget()
        layout.addWidget(self._stack, 1)

        # Landing list — derives "active" from the doc passed in by host.
        active_name = (parse_yaml(initial_yaml).get("name") or "").strip()
        self._list_view = _SavedPipelinesListView(active_name)
        self._list_view.open_editor.connect(self._open_editor)
        self._list_view.back_to_project.connect(self.cancel_requested)
        self._stack.addWidget(self._list_view)

        self._editor_page: Optional[QWidget] = None
        self.editor: Optional[PipelineEditorWidget] = None
        self.reprocess_box: Optional[Switch] = None
        self._update_btn: Optional[QPushButton] = None

        # Open the project's attached pipeline directly — the saved-
        # pipelines list (view 0) stays reachable via the editor's back
        # button, but is never the landing screen for an open project.
        self._open_editor("")

    # ── editor page (built lazily) ─────────────────────────────────
    def _build_editor_page(self, yaml_text: str) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(10)

        self.editor = PipelineEditorWidget(
            initial_yaml=yaml_text,
            db_path=self._db_path,
            default_scan_id=self._default_snap_id,
        )
        self.editor.changed.connect(self._refresh_update_label)
        back_btn = QPushButton(self.tr("← All pipelines"))
        back_btn.setToolTip(self.tr("Browse saved pipelines"))
        back_btn.clicked.connect(self._on_back)
        self.editor.header.insertWidget(0, back_btn)
        v.addWidget(self.editor, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        if self._allow_reprocess:
            self.reprocess_box = Switch()
            self.reprocess_box.setToolTip(self.tr(
                "If on, every active scan is re-run through the updated pipeline."
            ))
            btn_row.addWidget(self.reprocess_box)
            lbl = QLabel(self.tr("Redo the existing pages"))
            lbl.setObjectName("FieldLabel")
            lbl.setToolTip(self.reprocess_box.toolTip())
            self.reprocess_box.setAccessibleName(lbl.text())
            btn_row.addWidget(lbl)
        btn_row.addStretch(1)
        save_as_btn = QPushButton(self.tr("Save as new + apply"))
        save_as_btn.setToolTip(self.tr("Save current edits under a new pipeline name, then apply to the project"))
        save_as_btn.clicked.connect(self._on_save_as_new)
        btn_row.addWidget(save_as_btn)
        self._update_btn = QPushButton("")
        self._update_btn.clicked.connect(self._on_update)
        btn_row.addWidget(self._update_btn)
        apply_btn = QPushButton(self.tr("Apply"))
        apply_btn.setDefault(True)
        apply_btn.setToolTip(self.tr("Apply to the project without saving the pipeline file"))
        apply_btn.clicked.connect(self._on_apply_only)
        btn_row.addWidget(apply_btn)
        v.addLayout(btn_row)

        self._refresh_update_label()
        return page

    def _open_editor(self, path_str: str) -> None:
        if path_str:
            try:
                yaml_text = Path(path_str).read_text(encoding="utf-8")
            except OSError:
                yaml_text = self._initial_yaml
        else:
            yaml_text = self._initial_yaml
        if self._editor_page is None:
            self._editor_page = self._build_editor_page(yaml_text)
            self._stack.addWidget(self._editor_page)
        else:
            self.editor.load_yaml(yaml_text)
        self.editor._loaded_path = path_str or None
        self._stack.setCurrentWidget(self._editor_page)

    def select_step(self, row: int) -> None:
        """Show this step of the pipeline (the editor page is built already)."""
        self._stack.setCurrentWidget(self._editor_page)
        self.editor.select_step(row)

    def _on_back(self) -> None:
        # Stop the preview worker before returning, otherwise it keeps
        # munching CPU on a screen the user can't see.
        self.stop_preview_worker()
        # Refresh the landing list so newly-saved files appear, and the
        # "Active" badge tracks the current doc name.
        if self.editor is not None:
            doc_name = (self.editor._doc.get("name") or "").strip()
            self._list_view.set_active_name(doc_name)
        self._stack.setCurrentWidget(self._list_view)

    def _refresh_update_label(self) -> None:
        if self._update_btn is None or self.editor is None:
            return
        name = (self.editor._doc.get("name") or "pipeline").strip() or "pipeline"
        self._update_btn.setText(
            self.tr("Update “{name}” + apply").format(name=name))

    def _on_save_as_new(self) -> None:
        if self.editor is None:
            return
        name, ok = QInputDialog.getText(
            self, self.tr("Save as new pipeline"), self.tr("Name:"),
            text=str(self.editor._doc.get("name") or ""),
        )
        if not (ok and name.strip()):
            return
        if not self.editor.save_under(name.strip()):
            return
        self._refresh_update_label()
        self._list_view.set_active_name(name.strip())
        reprocess = bool(
            self.reprocess_box is not None and self.reprocess_box.isChecked()
        )
        self.apply_requested.emit(self.editor.to_yaml(), reprocess)

    def _on_update(self) -> None:
        if self.editor is None:
            return
        self.editor.save_current()
        reprocess = bool(
            self.reprocess_box is not None and self.reprocess_box.isChecked()
        )
        self.apply_requested.emit(self.editor.to_yaml(), reprocess)

    def _on_apply_only(self) -> None:
        """Apply to the project session without writing the saved
        pipeline file — for trying edits before committing a name."""
        if self.editor is None:
            return
        reprocess = bool(
            self.reprocess_box is not None and self.reprocess_box.isChecked()
        )
        self.apply_requested.emit(self.editor.to_yaml(), reprocess)

    def stop_preview_worker(self) -> None:
        """Called by the host before removing this tab so the preview
        worker isn't freed mid-flight."""
        if self.editor is None:
            return
        prev = getattr(self.editor, "_preview", None)
        if prev is None:
            return
        try:
            if prev._is_worker_alive():
                prev._worker.cancel()
                prev._worker.wait(2000)
        except Exception:
            pass
