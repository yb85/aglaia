# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Beginner-friendly capture-mode picker for the new-project page.

Layout — three columns:
  ┌────────────┬──────────────┬──────────────────────────────┐
  │ mode list  │  big icon    │  pipeline steps outline       │
  │ [card]     │  "good for…" │  01 step … (expand on click)  │
  │ [card]     │   blurb      │  02 step …                    │
  │ [card]     │              │  03 step …                    │
  │ [+ New]    │              │                               │
  │ (scrolls)  │              │                               │
  ├────────────┴──────────────┴──────────────────────────────┤
  │ [ Properties… ]                                           │
  └───────────────────────────────────────────────────────────┘

List cards = the curated modes (aglaia/app_data/modes.py) + any user-created
pipelines (yamls in APP_DATA/pipelines that are neither a mode nor a shipped
extra) + a trailing "+ New" card. Bundled non-mode variants stay reachable
through the Properties editor. Emits `pipelineChanged(yaml_text, path)`.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QCoreApplication, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
    QVBoxLayout, QWidget,
)

from aglaia.app_data import bundled_pipelines_dir, pipelines_dir
from aglaia.app_data.modes import PipelineMode, mode_for_pipeline, modes
from aglaia.gui.colors import (
    COLOR_BG_HINT,
    COLOR_BG_OVERLAY_SOFT,
    COLOR_FONT_MUTED,
    COLOR_FONT_PRIMARY,
    COLOR_OUTLINE_FAINT,
    COLOR_OUTLINE_SUBTLE,
    COLOR_PRIMARY,
    COLOR_PRIMARY_BG_SOFT,
    COLOR_PRIMARY_BORDER_STRONG,
)
from aglaia.gui.PipelineEditorWidget import (
    PipelineEditorDialog, load_yaml_text, newer_version_note, parse_yaml,
)
from aglaia.gui.PipelineStepsOutline import PipelineStepsOutline
from aglaia.gui.step_names import step_title

_NEW_KEY = "__new__"


def _mode_text(text: str) -> str:
    return QCoreApplication.translate("PipelineMode", text) if text else ""


def _summary_line(doc: dict) -> str:
    """The pipeline in one line, each block once: "Straighten → Find pages →
    …". The resolution steps are housekeeping, left to the details."""
    titles: list[str] = []
    for step in doc.get("pipeline") or []:
        title = step_title(step)
        if step.get("processor") != "DPIfixer" and title not in titles:
            titles.append(title)
    return " &nbsp;→&nbsp; ".join(
        html.escape(t).replace(" ", "&nbsp;") for t in titles)


def _own_pipelines() -> list[tuple[str, Path]]:
    """`(name, file)` of the pipelines the user created."""
    skip = ({m.pipeline for m in modes()}
            | {p.name for p in bundled_pipelines_dir().glob("*.yaml")})
    out = []
    for p in sorted(pipelines_dir().glob("*.yaml")):
        if p.name in skip:
            continue
        try:
            name = parse_yaml(p.read_text(encoding="utf-8")).get("name") or p.stem
        except OSError:
            name = p.stem
        out.append((str(name), p))
    return out


def pipeline_choices() -> list[tuple[str, str]]:
    """`(name, file name)` of what a new project can start from, in the order
    of the picker."""
    return ([(_mode_text(m.name), m.pipeline) for m in modes() if not m.more]
            + [(name, p.name) for name, p in _own_pipelines()]
            + [(_mode_text(m.name), m.pipeline) for m in modes() if m.more])


def _default_key() -> Optional[str]:
    """The card of the pipeline chosen in Settings for new projects."""
    from aglaia.app_data import db as cfg
    try:
        with cfg.session() as conn:
            file_name = str(cfg.get(conn, cfg.KEY_DEFAULT_PIPELINE, "") or "")
    except Exception:
        return None
    mode = mode_for_pipeline(file_name) if file_name else None
    return mode.key if mode else (f"file:{file_name}" if file_name else None)


def _logical(pix: QPixmap) -> QPixmap:
    """`lucide_pixmap` rasterises at 2x and leaves the ratio to the caller.
    Without it a fixed-size label shows only the centre of the glyph. Copy
    first: the pixmap is shared from the render cache."""
    out = QPixmap(pix)
    out.setDevicePixelRatio(2.0)
    return out


class _ModeCard(QFrame):
    """Compact selectable card: icon + name, side by side."""

    clicked = Signal(str)

    def __init__(self, key: str, name: str, icon_path: Optional[Path],
                 *, lucide: Optional[str] = None, lucide_size: int = 20,
                 accent: bool = False, note: str = "", parent=None):
        super().__init__(parent)
        self._key = key
        self._selected = False
        self._accent = accent  # primary-tinted action card (the "+ New" tile)
        self.setObjectName("ModeCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # click-select; no focus ring
        h = QHBoxLayout(self)
        h.setContentsMargins(10, 7, 12, 7)
        h.setSpacing(8)

        icon_color = COLOR_PRIMARY if accent else COLOR_FONT_MUTED
        icon_lbl = QLabel()
        icon_lbl.setFixedSize(26, 26)
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_lbl.setStyleSheet("background: transparent; border: none;")
        if icon_path is not None:
            from aglaia.gui.theme import svg_pixmap_path
            # Tinted, not drawn straight through QIcon: the mode artwork
            # paints with `fill="currentColor"`, which QSvgRenderer resolves
            # to BLACK — near-invisible on the dark palette (#114).
            icon_lbl.setPixmap(
                svg_pixmap_path(icon_path, color=icon_color, size=26))
        elif lucide is not None:
            from aglaia.gui.theme import lucide_pixmap
            icon_lbl.setPixmap(_logical(
                lucide_pixmap(lucide, color=icon_color, size=lucide_size)))
        h.addWidget(icon_lbl)

        name_lbl = QLabel(name)
        name_lbl.setWordWrap(True)
        name_color = COLOR_PRIMARY if accent else COLOR_FONT_PRIMARY
        name_lbl.setStyleSheet(
            f"color: {name_color}; font-size: 12px; font-weight: 600;"
            "background: transparent; border: none;")
        text = QVBoxLayout()
        text.setSpacing(1)
        text.addWidget(name_lbl)
        if note:
            note_lbl = QLabel(note)
            note_lbl.setWordWrap(True)
            note_lbl.setStyleSheet(
                f"color: {COLOR_PRIMARY}; font-size: 10px;"
                "background: transparent; border: none;")
            text.addWidget(note_lbl)
        h.addLayout(text, 1)  # fill width in the vertical list
        self._apply_style()

    def key(self) -> str:
        return self._key

    def set_selected(self, on: bool) -> None:
        if on != self._selected:
            self._selected = on
            self._apply_style()

    def _apply_style(self) -> None:
        if self._accent:
            border, bg, bw = COLOR_PRIMARY_BORDER_STRONG, COLOR_PRIMARY_BG_SOFT, "1px"
        elif self._selected:
            border, bg = COLOR_PRIMARY, COLOR_PRIMARY_BG_SOFT
            bw = "1.5px"
        else:
            border, bg = COLOR_OUTLINE_FAINT, COLOR_BG_OVERLAY_SOFT
            bw = "1px"
        self.setStyleSheet(
            "QFrame#ModeCard {"
            f"  background: {bg};"
            f"  border: {bw} solid {border};"
            "  border-radius: 10px;"
            "}"
            "QFrame#ModeCard:hover { border-color: " + COLOR_PRIMARY + "; }"
        )

    def mousePressEvent(self, event):  # noqa: N802 (Qt override)
        self.clicked.emit(self._key)
        super().mousePressEvent(event)


class ModePickerPanel(QWidget):
    """"What are you scanning?": the choices on the left, the selected one
    explained on the right. The pipeline's steps are one plain line; the
    list with every setting opens on demand."""

    pipelineChanged = Signal(str, object)  # (yaml_text, Path|None)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cards: dict[str, _ModeCard] = {}
        self._current_key: Optional[str] = None
        self._yaml: str = ""
        self._path: Optional[Path] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        question = QLabel(self.tr("What are you scanning?"))
        question.setStyleSheet(
            f"color: {COLOR_FONT_PRIMARY}; font-size: 14px; font-weight: 600;")
        root.addWidget(question)

        # Two columns: [mode list] [the selected mode].
        body = QHBoxLayout()
        body.setSpacing(14)

        # ── col 1: vertical mode list (scrolls when it overflows) ──────
        self._list_scroll = QScrollArea()
        self._list_scroll.setWidgetResizable(True)
        self._list_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._list_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._list_scroll.setFixedWidth(210)
        self._list_host = QWidget()
        self._list = QVBoxLayout(self._list_host)
        self._list.setContentsMargins(2, 2, 2, 2)
        self._list.setSpacing(8)
        self._list.addStretch(1)
        self._list_scroll.setWidget(self._list_host)
        body.addWidget(self._list_scroll)

        group = QFrame()
        group.setObjectName("PipelineGroup")
        group.setStyleSheet(
            "QFrame#PipelineGroup {"
            f"  background: {COLOR_BG_HINT};"
            f"  border: 1px solid {COLOR_OUTLINE_SUBTLE};"
            "  border-radius: 12px;"
            "}"
            "QFrame#PipelineGroup QLabel { background: transparent; }"
        )
        g = QVBoxLayout(group)
        g.setContentsMargins(16, 14, 16, 14)
        g.setSpacing(12)

        head = QHBoxLayout()
        head.setSpacing(16)
        self._big_icon = QLabel()
        self._big_icon.setFixedSize(96, 96)
        self._big_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        head.addWidget(self._big_icon, 0, Qt.AlignmentFlag.AlignTop)
        words = QVBoxLayout()
        words.setSpacing(6)
        self._title = QLabel()
        self._title.setWordWrap(True)
        self._title.setStyleSheet(
            f"color: {COLOR_FONT_PRIMARY}; font-size: 15px; font-weight: 700;")
        words.addWidget(self._title)
        self._blurb = QLabel()
        self._blurb.setWordWrap(True)
        self._blurb.setStyleSheet(f"color: {COLOR_FONT_MUTED}; font-size: 13px;")
        words.addWidget(self._blurb)
        words.addStretch(1)
        head.addLayout(words, 1)
        g.addLayout(head)

        self._summary = QLabel()
        self._summary.setWordWrap(True)
        self._summary.setTextFormat(Qt.TextFormat.RichText)
        self._summary.setStyleSheet(
            f"color: {COLOR_FONT_PRIMARY}; font-size: 13px;")
        g.addWidget(self._summary)

        buttons = QHBoxLayout()
        self._details_btn = QPushButton(self.tr("Show details"))
        self._details_btn.setCheckable(True)
        self._details_btn.toggled.connect(self._show_details)
        buttons.addWidget(self._details_btn)
        self._props_btn = QPushButton(self.tr("Customize…"))
        self._props_btn.setToolTip(self.tr("Change the steps and their settings"))
        self._props_btn.clicked.connect(self._open_properties)
        buttons.addWidget(self._props_btn)
        buttons.addStretch(1)
        g.addLayout(buttons)

        self._steps = PipelineStepsOutline()
        self._steps.hide()
        g.addWidget(self._steps, 1)
        self._spare = QWidget()  # takes the outline's room while it is hidden
        self._spare.setStyleSheet("background: transparent;")
        g.addWidget(self._spare, 1)

        body.addWidget(group, 1)
        root.addLayout(body, 1)

        self._rebuild_strip()

    # ── public ─────────────────────────────────────────────────────────
    def current_yaml(self) -> str:
        return self._yaml

    def current_path(self) -> Optional[Path]:
        return self._path

    # ── strip construction ─────────────────────────────────────────────
    def _rebuild_strip(self, select_key: Optional[str] = None) -> None:
        # remember selection
        select_key = select_key or self._current_key or _default_key()
        while self._list.count() > 1:  # keep trailing stretch
            item = self._list.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._cards.clear()

        for m in modes():
            if not m.more:
                self._add_mode(m)

        for name, p in _own_pipelines():
            self._add_card(f"file:{p.name}", name, None, p, lucide="layers")

        more = [m for m in modes() if m.more]
        for m in more:
            self._add_mode(m)
        self._more_keys = [m.key for m in more]
        self._more_card = _ModeCard("", self.tr("More…"), None,
                                    lucide="chevron-down", lucide_size=15)
        self._more_card.clicked.connect(lambda *_: self._show_more())
        self._list.insertWidget(self._list.count() - 1, self._more_card)
        for k in self._more_keys:
            self._cards[k].hide()

        # trailing "+ Custom" card
        new_card = _ModeCard(_NEW_KEY, self.tr("Custom…"), None, lucide="plus",
                             lucide_size=15, accent=True)
        new_card.clicked.connect(lambda *_: self._on_new())
        self._cards[_NEW_KEY] = new_card
        self._list.insertWidget(self._list.count() - 1, new_card)

        # (re)select
        keys = [k for k in self._cards if k != _NEW_KEY]
        if select_key not in keys:
            select_key = keys[0] if keys else None
        if select_key is not None:
            self._select(select_key)

    def _show_more(self) -> None:
        for k in self._more_keys:
            self._cards[k].show()
        self._more_card.hide()

    def _show_details(self, on: bool) -> None:
        self._steps.setVisible(on)
        self._spare.setVisible(not on)
        self._details_btn.setText(
            self.tr("Hide details") if on else self.tr("Show details"))

    def _add_mode(self, m: PipelineMode) -> None:
        self._add_card(m.key, _mode_text(m.name), m.icon_path(),
                       pipelines_dir() / m.pipeline, note=_mode_text(m.note))

    def _add_card(self, key: str, name: str, icon_path: Optional[Path],
                  path: Path, *, lucide: Optional[str] = None,
                  note: str = "") -> None:
        newer, how = newer_version_note(path)
        card = _ModeCard(key, name, icon_path, lucide=lucide,
                         note="\n".join(filter(None, (note, newer))))
        card.setToolTip(how)
        card.clicked.connect(self._select)
        card._path = path  # type: ignore[attr-defined]
        self._cards[key] = card
        self._list.insertWidget(self._list.count() - 1, card)

    # ── selection ──────────────────────────────────────────────────────
    def _select(self, key: str, yaml_text: Optional[str] = None) -> None:
        """Select a card. Its YAML comes from its file, unless `yaml_text`
        is given: an edit applied without saving is not in the file, and
        reloading it there threw the edit away (#188)."""
        if key == _NEW_KEY or key not in self._cards:
            return
        self._current_key = key
        if key in self._more_keys:
            self._show_more()
        for k, c in self._cards.items():
            c.set_selected(k == key)
        path: Path = getattr(self._cards[key], "_path")
        try:
            self._yaml = yaml_text if yaml_text is not None else load_yaml_text(path)
            self._path = path
        except OSError:
            return
        self._update_detail(key, path)
        self.pipelineChanged.emit(self._yaml, path)

    def _update_detail(self, key: str, path: Path) -> None:
        mode: Optional[PipelineMode] = mode_for_pipeline(path.name)
        # big icon
        icon_path = mode.icon_path() if mode else None
        if icon_path is not None:
            from aglaia.gui.theme import svg_pixmap_path
            # The hero image: palette text colour, so it reads in both themes.
            self._big_icon.setPixmap(
                svg_pixmap_path(icon_path, color=COLOR_FONT_PRIMARY, size=96))
        else:
            from aglaia.gui.theme import lucide_pixmap
            self._big_icon.setPixmap(_logical(
                lucide_pixmap("layers", color=COLOR_FONT_MUTED, size=72)))
        # blurb
        if mode is not None:
            self._title.setText(_mode_text(mode.name))
            self._blurb.setText(_mode_text(mode.description))
        else:
            try:
                nm = parse_yaml(self._yaml).get("name") or path.stem
            except Exception:
                nm = path.stem
            self._title.setText(str(nm))
            self._blurb.setText(self.tr("Your own processing steps."))
        # steps
        try:
            doc = parse_yaml(self._yaml)
        except Exception:
            doc = {}
        self._steps.set_pipeline(doc)
        self._summary.setText(_summary_line(doc))

    # ── editor hooks ────────────────────────────────────────────────────
    def _open_properties(self) -> None:
        dlg = PipelineEditorDialog(
            initial_yaml=self._yaml, parent=self,
            allow_reprocess=False, title=self.tr("Edit pipeline"))
        if dlg.exec() == QDialog.DialogCode.Accepted:
            edited = dlg.yaml_text()
            name = (parse_yaml(edited).get("name") or "").strip()
            # A Save-as creates a new yaml in PIPELINES_DIR — rebuild + try
            # to reselect it; otherwise just refresh the current detail.
            # The rebuild reselects from the files, and Apply does not write
            # one: the edit is kept aside and handed back (#188).
            self._rebuild_strip()
            self._yaml = edited
            for k, c in self._cards.items():
                p = getattr(c, "_path", None)
                if p is not None and name and parse_yaml_name(p) == name:
                    self._select(k, yaml_text=edited)
                    break
            else:
                if self._current_key:
                    self._update_detail(self._current_key, self._path or Path())
                self.pipelineChanged.emit(self._yaml, self._path)

    def _on_new(self) -> None:
        dlg = PipelineEditorDialog(
            initial_yaml=self._yaml, parent=self,
            allow_reprocess=False, title=self.tr("New pipeline"))
        if dlg.exec() == QDialog.DialogCode.Accepted:
            new_yaml = dlg.yaml_text()
            name = (parse_yaml(new_yaml).get("name") or "").strip()
            self._rebuild_strip()
            for k, c in self._cards.items():
                p = getattr(c, "_path", None)
                if p is not None and name and parse_yaml_name(p) == name:
                    self._select(k)
                    break


def parse_yaml_name(path: Path) -> str:
    try:
        return (parse_yaml(path.read_text(encoding="utf-8")).get("name") or path.stem).strip()
    except OSError:
        return path.stem
