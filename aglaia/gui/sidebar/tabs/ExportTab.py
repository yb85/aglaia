# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Export sidebar tab.

Three format cards — PDF / Markdown / Slim Aglaïa project. The user
picks one, optionally tweaks its inline knobs, and clicks the single
``Export`` button below. PDF is the default selection.

The PDF options (``pdf_options``: one widget, shown in the selected card when
it produces a PDF — the PDF card, the OCR textpack card, or a destination fed
PDF / textpack, #234) carry three toggles:

* ``Use JBIG2 for monochrome`` — 1-bit pages encoded with JBIG2 (≈30%
  smaller than G4). Off → G4 fallback.
* ``Add invisible OCR text layer`` — only enabled when at least one
  branch has a fresh OCR run. MainWindow flips ``chk_ocr_layer`` via
  ``set_ocr_layer_available()`` whenever OCR state changes.
* ``Match page size`` (#225) — one page size for the whole book, each
  image placed inside it; reveals an exclude list and the vertical /
  horizontal alignment. An exclude list that does not parse disables
  Export. ``match_page_options()`` hands the choice to the exporter.
  ``Inspect…`` (#228) opens `PageSizeInspector` — width × height of every
  page, click to exclude — on the pages the host supplies through
  ``set_pages_provider``.

The Markdown card is disabled until OCR data is available; MainWindow
calls ``set_markdown_available()`` whenever OCR runs land. While both are
disabled, ``lbl_ocr_hint`` says why and what to do about it — a greyed-out
control with no reason given reads as a broken app.

MainWindow wires the single export click handler on ``btn_export`` and
reads the picked format via ``format_group.current_key()``. Compression
hint comes from ``chk_jbig2.isChecked()``.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from aglaia.gui.colors import (
    COLOR_FONT_DIM,
    COLOR_FONT_INVERSE,
    COLOR_FONT_PLACEHOLDER,
    COLOR_PRIMARY,
    COLOR_PRIMARY_HOVER,
)
from aglaia.gui.sidebar.widgets import (
    BusyOverlay, RadioCardGroup, ToggleSwitch,
)


_PRIMARY_BTN_QSS = f"""
QPushButton {{
    background-color: {COLOR_PRIMARY}; color: {COLOR_FONT_INVERSE};
    border-radius: 4px; padding: 8px; font-weight: bold;
}}
QPushButton:hover {{ background-color: {COLOR_PRIMARY_HOVER}; }}
QPushButton:disabled {{ background-color: {COLOR_FONT_DIM}; color: {COLOR_FONT_PLACEHOLDER}; }}
"""


#: Export formats Aglaïa produces and can hand to a destination plugin.
_FORMATS = ("pdf", "md", "textpack")


def jbig2_available() -> bool:
    """Probe the encoder itself, not the package: the repo's `aglaia_jbig2/`
    crate directory is a namespace-package false positive."""
    try:
        from aglaia_jbig2 import encode_page_lossless  # noqa: F401
    except Exception:
        return False
    return True


def _pdf_default(key: str, fallback: bool) -> bool:
    from aglaia.app_data import db as cfg
    try:
        with cfg.session() as conn:
            return bool(cfg.get(conn, key, fallback))
    except Exception:
        return fallback


class ExportTab(QWidget):
    """Format-cards picker + single Export button."""

    #: A destination that is not configured yet: open its settings.
    destination_settings_requested = Signal(str)
    #: (node_id, label) — a right-clicked page of the Inspect plot (#233).
    inspect_page_requested = Signal(int, str)


    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        #: destination name -> its format combo (None when it takes only one)
        self._dest_formats: dict[str, Optional[QComboBox]] = {}
        #: card key -> the layout that hosts `pdf_options` when that card is
        #: selected and produces a PDF (#234)
        self._pdf_hosts: dict[str, QVBoxLayout] = {}
        # A send takes as long as the far end takes — a 45 MB PDF over SMTP,
        # or a calibre server on a laptop that has gone to sleep. A button
        # that does nothing visible for forty seconds reads as a broken
        # button, so say what is happening while it happens. Same overlay the
        # OCR tab uses, so "something is running" looks the same everywhere.
        self._busy_overlay = BusyOverlay(self)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)

        title = QLabel(self.tr("Export"))
        title.setObjectName("SectionTitle")
        outer.addWidget(title)

        outer.addWidget(self._field_label(self.tr("Format")))

        self.format_group = RadioCardGroup()
        outer.addWidget(self.format_group)

        # ── PDF options: one widget, shown in whichever selected card
        # produces a PDF — the PDF card, the OCR textpack card, or a
        # destination exporting PDF / textpack (#234). Moved, never copied:
        # one set of controls, one state (`_place_pdf_options`).
        self.pdf_options = QWidget()
        pdf_extras_l = QVBoxLayout(self.pdf_options)
        pdf_extras_l.setContentsMargins(0, 0, 0, 0)
        pdf_extras_l.setSpacing(4)

        self.chk_jbig2 = ToggleSwitch(self.tr("Use JBIG2 for monochrome"))
        # Only offer JBIG2 when its encoder is actually built. Unavailable →
        # disabled + OFF (so export uses G4); no silent fallback surprise.
        _jbig2_ok = jbig2_available()
        self._pdf_defaults = self._read_pdf_defaults()
        self.chk_jbig2.setChecked(_jbig2_ok and self._pdf_defaults[0])
        self.chk_jbig2.setEnabled(_jbig2_ok)
        self.chk_jbig2.setToolTip(
            self.tr(
                "1-bit pages: encode with JBIG2 (≈30% smaller than G4)."
            # No build instructions: whoever installed the app cannot run
            # maturin, and whoever can already knows how. Say what they get
            # instead, since G4 is a perfectly good outcome.
            ) if _jbig2_ok else self.tr(
                "The JBIG2 encoder is not available in this build. "
                "1-bit pages use CCITT G4 instead, which is slightly larger."
            )
        )
        pdf_extras_l.addWidget(self.chk_jbig2)

        self.chk_ocr_layer = ToggleSwitch(self.tr("Add invisible OCR text layer"))
        self.chk_ocr_layer.setChecked(False)
        self.chk_ocr_layer.setEnabled(False)
        self.chk_ocr_layer.setToolTip(
            self.tr(
                "Overlay the OCR result as selectable, invisible text on top "
                "of each page. Enabled once OCR has been run."
            )
        )
        pdf_extras_l.addWidget(self.chk_ocr_layer)

        self._build_match_page(pdf_extras_l)

        self.format_group.add_card(
            "pdf", self.tr("PDF"),
            self.tr("Searchable PDF with optional OCR text layer."),
            icon_name="filetype-pdf",
            extras=self._pdf_host("pdf"),
        )
        self._pdf_hosts["pdf"].addWidget(self.pdf_options)

        # ── Markdown card — disabled until OCR data lands ──────────
        # Post-processing knobs for Mistral OCR output (applied at export
        # time, from the stored raw page — no re-OCR needed to change them).
        md_extras = QWidget()
        md_extras_l = QVBoxLayout(md_extras)
        md_extras_l.setContentsMargins(0, 4, 0, 0)
        md_extras_l.setSpacing(4)

        from aglaia.app_data import db as _cfg
        try:
            with _cfg.session() as _c:
                _fn = str(_cfg.get(_c, _cfg.KEY_MISTRAL_FOOTNOTES, "numeric"))
                _hdr = bool(_cfg.get(_c, _cfg.KEY_MISTRAL_HEADERS, True))
        except Exception:
            _fn, _hdr = "numeric", True

        _fn_row = QHBoxLayout()
        _fn_row.setSpacing(6)
        self.chk_footnotes = ToggleSwitch(self.tr("Convert footnotes"))
        self.chk_footnotes.setChecked(_fn in ("numeric", "alphabetic"))
        self.chk_footnotes.setToolTip(self.tr(
            "Footnote refs (LaTeX $^{N}$, Unicode ⁹⁸, or (N)) → GFM [^N]; "
            "line-start entries → [^N]:. Footnote definitions in the extracted "
            "footer are lifted out as real footnotes."))
        self.chk_footnotes.toggled.connect(self._on_footnotes_toggled)
        _fn_row.addWidget(self.chk_footnotes)
        self.combo_footnote_style = QComboBox()
        self.combo_footnote_style.addItems(["numeric", "alphabetic"])
        self.combo_footnote_style.setCurrentText(
            _fn if _fn in ("numeric", "alphabetic") else "numeric")
        self.combo_footnote_style.setEnabled(self.chk_footnotes.isChecked())
        self.combo_footnote_style.setStyleSheet(
            f"color: {COLOR_FONT_DIM}; font-size: 10px;")
        self.combo_footnote_style.currentTextChanged.connect(
            self._on_footnote_style_changed)
        _fn_row.addWidget(self.combo_footnote_style)
        _fn_row.addStretch(1)
        md_extras_l.addLayout(_fn_row)

        self.chk_wrap_hf = ToggleSwitch(self.tr("Wrap headers / footers"))
        self.chk_wrap_hf.setChecked(_hdr)
        self.chk_wrap_hf.setToolTip(self.tr(
            "Wrap the page's running head / page number in <header>/<footer> "
            "tags. Off → keep them as plain inline text. Either way the text "
            "is preserved."))
        self.chk_wrap_hf.toggled.connect(self._on_wrap_hf_toggled)
        md_extras_l.addWidget(self.chk_wrap_hf)

        self.format_group.add_card(
            "markdown", self.tr("Markdown"),
            self.tr("Plain text extracted from OCR. Needs an OCR run."),
            icon_name="markdown",
            enabled=False,
            extras=md_extras,
        )

        # ── OCR textpack card — PDF + Markdown + OCR metadata (#148) ──
        # One archive for corpus: the searchable PDF, its text page by page,
        # and the raw OCR response. Uses the PDF card's JBIG2 choice and the
        # OCR-layer selector below. Needs OCR, like Markdown.
        self.format_group.add_card(
            "textpack", self.tr("OCR textpack"),
            self.tr("Searchable PDF, Markdown and OCR metadata in one "
                    "archive. Needs an OCR run."),
            icon_name="compression",
            enabled=False,
            extras=self._pdf_host("textpack"),
        )

        # ── Slim project card ──────────────────────────────────────
        self.format_group.add_card(
            "slim", self.tr("Slim Aglaïa project"),
            self.tr("Pruned project DB — raw + chosen layout only."),
            icon_name="compression",
        )

        self.format_group.currentChanged.connect(self._place_pdf_options)
        self.format_group.set_current_key("pdf")
        self.refresh_destinations()

        # ── Why-is-this-greyed-out hint ────────────────────────────
        # The Markdown card and the PDF OCR-layer toggle both go dead
        # without an OCR run, and a disabled control with no explanation
        # reads as a bug. Shown only while OCR is missing; hidden the
        # moment a layer exists (see `_set_ocr_hint`).
        self.lbl_ocr_hint = QLabel(self.tr(
            "Run OCR to enable Markdown export and the PDF text layer. "
            "A batched cloud OCR only counts once its result is downloaded "
            "— hit “Check result” in the OCR tab."
        ))
        self.lbl_ocr_hint.setWordWrap(True)
        self.lbl_ocr_hint.setStyleSheet(
            f"color: {COLOR_FONT_DIM}; font-size: 11px; padding: 2px 0 4px 0;")
        outer.addWidget(self.lbl_ocr_hint)

        # ── OCR-layer selector — which engine's OCR to export ──────
        # Applies to BOTH the PDF text layer and Markdown. Hidden until at
        # least one OCR layer exists; "Latest" = the most recent layer (the
        # back-compat default). MainWindow fills it via `set_ocr_layers`.
        self._ocr_layer_row = QWidget()
        _ocr_row = QHBoxLayout(self._ocr_layer_row)
        _ocr_row.setContentsMargins(0, 4, 0, 0)
        _ocr_row.setSpacing(6)
        _ocr_row.addWidget(self._field_label(self.tr("OCR layer")))
        self.combo_ocr_layer = QComboBox()
        self.combo_ocr_layer.setToolTip(self.tr(
            "Which engine's OCR layer to export (PDF text layer + Markdown). "
            "'Latest' uses the most recently generated layer."
        ))
        _ocr_row.addWidget(self.combo_ocr_layer, 1)
        self._ocr_layer_row.setVisible(False)
        outer.addWidget(self._ocr_layer_row)

        # ── Single Export button ───────────────────────────────────
        self.btn_export = QPushButton(self.tr("Export"))
        self.btn_export.setStyleSheet(_PRIMARY_BTN_QSS)
        self.btn_export.setSizePolicy(QSizePolicy.Policy.Expanding,
                                       QSizePolicy.Policy.Fixed)
        try:
            from aglaia.gui.theme import icon as _icon
            self.btn_export.setIcon(_icon("export", color=COLOR_FONT_INVERSE, size=14))
        except Exception:
            pass
        outer.addWidget(self.btn_export)

        # Character-width normalisation — pipeline-controlled visibility.
        self.chk_norm_widths = QCheckBox(self.tr("Normalize character width"))
        self.chk_norm_widths.setStyleSheet(
            f"padding: 6px; font-weight: bold; color: {COLOR_PRIMARY};"
        )
        self.chk_norm_widths.setVisible(False)
        outer.addWidget(self.chk_norm_widths)

        outer.addStretch(1)

    # ── Match page size (#225) ─────────────────────────────────────
    def _build_match_page(self, into: QVBoxLayout) -> None:
        from aglaia.app_data import db as cfg
        try:
            with cfg.session() as c:
                saved = dict(cfg.get(c, cfg.KEY_PDF_MATCH_PAGE, {}) or {})
        except Exception:
            saved = {}

        self.chk_match_page = ToggleSwitch(self.tr("Match page size"))
        self.chk_match_page.setToolTip(self.tr(
            "Give every page the same size — the largest width and the "
            "largest height of the book — and place each image inside it. "
            "No pixel is added: the images are unchanged."))
        into.addWidget(self.chk_match_page)

        self._match_box = QWidget()
        box = QVBoxLayout(self._match_box)
        box.setContentsMargins(16, 0, 0, 0)
        box.setSpacing(4)

        self.edit_match_exclude = QLineEdit()
        # Gray example text, gone on focus: the labels the scan list shows.
        self.edit_match_exclude.setPlaceholderText("11a, 22, 34b, 40b-45a")
        self.edit_match_exclude.setToolTip(self.tr(
            "Pages that keep their own size (a plate, a fold-out): scan "
            "number plus page letter, as in the scan list. A bare number is "
            "every page of that scan; x-y is a range in reading order."))
        self.edit_match_exclude.textChanged.connect(self._on_match_changed)
        exc_row = QHBoxLayout()
        exc_row.setSpacing(6)
        exc_row.addWidget(self._field_label(self.tr("Exclude")))
        exc_row.addWidget(self.edit_match_exclude, 1)
        # #228: the page sizes as a plot, click to exclude. Needs the
        # project's pages, which the host supplies (`set_pages_provider`).
        self.btn_match_inspect = QPushButton(self.tr("Inspect…"))
        self.btn_match_inspect.setToolTip(self.tr(
            "Plot every page's width × height and click the outliers to "
            "exclude them."))
        self.btn_match_inspect.setStyleSheet("font-size: 10px; padding: 2px 8px;")
        self.btn_match_inspect.clicked.connect(self.open_inspector)
        exc_row.addWidget(self.btn_match_inspect)
        box.addLayout(exc_row)
        self._pages_provider = None
        self._blob_provider = None
        self.inspector = None

        from aglaia.gui.colors import COLOR_ERROR
        self.lbl_match_error = QLabel("")
        self.lbl_match_error.setWordWrap(True)
        self.lbl_match_error.setStyleSheet(
            f"color: {COLOR_ERROR}; font-size: 10px;")
        self.lbl_match_error.setVisible(False)
        box.addWidget(self.lbl_match_error)

        def _combo(items, current):
            c = QComboBox()
            for key, text in items:
                c.addItem(text, key)
            i = c.findData(current)
            c.setCurrentIndex(max(0, i))
            c.setStyleSheet(f"color: {COLOR_FONT_DIM}; font-size: 10px;")
            c.currentIndexChanged.connect(self._on_match_changed)
            return c

        self.combo_match_valign = _combo(
            [("auto", self.tr("Auto")), ("top", self.tr("Top")),
             ("center", self.tr("Center")), ("bottom", self.tr("Bottom"))],
            saved.get("valign", "auto"))
        self.combo_match_valign.setToolTip(self.tr(
            "Where each image sits vertically on the page. Auto lines the "
            "text blocks up from page to page."))
        self.combo_match_halign = _combo(
            [("left", self.tr("Left")), ("center", self.tr("Center")),
             ("right", self.tr("Right"))],
            saved.get("halign", "center"))
        al_row = QHBoxLayout()
        al_row.setSpacing(6)
        al_row.addWidget(self._field_label(self.tr("Vertical")))
        al_row.addWidget(self.combo_match_valign, 1)
        al_row.addWidget(self._field_label(self.tr("Horizontal")))
        al_row.addWidget(self.combo_match_halign, 1)
        box.addLayout(al_row)
        into.addWidget(self._match_box)

        self.chk_match_page.setChecked(bool(saved.get("on", False)))
        self._match_box.setVisible(self.chk_match_page.isChecked())
        self.chk_match_page.toggled.connect(self._on_match_toggled)
        self._busy = False

    def _on_match_toggled(self, on: bool) -> None:
        self._match_box.setVisible(on)
        self._on_match_changed()

    def match_page_error(self) -> str:
        """Why the exclude list is refused, or "" when it parses (or the
        toggle is off)."""
        if not self.chk_match_page.isChecked():
            return ""
        from aglaia.workers.page_geometry import ExcludeListError, parse_exclude
        try:
            parse_exclude(self.edit_match_exclude.text())
        except ExcludeListError as e:
            return self.exclude_error_text(e)
        return ""

    def exclude_error_text(self, err) -> str:
        """An `ExcludeListError` in the user's language. The error carries a
        code and its values; the CLI prints its English `str()`."""
        msgs = {
            "not_label": self.tr("not a page label: “{entry}”"),
            "not_range": self.tr("not a page range: “{entry}”"),
            "no_page": self.tr("no exported page {label}"),
            "backwards": self.tr("range {lo}-{hi} runs backwards"),
        }
        tpl = msgs.get(getattr(err, "code", ""))
        if tpl is None:
            return str(err)
        try:
            return tpl.format(**err.params)
        except (KeyError, IndexError):
            return str(err)

    # ── Inspect page sizes (#228) ─────────────────────────────────
    def set_pages_provider(self, provider, blob=None) -> None:
        """`provider()` → the export rows (`PDFprocessor._select_export_rows`
        shape: width, height, dpi, scan_idx, branch_path), or None when no
        project is open. A row's image bytes come from its ``blob`` key, else
        from `blob(row)` — fetched only for the page under the mouse."""
        self._pages_provider = provider
        self._blob_provider = blob

    def _row_blob(self, row):
        if "blob" in row.keys() and row["blob"] is not None:
            return bytes(row["blob"])
        return self._blob_provider(row) if self._blob_provider else None

    def open_inspector(self) -> None:
        from aglaia.gui.PageSizeInspector import PageSizeInspector
        from aglaia.workers.page_geometry import page_points
        rows = list(self._pages_provider() or []) if self._pages_provider else []
        if not rows:
            self.lbl_match_error.setText(self.tr("No page to inspect yet."))
            self.lbl_match_error.setVisible(True)
            return
        sizes = []
        for r in rows:
            dpi = float(r["dpi"] or 0) or 300.0
            sizes.append(((int(r["scan_idx"]), str(r["branch_path"] or "")),
                          72.0 * float(r["width"]) / dpi,
                          72.0 * float(r["height"]) / dpi))
        dlg = PageSizeInspector(
            page_points(sizes), self.edit_match_exclude.text(),
            lambda i: self._row_blob(rows[i]), self)
        dlg.exclude_changed.connect(self.edit_match_exclude.setText)
        points = dlg.points
        dlg.inspect_requested.connect(
            lambda i: self.inspect_page_requested.emit(
                int(rows[i]["node_id"]), points[i].label))
        self.inspector = dlg
        dlg.open()

    def _on_match_changed(self, *_args) -> None:
        err = self.match_page_error()
        self.btn_match_inspect.setEnabled(not err)
        self.lbl_match_error.setText(
            self.tr("Exclude list: {err}").format(err=err) if err else "")
        self.lbl_match_error.setVisible(bool(err))
        self._refresh_export_enabled()
        from aglaia.app_data import db as cfg
        self._set_cfg(cfg.KEY_PDF_MATCH_PAGE, {
            "on": self.chk_match_page.isChecked(),
            "valign": self.combo_match_valign.currentData(),
            "halign": self.combo_match_halign.currentData(),
        })

    def _refresh_export_enabled(self) -> None:
        self.btn_export.setEnabled(not self._busy and not self.match_page_error())

    def match_page_options(self):
        """The PDF card's match-page-size choice as a
        `page_geometry.MatchPageSize`, or None when the toggle is off."""
        if not self.chk_match_page.isChecked() or self.match_page_error():
            return None
        from aglaia.workers.page_geometry import MatchPageSize
        return MatchPageSize(
            exclude=self.edit_match_exclude.text(),
            valign=str(self.combo_match_valign.currentData()),
            halign=str(self.combo_match_halign.currentData()))

    @staticmethod
    def _field_label(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("FieldLabel")
        return lbl

    # ── Markdown post-processing toggles (persisted to config) ──────
    @staticmethod
    def _set_cfg(key: str, value) -> None:
        from aglaia.app_data import db as cfg
        try:
            with cfg.session() as conn:
                cfg.set(conn, key, value)
                conn.commit()
        except Exception:
            pass

    def _on_footnotes_toggled(self, on: bool) -> None:
        from aglaia.app_data import db as cfg
        self.combo_footnote_style.setEnabled(on)
        self._set_cfg(cfg.KEY_MISTRAL_FOOTNOTES,
                      self.combo_footnote_style.currentText() if on else "off")

    def _on_footnote_style_changed(self, style: str) -> None:
        from aglaia.app_data import db as cfg
        if self.chk_footnotes.isChecked():
            self._set_cfg(cfg.KEY_MISTRAL_FOOTNOTES, style)

    def _on_wrap_hf_toggled(self, on: bool) -> None:
        from aglaia.app_data import db as cfg
        self._set_cfg(cfg.KEY_MISTRAL_HEADERS, bool(on))

    # ── MainWindow-facing API ──────────────────────────────────────

    def _set_ocr_hint(self, available: bool) -> None:
        """Show the hint only while the OCR-gated controls are disabled."""
        self.lbl_ocr_hint.setVisible(not available)

    def set_markdown_available(self, available: bool) -> None:
        """Toggle Markdown card. When the active selection was Markdown
        and it just became unavailable, fall back to PDF."""
        self.format_group.set_card_enabled("markdown", available)
        self.format_group.set_card_enabled("textpack", available)
        if not available and self.format_group.current_key() in (
                "markdown", "textpack"):
            self.format_group.set_current_key("pdf")
            self._place_pdf_options()   # set_current_key does not emit
        self._set_ocr_hint(available)

    def set_ocr_layer_available(self, available: bool) -> None:
        """OCR layer checkbox lives inside the PDF card. When it becomes
        available, it takes the value chosen in Settings (on by default)."""
        was_enabled = self.chk_ocr_layer.isEnabled()
        self.chk_ocr_layer.setEnabled(available)
        self._set_ocr_hint(available)
        if not available:
            self.chk_ocr_layer.setChecked(False)
        elif not was_enabled:
            self.chk_ocr_layer.setChecked(self._pdf_defaults[1])

    @staticmethod
    def _read_pdf_defaults() -> tuple[bool, bool]:
        from aglaia.app_data import db as cfg
        return (_pdf_default(cfg.KEY_PDF_JBIG2, False),
                _pdf_default(cfg.KEY_PDF_OCR_LAYER, True))

    def apply_pdf_defaults(self) -> None:
        """After a change in Settings. A default that did not change leaves
        the choice made in this tab alone."""
        old, new = self._pdf_defaults, self._read_pdf_defaults()
        self._pdf_defaults = new
        if new[0] != old[0] and self.chk_jbig2.isEnabled():
            self.chk_jbig2.setChecked(new[0])
        if new[1] != old[1] and self.chk_ocr_layer.isEnabled():
            self.chk_ocr_layer.setChecked(new[1])

    def set_ocr_layers(self, layers) -> None:
        """Populate the OCR-layer selector from `OcrRepo.available_ocr_layers()`
        rows (latest-generated first). Hidden when there are none. Preserves the
        current selection if that engine is still present."""
        prev = self.combo_ocr_layer.currentData()
        self.combo_ocr_layer.blockSignals(True)
        self.combo_ocr_layer.clear()
        self.combo_ocr_layer.addItem(self.tr("Latest layer"), None)
        for r in layers or []:
            eng = r["engine"]
            self.combo_ocr_layer.addItem(f"{eng} ({r['n_branches']})", eng)
        if prev is not None:
            i = self.combo_ocr_layer.findData(prev)
            if i >= 0:
                self.combo_ocr_layer.setCurrentIndex(i)
        self.combo_ocr_layer.blockSignals(False)
        self._ocr_layer_row.setVisible(bool(layers))

    def selected_ocr_engine(self) -> Optional[str]:
        """The engine whose OCR layer to export, or None for the latest layer."""
        return self.combo_ocr_layer.currentData()

    # ── export plugins ────────────────────────────────────────────
    #: Card keys for plugin exporters are prefixed so they cannot collide
    #: with a built-in format, and so the host can tell them apart with a
    #: string test instead of a second lookup.
    SEND_PREFIX = "send:"

    def refresh_destinations(self) -> None:
        """Rebuild the exporter cards from the installed plugins.

        An exporter is an exporter: a plugin that puts a finished export
        somewhere gets the same card as PDF and Markdown, in the same list,
        selected the same way, run by the same Export button. It was briefly
        a separate "Send to" strip below the button, which meant two ways to
        start an export and two shapes of control for one idea.

        Cheap and idempotent — called after a plugin is installed or removed,
        so the list never offers something that is no longer there."""
        keep = self.format_group.current_key()
        # The shared PDF options may sit in a destination card about to be
        # deleted: bring them home first, or they go down with it.
        self._pdf_hosts["pdf"].addWidget(self.pdf_options)
        for key in self.format_group.keys():
            if key.startswith(self.SEND_PREFIX):
                self._pdf_hosts.pop(key, None)
                self.format_group.remove_card(key)
        try:
            from aglaia.workers import destinations as _dest
            dests = list(_dest.load_all().values())
        except Exception:
            dests = []
        dests.sort(key=lambda d: (d.display or d.name).lower())
        for d in dests:
            self._add_destination_card(d)
        if keep and not self.format_group.set_current_key(keep):
            self.format_group.set_current_key("pdf")
        self._place_pdf_options()

    def _pdf_host(self, key: str) -> QWidget:
        """An empty extras slot for card `key`, registered as a place the
        shared `pdf_options` can move into."""
        host = QWidget()
        lay = QVBoxLayout(host)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(4)
        self._pdf_hosts[key] = lay
        return host

    def produces_pdf(self, key: Optional[str]) -> bool:
        """Whether exporting card `key` writes a PDF the PDF options shape:
        PDF itself, the textpack (its source.pdf), or a destination fed one
        of those."""
        key = key or ""
        if key in ("pdf", "textpack"):
            return True
        if key.startswith(self.SEND_PREFIX):
            return self.destination_format(
                key[len(self.SEND_PREFIX):]) in ("pdf", "textpack")
        return False

    def _place_pdf_options(self, *_args) -> None:
        """Move the one `pdf_options` widget into the selected card when it
        produces a PDF; hide it otherwise (#234)."""
        key = self.format_group.current_key()
        lay = self._pdf_hosts.get(key or "") if self.produces_pdf(key) else None
        if lay is None:
            self.pdf_options.setVisible(False)
            return
        if self.pdf_options.parentWidget() is not lay.parentWidget():
            lay.addWidget(self.pdf_options)
        self.pdf_options.setVisible(True)

    def _add_destination_card(self, dest) -> None:
        from aglaia.gui.colors import COLOR_ERROR
        missing = dest.missing_settings()
        # What the plugin will actually be handed. Only formats Aglaïa can
        # produce count, so a destination that takes epub and pdf offers pdf
        # and says nothing about epub.
        formats = [f for f in _FORMATS if f in dest.accepts]

        extras = QWidget()
        col = QVBoxLayout(extras)
        col.setContentsMargins(0, 4, 0, 0)
        col.setSpacing(4)

        row = QHBoxLayout()
        row.setSpacing(6)
        combo = None
        if len(formats) > 1:
            row.addWidget(self._field_label(self.tr("Export as")))
            combo = QComboBox()
            for f in formats:
                combo.addItem({"pdf": "PDF", "md": "Markdown",
                               "textpack": self.tr("Textpack")}[f], f)
            combo.setStyleSheet(f"color: {COLOR_FONT_DIM}; font-size: 10px;")
            # A card's extras are a footnote to the card, not a second
            # control of equal weight: at full height this picker read louder
            # than the destination it belongs to.
            combo.setFixedHeight(24)
            # And it must not set the sidebar's width. A combo sizes itself
            # to its longest item by default, so one long label pushed a
            # minimum width through the whole panel and every card was
            # clipped on the right.
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(6)
            combo.setSizePolicy(QSizePolicy.Policy.Ignored,
                                QSizePolicy.Policy.Fixed)
            combo.setToolTip(self.tr("What this destination is given."))
            row.addWidget(combo, 1)
        else:
            row.addStretch(1)
        btn = QPushButton(self.tr("Settings…"))
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet("font-size: 10px; padding: 2px 8px;")
        btn.setFixedHeight(24)
        btn.clicked.connect(
            lambda _=False, n=dest.name: self.destination_settings_requested.emit(n))
        row.addWidget(btn)
        col.addLayout(row)

        if missing:
            # A card that will refuse the moment it is used should say so
            # before it is used, not after the export has already run.
            warn = QLabel(self.tr("Not set up yet — needs {what}.").format(
                what=", ".join(missing)))
            warn.setWordWrap(True)
            warn.setStyleSheet(f"color: {COLOR_ERROR}; font-size: 10px;")
            col.addWidget(warn)

        # Slot for the shared PDF options when this destination is sent a
        # PDF or a textpack (#234).
        col.addWidget(self._pdf_host(f"{self.SEND_PREFIX}{dest.name}"))
        if combo is not None:
            combo.currentIndexChanged.connect(self._place_pdf_options)

        self._dest_formats[dest.name] = combo
        self.format_group.add_card(
            f"{self.SEND_PREFIX}{dest.name}",
            dest.display or dest.name,
            dest.description or "",
            icon_name="upload",
            extras=extras,
        )

    def destination_format(self, name: str) -> str:
        """Which export format the chosen destination card asks for."""
        combo = self._dest_formats.get(name)
        if combo is not None:
            return str(combo.currentData() or "pdf")
        try:
            from aglaia.workers import destinations as _dest
            d = _dest.load_all().get(name)
            for f in _FORMATS:
                if d is not None and f in d.accepts:
                    return f
        except Exception:
            pass
        return "pdf"

    def set_busy(self, caption: str = "") -> None:
        """Show or hide the working overlay. Empty caption = hide."""
        if caption:
            self._busy_overlay.set_caption(caption)
            self._busy_overlay.start()
            self._busy = True
        else:
            self._busy_overlay.stop()
            self._busy = False
        self._refresh_export_enabled()

    def current_format(self) -> Optional[str]:
        return self.format_group.current_key()

    def compression_hint(self) -> str:
        """Returns ``'jbig2'`` or ``'g4'`` based on the toggle."""
        return "jbig2" if self.chk_jbig2.isChecked() else "g4"

    def set_compression(self, profile: str) -> None:
        """Programmatic compression set, used by --auto-run config."""
        self.chk_jbig2.setChecked(profile == "jbig2")
