# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""OCR sidebar tab.

Replaces the old ``OcrFrame`` group box. Engine combo uses
``ComboBoxWithDescription`` (≤2 entries today: Apple Vision + Surya).
Languages reuse the existing ``LanguageTagInput``. Run split-button
and download-prompt button preserve the prior behaviour.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QFont, QPainter
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from aglaia.gui.LanguageTagInput import LanguageTagInput
from aglaia.gui.colors import (
    COLOR_BG,
    COLOR_BG_BUTTON,
    COLOR_BG_BUTTON_HOVER,
    COLOR_BG_BUTTON_PRESSED,
    COLOR_BG_OVERLAY_SOFT,
    COLOR_ERROR,
    COLOR_FONT_DIM,
    COLOR_FONT_INVERSE,
    COLOR_FONT_MUTED,
    COLOR_FONT_ON_BUTTON,
    COLOR_FONT_PRIMARY,
    COLOR_FONT_SECTION_LABEL,
    COLOR_MEDAL_BRONZE,
    COLOR_MEDAL_GOLD,
    COLOR_MEDAL_SILVER,
    COLOR_OUTLINE_BUTTON,
    COLOR_PRIMARY,
    COLOR_SECONDARY_BG_HOVER,
    COLOR_SUCCESS,
    COLOR_WARNING,
    COLOR_SECONDARY_BG_SOFT,
    COLOR_SECONDARY_BORDER,
    qcolor,
)
from aglaia.gui.sidebar.widgets import (
    BusyOverlay as _BusyOverlay, RadioCardGroup,
)


class OcrTab(QWidget):
    """OCR controls — engine + languages + run/download.

    Signals:
      * ``run_requested(engine_name, languages, mode, complement)``
    """

    # engine, languages, mode, complement. ``complement`` is only
    # meaningful for the ``apple_docs`` engine ("surya" / "glm" /
    # "none"); for every other engine it is "".
    run_requested = Signal(str, list, str, str)
    # bool — emitted whenever the user flips the Live-OCR toggle so
    # MainWindow can install / tear down its branch_ready hook.
    live_ocr_toggled = Signal(bool)
    # str — emitted with the new engine key whenever the user picks a
    # different engine in the radio card group. MainWindow uses it to
    # mark all done OCR runs of the OLD engine as stale.
    engine_changed = Signal(str)
    # Mistral batch: the cloud card's pending-state buttons.
    batch_check_requested = Signal()    # "Check result" → poll + import
    batch_cancel_requested = Signal()   # "Cancel" (after confirm)
    jobs_tab_requested = Signal()       # open the Mistral Jobs tab

    MODE_DEFAULT = "default"
    MODE_FORCE = "force"
    MODE_MISSING = "missing"

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)

        title = QLabel(self.tr("OCR"))
        title.setObjectName("SectionTitle")
        outer.addWidget(title)

        engine_label = QLabel(self.tr("Engine"))
        engine_label.setObjectName("FieldLabel")
        outer.addWidget(engine_label)
        outer.addWidget(self._build_badge_legend())
        self.engine_group = RadioCardGroup()
        # Scroll just the engine cards — not the whole tab. The card stack
        # can be tall (5 engines, some with a complement sub-picker); a
        # single tab-wide scrollbar buried the bottom controls (languages,
        # DPI, Run). Capping the card region with its own scrollbar keeps
        # those controls pinned and always visible. `stretch=1` lets it eat
        # the slack space and shrink first when the viewport is short.
        self._cards_scroll = QScrollArea()
        self._cards_scroll.setWidgetResizable(True)
        self._cards_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._cards_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._cards_scroll.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._cards_scroll.setStyleSheet(
            "QScrollArea, QScrollArea > QWidget > QWidget "
            "{ background: transparent; }")
        self._cards_scroll.viewport().setAutoFillBackground(False)
        self.engine_group.setAutoFillBackground(False)
        self._cards_scroll.setWidget(self.engine_group)
        # Keep at least ~1.5 cards visible before scrolling kicks in. No
        # max height — the region is the sole stretch item below, so it
        # grows to fill all free vertical space (pinning the bottom
        # controls to the bottom) and only scrolls when the cards exceed
        # the available room.
        self._cards_scroll.setMinimumHeight(150)
        outer.addWidget(self._cards_scroll, 1)
        # "More…" — six engine cards is a wall, and the answer for almost
        # everyone is one of the first two. The rest fold away behind this.
        self._more_btn = QPushButton()
        self._more_btn.setFlat(True)
        self._more_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._more_btn.setStyleSheet(
            f"QPushButton {{ color: {COLOR_FONT_MUTED}; font-size: 11px; "
            f"border: none; padding: 2px 0 6px 0; text-align: left; }}"
            f"QPushButton:hover {{ color: {COLOR_PRIMARY}; }}")
        self._more_btn.clicked.connect(self._toggle_more_engines)
        outer.addWidget(self._more_btn)
        self._engines_expanded = False
        self._populate_engines()
        # Track the active engine so we can detect REAL switches (the
        # currentChanged signal also fires on initial seed / refresh).
        self._last_engine = self.engine_group.current_key()
        self.engine_group.currentChanged.connect(
            lambda *_: self._on_engine_picked()
        )

        outer.addSpacing(4)
        self._lang_label = QLabel(self.tr("Languages"))
        self._lang_label.setObjectName("FieldLabel")
        outer.addWidget(self._lang_label)
        # Whole-ISO catalogue: the chosen languages drive Apple's recognition,
        # the served VLMs' prompt hint, AND the complement's unexpected-script
        # garbage gate — so it's no longer Apple-only, and not restricted to
        # Vision's supported set. LanguageTagInput's completer is comprehensive
        # and it accepts any valid BCP-47 tag.
        self.lang_input = LanguageTagInput()
        outer.addWidget(self.lang_input)
        # Shown instead of the picker only for cloud engines that auto-detect
        # and ignore the language list (Mistral).
        self._lang_auto = QLabel(self.tr("Auto — detected by the engine"))
        self._lang_auto.setStyleSheet(
            f"color: {COLOR_FONT_DIM}; font-style: italic; padding: 2px 0;")
        self._lang_auto.setVisible(False)
        outer.addWidget(self._lang_auto)
        # Seed visibility now that the picker exists (default engine was
        # already chosen in _populate_engines, before this widget existed).
        self._refresh_language_state()

        outer.addSpacing(4)
        dpi_label = QLabel(self.tr("Resize to (DPI)"))
        dpi_label.setObjectName("FieldLabel")
        outer.addWidget(dpi_label)
        outer.addWidget(self._build_dpi_picker())

        outer.addSpacing(8)  # decouple Run row from Languages chips
        # Live-OCR toggle — when on, MainWindow auto-OCRs each branch
        # after a 10 s grace window once it finishes processing.
        outer.addWidget(self._build_live_ocr_toggle())
        run_row = QHBoxLayout()
        run_row.setSpacing(6)

        self.run_btn = QToolButton()
        self.run_btn.setText(self.tr("Run OCR"))
        self.run_btn.setToolTip(
            self.tr("OCR all branches with missing or stale text")
        )
        self.run_btn.setPopupMode(
            QToolButton.ToolButtonPopupMode.MenuButtonPopup
        )
        self.run_btn.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self.run_btn.setSizePolicy(QSizePolicy.Policy.Expanding,
                                    QSizePolicy.Policy.Fixed)
        self.run_btn.setMinimumHeight(36)
        # Match the sizing of the Pipeline tab's Edit / Force buttons +
        # the Export tab's PDF / Markdown / Slim buttons so every
        # sidebar action button reads the same.
        self.run_btn.setStyleSheet(
            f"QToolButton {{"
            f"  background-color: {COLOR_BG_BUTTON}; color: {COLOR_FONT_ON_BUTTON};"
            f"  border: 1px solid {COLOR_OUTLINE_BUTTON}; border-radius: 6px;"
            f"  padding: 8px 14px; padding-right: 30px;"
            f"  font-weight: bold; font-size: 13px;"
            f"}}"
            f"QToolButton:hover {{ background-color: {COLOR_BG_BUTTON_HOVER}; }}"
            f"QToolButton:pressed {{ background-color: {COLOR_BG_BUTTON_PRESSED}; }}"
            f"QToolButton:disabled {{ background-color: {COLOR_BG}; color: {COLOR_FONT_DIM};"
            f"  border-color: {COLOR_BG_BUTTON_PRESSED}; }}"
            f"QToolButton::menu-button {{"
            f"  subcontrol-origin: padding;"
            f"  subcontrol-position: right center;"
            f"  background: transparent; width: 24px;"
            f"  border: none; border-left: 1px solid {COLOR_OUTLINE_BUTTON};"
            f"}}"
            f"QToolButton::menu-button:hover {{ background-color: {COLOR_BG_OVERLAY_SOFT}; }}"
            f"QToolButton:focus {{ outline: none; }}"
        )
        try:
            from aglaia.gui.theme import icon as _icon
            self.run_btn.setIcon(_icon("scan-text", color=COLOR_FONT_ON_BUTTON, size=16))
        except Exception:
            pass
        self.run_btn.setIconSize(QSize(16, 16))

        menu = QMenu(self.run_btn)
        self._act_force = QAction(self.tr("Force OCR on all"), self)
        self._act_force.setToolTip(
            self.tr("Re-run OCR on every branch, including up-to-date ones")
        )
        self._act_missing = QAction(
            self.tr("Only OCR missing content (keep stale)"), self
        )
        self._act_missing.setToolTip(
            self.tr("Skip branches with any prior OCR, even if stale")
        )
        menu.addAction(self._act_force)
        menu.addAction(self._act_missing)
        self.run_btn.setMenu(menu)

        self.run_btn.clicked.connect(self._on_default_run)
        self._act_force.triggered.connect(self._on_force_run)
        self._act_missing.triggered.connect(self._on_missing_run)

        run_row.addWidget(self.run_btn, 1)

        # No sibling "Download model" button — the inline amber pill
        # inside the engine card handles install. When the picked
        # engine is unavailable the Run OCR button is simply disabled
        # with a clarifying tooltip (see ``_refresh_engine_state``).
        # Kept as ``None`` so legacy attribute references stay safe.
        self.dl_btn = None

        outer.addLayout(run_row)

        # Cloud cost estimate — red + bold, directly under the Run button so
        # it can't be missed before money is spent. Hidden unless the Cloud
        # engine is the active card.
        self._cost_lbl = QLabel()
        self._cost_lbl.setStyleSheet(
            f"color: {COLOR_ERROR}; font-size: 11px; font-weight: 700;")
        self._cost_lbl.setWordWrap(True)
        self._cost_lbl.setVisible(False)
        outer.addWidget(self._cost_lbl)

        self.status_lbl = QLabel(
            self.tr("Pipeline running — OCR will unlock when done.")
        )
        self.status_lbl.setStyleSheet(
            f"color: {COLOR_FONT_SECTION_LABEL}; font-size: 11px;"
        )
        self.status_lbl.setWordWrap(True)
        outer.addWidget(self.status_lbl)

        # No trailing stretch — the engine-card scroll area above is the
        # sole expander, so it absorbs all free space and keeps these
        # bottom controls pinned to the bottom.

        # Busy overlay — shown while OCR / pipeline are in flight so the
        # disabled state reads as "busy" rather than "broken".
        self._busy_overlay = _BusyOverlay(self)

        self.setEnabled(False)
        self._refresh_engine_state()

    # ── engine combo ────────────────────────────────────────────────

    # Medal palette — Olympic-style tints for accuracy ranking.
    _MEDAL_GOLD = COLOR_MEDAL_GOLD
    _MEDAL_SILVER = COLOR_MEDAL_SILVER
    _MEDAL_BRONZE = COLOR_MEDAL_BRONZE
    # Visual cues rendered next to the card title — speed (rabbit /
    # turtle) and accuracy (medal = best on OmniDocBench-class
    # benchmarks). Each entry is a list of either a Lucide icon name
    # (default slate tint) or a ``(name, color)`` tuple for tinted
    # icons. RadioCardGroup forwards both forms to ``aglaia.gui.theme.icon``.
    # 3-tier speed cue: rabbit (fast, green), turtle-amber (medium),
    # turtle-red (slow). Same glyph for medium/slow — only the tint
    # differs — keeps the legend compact.
    _ENGINE_BADGES: dict[str, tuple] = {
        # apple_docs = Vision-fast for Latin + a complement only on the
        # few non-Latin lines, so it reads near-Vision speed with
        # gold-tier accuracy on mixed-script pages.
        "apple_docs":   (("rabbit", COLOR_SUCCESS), ("medal", _MEDAL_SILVER)),
        "apple_vision": (("rabbit", COLOR_SUCCESS), ("medal", _MEDAL_BRONZE)),
        "surya":        (("turtle", COLOR_ERROR), ("medal", _MEDAL_GOLD)),
        # Cloud — network glyph (latency depends on the wire) + gold-tier
        # accuracy. Reads any script, off-device.
        "mistral_cloud": (("cloud", COLOR_PRIMARY), ("medal", _MEDAL_GOLD)),
    }

    # The Apple Document engine is the default pick on a capable Mac.
    _DEFAULT_ENGINE = "apple_docs"
    # Card order: Apple Document leads, then Mistral cloud, the generic
    # OpenAI-compatible endpoint (the maintained VLM engine, #244), the frozen
    # local VLMs (glm, surya), with the legacy Apple Vision last.
    _ENGINE_ORDER = ("apple_docs", "mistral_cloud", "openai", "glm",
                     "surya", "apple_vision")
    # Per-engine card icon (bundled SVGs in assets/icons/). Apple engines →
    # apple mark, Mistral → Mistral mark, generic VLMs → an OCR glyph.
    _ENGINE_ICONS = {
        "apple_docs": "apple",
        "apple_vision": "apple",
        "surya": "ocr",
        "glm": "ocr",
        "mistral_cloud": "mistral",
        "openai": "ocr",
    }

    def _populate_engines(self) -> None:
        from aglaia.workers.ocr import ENGINE_REGISTRY

        # Card order per _ENGINE_ORDER: Apple doc, Mistral, the local VLMs,
        # then legacy Apple Vision. Unknown engines append after.
        names = [n for n in self._ENGINE_ORDER if n in ENGINE_REGISTRY]
        names += [n for n in ENGINE_REGISTRY if n not in names]

        # Drop engines the platform can't run at all — no point showing an
        # Install button for an unreachable backend. Apple engines need
        # macOS; they are removed outright (the macOS-26 sub-gating for
        # apple_docs still happens in _apply_engine_gating for the cards that
        # survive here).
        from aglaia.workers.ocr.apple_caps import probe_apple_caps
        _is_macos = probe_apple_caps().is_macos

        def _platform_ok(name: str) -> bool:
            if name in ("apple_docs", "apple_vision"):
                return _is_macos
            return True

        names = [n for n in names if _platform_ok(n)]

        self._complement_combo = None  # rebuilt below if apple_docs present
        # `available` is set in the engine's __init__ (deps probed at
        # construction), never on the class — so it has to be recorded here,
        # while the instance exists, not read back off ENGINE_REGISTRY later.
        self._engine_available: dict[str, bool] = {}
        for name in names:
            cls = ENGINE_REGISTRY[name]
            try:
                eng = cls()
            except Exception:
                continue
            self._engine_available[name] = bool(
                getattr(eng, "available", False))
            # "missing" (not "not installed") + a hard length cap: long names
            # like "PaddleOCR-VL" otherwise overflow the sidebar card width,
            # pushing the speed/quality badges off the row.
            # An engine with declared settings is not "missing" when unset —
            # its card says "Not set up" and offers Settings… instead.
            configurable = bool(getattr(eng, "CONFIG_FIELDS", ()))
            can_run = getattr(eng, "can_run_here", True)
            title = (eng.display if eng.available or configurable or not can_run
                     else self.tr("{name} (missing)").format(name=eng.display))
            if len(title) > 26:
                title = title[:25].rstrip() + "…"
            badges = list(self._ENGINE_BADGES.get(name, ()))
            desc = getattr(eng, "description", "") or ""
            extras = None
            extras_always = False
            if name == "apple_docs":
                # Complement dropdown lives inside the Document card; it
                # stays visible whenever the card is selected.
                extras = self._build_complement_picker()
                extras_always = False
            elif name == "mistral_cloud":
                # API-key field + status line live inside the Cloud card —
                # shown only while the card is selected (like the Apple
                # Document complement picker), not permanently.
                extras = self._build_cloud_key_widget(eng.available)
                extras_always = False
            elif configurable:
                # Endpoint, model, key, headers: drawn from the engine's
                # Field declarations by the plugin settings dialog.
                extras = self._build_engine_settings_widget(eng)
                extras_always = not eng.available
            elif not can_run:
                # A download would not help: say so instead of offering one.
                extras = QLabel(self.tr("Not available on this computer"))
                extras.setStyleSheet(
                    f"color: {COLOR_MEDAL_GOLD}; background: transparent;")
                extras_always = True
            elif not eng.available:
                extras = self._build_install_button(eng.display)
                extras_always = True
            self.engine_group.add_card(name, title, desc,
                                        icon_name=self._ENGINE_ICONS.get(
                                            name, "scan-text"),
                                        title_badges=badges,
                                        extras=extras,
                                        extras_always_visible=extras_always)

        self._apply_engine_gating()
        self._select_default_engine()
        self._apply_engine_overflow()

    #: How many engine cards stay on screen before the rest fold away.
    #: Three is what fits without scrolling and covers the real choice:
    #: on macOS Apple Document, Cloud and a local VLM; elsewhere Cloud and
    #: the two local VLMs.
    VISIBLE_ENGINES = 3

    def _visible_engine_keys(self) -> list[str]:
        """The engines to show while folded, in card order.

        The first `VISIBLE_ENGINES` that are actually usable — an engine
        whose weights are not downloaded is a card offering an Install
        button, which is not what someone opening this panel is looking for,
        so it waits under "More…" with the rest.

        The current selection is always among them. Hiding the engine that
        is about to run would be a panel that lies about what it will do."""
        avail = getattr(self, "_engine_available", {})
        usable: list[str] = []
        for key in self.engine_group.keys():
            card = self.engine_group._cards.get(key)
            if card is None or not card.frame.isEnabled():
                continue
            if not avail.get(key, False):
                continue
            usable.append(key)
        shown = usable[:self.VISIBLE_ENGINES]
        current = self.engine_group.current_key()
        if current and current not in shown:
            shown.append(current)
        if not shown:
            # Nothing usable at all (a fresh install with no models and no
            # key): show the first few anyway, or the panel is empty and the
            # Install buttons are unreachable.
            shown = self.engine_group.keys()[:self.VISIBLE_ENGINES]
        return shown

    def _apply_engine_overflow(self) -> None:
        keys = self.engine_group.keys()
        shown = set(self._visible_engine_keys())
        hidden = [k for k in keys if k not in shown]
        # Auto-expand when the user's own engine is one of the folded ones —
        # their choice is persisted, so someone who works in Surya opens the
        # panel already unfolded instead of clicking "More…" every session.
        if self._engines_expanded or not hidden:
            for k in keys:
                self.engine_group.set_card_visible(k, True)
        else:
            for k in keys:
                self.engine_group.set_card_visible(k, k in shown)
        n = len(hidden)
        if not n:
            self._more_btn.setVisible(False)
            return
        self._more_btn.setVisible(True)
        self._more_btn.setText(
            self.tr("▴  Fewer engines") if self._engines_expanded
            else self.tr("▾  {n} more engine(s)…").format(n=n))

    def _toggle_more_engines(self) -> None:
        self._engines_expanded = not self._engines_expanded
        self._apply_engine_overflow()

    def _select_default_engine(self) -> None:
        """Pick the default engine, skipping disabled / unavailable cards.

        Preference order: the configured default (apple_docs) if enabled →
        first enabled available engine → first enabled card → first card."""
        from aglaia.workers.ocr import ENGINE_REGISTRY

        def _enabled(key: str) -> bool:
            c = self.engine_group._cards.get(key)
            return bool(c and c.frame.isEnabled())

        # 1. configured default, if enabled.
        if (self._DEFAULT_ENGINE in self.engine_group.keys()
                and _enabled(self._DEFAULT_ENGINE)):
            self.engine_group.set_current_key(self._DEFAULT_ENGINE)
            return
        # 2. first enabled + available engine.
        for key in self.engine_group.keys():
            if not _enabled(key):
                continue
            cls = ENGINE_REGISTRY.get(key)
            try:
                if cls is not None and cls().available:
                    self.engine_group.set_current_key(key)
                    return
            except Exception:
                continue
        # 3. first enabled card, else first card.
        for key in self.engine_group.keys():
            if _enabled(key):
                self.engine_group.set_current_key(key)
                return
        keys = self.engine_group.keys()
        if keys:
            self.engine_group.set_current_key(keys[0])

    def _apply_engine_gating(self) -> None:
        """Disable the Apple cards per platform capability.

        * not macOS → both Apple cards disabled, tooltip "macOS only".
        * macOS, pre-26 (no VNRecognizeDocumentsRequest) → only the
          Document card disabled, tooltip "Requires macOS 26+".
        * macOS 26+ → both enabled.
        """
        from aglaia.workers.ocr.apple_caps import (
            probe_apple_caps, TOOLTIP_NON_MACOS, TOOLTIP_NEEDS_26,
        )
        caps = probe_apple_caps()
        keys = set(self.engine_group.keys())

        def _gate(key: str, enabled: bool, tooltip: str) -> None:
            if key not in keys:
                return
            self.engine_group.set_card_enabled(key, enabled)
            self.engine_group.set_card_tooltip(
                key, "" if enabled else tooltip)

        if not caps.is_macos:
            _gate("apple_docs", False, self.tr(TOOLTIP_NON_MACOS))
            _gate("apple_vision", False, self.tr(TOOLTIP_NON_MACOS))
        elif not caps.has_documents:
            _gate("apple_docs", False, self.tr(TOOLTIP_NEEDS_26))
            _gate("apple_vision", True, "")
        else:
            _gate("apple_docs", True, "")
            _gate("apple_vision", True, "")

    def _build_complement_picker(self) -> QWidget:
        """The 'Complement engine' dropdown shown inside the Apple
        Document card. Persists to ``KEY_OCR_DEFAULTS["complement"]``."""
        from PySide6.QtWidgets import QComboBox
        from aglaia.app_data import db as _cfg

        wrap = QWidget()
        wrap.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        wrap.setAutoFillBackground(False)
        wrap.setStyleSheet("background: transparent;")
        col = QVBoxLayout(wrap)
        col.setContentsMargins(0, 4, 0, 0)
        col.setSpacing(4)

        # Compact caption: the "(non-Latin scripts)" hint folds in here as
        # a dim suffix so the card can drop the longer help line below.
        cap = QLabel()
        cap.setTextFormat(Qt.TextFormat.RichText)
        cap_title = self.tr("Complement engine")
        cap_hint = self.tr("(non-Latin scripts)")
        cap.setText(
            f"{cap_title} "
            f"<span style='color:{COLOR_FONT_DIM}; font-weight:400;'>"
            f"{cap_hint}</span>"
        )
        cap.setStyleSheet(
            f"color: {COLOR_FONT_SECTION_LABEL}; font-size: 11px; "
            "font-weight: 600;"
        )
        col.addWidget(cap)

        combo = QComboBox()
        combo.setMinimumHeight(26)
        # Only offer complements whose model is actually usable — a missing
        # Surya/Paddle download shouldn't be selectable. "None" always is.
        from aglaia.workers.ocr import get_engine

        def _avail(k: str) -> bool:
            if k == "none":
                return True
            try:
                return bool(get_engine(k).available)
            except Exception:
                return False
        # Offer every AVAILABLE DirectBlockOCR engine (recognisers that read a
        # cropped block directly) + None — resolved from the registry, so a new
        # qualifying engine appears here with no edit.
        from aglaia.workers.ocr.engine import direct_block_engines

        for key in direct_block_engines():
            if _avail(key):
                try:
                    combo.addItem(get_engine(key).display, key)
                except Exception:
                    combo.addItem(key, key)
        combo.addItem(self.tr("None"), "none")
        try:
            with _cfg.session() as _conn:
                defaults = _cfg.get(_conn, _cfg.KEY_OCR_DEFAULTS, {}) or {}
            stored = defaults.get("complement") or "surya"
        except Exception:
            stored = "surya"
        idx = combo.findData(stored)
        if idx >= 0:
            combo.setCurrentIndex(idx)
        combo.currentIndexChanged.connect(lambda _i: self._on_complement_changed())
        # Keep the rationale on hover rather than as a permanent help line —
        # the card stays compact.
        combo.setToolTip(self.tr(
            "Recognises regions Apple Vision can't (non-Latin scripts "
            "like Greek). Surya is most accurate."
        ))
        col.addWidget(combo)

        self._complement_combo = combo
        return wrap

    def restore_saved_engine(self, key: str | None) -> bool:
        """Select a persisted engine if its card exists AND is enabled on this
        platform; otherwise keep the gated default already selected. A name
        that is no longer registered (a removed engine) is ignored. Returns
        whether the saved engine was applied."""
        if not key or key not in self.engine_group.keys():
            return False
        card = self.engine_group._cards.get(key)
        if card is None or not card.frame.isEnabled():
            return False
        return self.engine_group.set_current_key(key)

    def current_complement(self) -> str:
        """The picked complement for apple_docs, or "" when the active
        engine isn't apple_docs."""
        if self.engine_group.current_key() != "apple_docs":
            return ""
        combo = getattr(self, "_complement_combo", None)
        if combo is None:
            return "surya"
        return str(combo.currentData() or "surya")

    def _on_complement_changed(self) -> None:
        from aglaia.app_data import db as _cfg
        combo = getattr(self, "_complement_combo", None)
        if combo is None:
            return
        value = str(combo.currentData() or "surya")
        try:
            with _cfg.session() as conn:
                defaults = _cfg.get(conn, _cfg.KEY_OCR_DEFAULTS, {}) or {}
                defaults["complement"] = value
                _cfg.set(conn, _cfg.KEY_OCR_DEFAULTS, defaults)
        except Exception:
            pass

    def _build_cloud_key_widget(self, sdk_available: bool) -> QWidget:
        """API-key controls inside the Cloud OCR card: a status line plus a
        'Set API key…' button. When the SDK isn't installed, show the pip
        hint instead. The key itself never appears here — it's typed into a
        masked dialog and stored in the OS keychain (or APP_DATA/.env)."""
        wrap = QWidget()
        wrap.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        wrap.setAutoFillBackground(False)
        wrap.setStyleSheet("background: transparent;")
        col = QVBoxLayout(wrap)
        col.setContentsMargins(0, 4, 0, 0)
        col.setSpacing(4)

        if not sdk_available:
            # The SDK is a base dependency (#139), so getting here means a
            # damaged install rather than a missing option — say that, not
            # "run this command to enable a feature you already have".
            hint = QLabel(self.tr(
                "Aglaïa could not load the component Cloud OCR needs. "
                "Reinstalling Aglaïa should fix it."))
            hint.setStyleSheet(f"color: {COLOR_FONT_DIM}; font-size: 10px;")
            hint.setWordWrap(True)
            col.addWidget(hint)
            return wrap

        self._cloud_key_status = QLabel()
        self._cloud_key_status.setStyleSheet(
            f"color: {COLOR_FONT_DIM}; font-size: 10px;")
        self._cloud_key_status.setWordWrap(True)
        col.addWidget(self._cloud_key_status)

        btn = QPushButton(self.tr("Set API key…"))
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet(
            f"QPushButton {{"
            f"  background-color: {COLOR_SECONDARY_BG_SOFT};"
            f"  color: {COLOR_FONT_PRIMARY};"
            f"  border: 1px solid {COLOR_SECONDARY_BORDER};"
            f"  border-radius: 6px; padding: 4px 12px;"
            f"  font-weight: 600; font-size: 11px;"
            f"}}"
            f"QPushButton:hover {{ background-color: {COLOR_SECONDARY_BG_HOVER}; }}"
        )
        try:
            from aglaia.gui.theme import icon as _icon
            btn.setIcon(_icon("key-round", color=COLOR_FONT_PRIMARY, size=12))
        except Exception:
            pass
        btn.clicked.connect(self._prompt_cloud_key)
        col.addWidget(btn)

        # ── Mistral batch controls ──────────────────────────────────────
        from PySide6.QtWidgets import QCheckBox
        from aglaia.app_data import db as _cfg
        try:
            with _cfg.session() as _c:
                _batch_on = bool(_cfg.get(_c, _cfg.KEY_MISTRAL_BATCH, False))
        except Exception:
            _batch_on = False
        self._batch_toggle = QCheckBox(self.tr("Batch job (cheaper, async)"))
        self._batch_toggle.setChecked(_batch_on)
        self._batch_toggle.setStyleSheet(
            f"color: {COLOR_FONT_DIM}; font-size: 10px;")
        self._batch_toggle.setToolTip(self.tr(
            "Mistral Batch API: ~50% cheaper, processed asynchronously. "
            "Submit now, pull results later with 'Check result'."))
        self._batch_toggle.toggled.connect(self._on_batch_toggled)
        col.addWidget(self._batch_toggle)

        # Footnote + header/footer post-processing now lives on the Markdown
        # export card (ExportTab) — it's an export-time transform of the stored
        # raw Mistral output, not an OCR-time setting.

        # Pending-job state — hidden unless this project has a pending batch.
        self._batch_pending_box = QWidget()
        _pb = QVBoxLayout(self._batch_pending_box)
        _pb.setContentsMargins(0, 2, 0, 0)
        _pb.setSpacing(3)
        self._batch_status_lbl = QLabel()
        self._batch_status_lbl.setStyleSheet(
            f"color: {COLOR_PRIMARY}; font-size: 10px; font-weight: 600;")
        self._batch_status_lbl.setWordWrap(True)
        _pb.addWidget(self._batch_status_lbl)
        _brow = QHBoxLayout()
        _brow.setSpacing(6)
        _small = (f"QPushButton {{ background-color: {COLOR_SECONDARY_BG_SOFT};"
                  f" color: {COLOR_FONT_PRIMARY};"
                  f" border: 1px solid {COLOR_SECONDARY_BORDER};"
                  f" border-radius: 6px; padding: 3px 10px; font-size: 10px;"
                  f" font-weight: 600; }}"
                  f"QPushButton:hover {{ background-color: {COLOR_SECONDARY_BG_HOVER}; }}")
        self._batch_check_btn = QPushButton(self.tr("Check result"))
        self._batch_check_btn.clicked.connect(self.batch_check_requested.emit)
        self._batch_cancel_btn = QPushButton(self.tr("Cancel"))
        self._batch_cancel_btn.clicked.connect(self._on_batch_cancel_clicked)
        for _b in (self._batch_check_btn, self._batch_cancel_btn):
            _b.setCursor(Qt.CursorShape.PointingHandCursor)
            _b.setStyleSheet(_small)
            _brow.addWidget(_b)
        _brow.addStretch(1)
        _pb.addLayout(_brow)
        col.addWidget(self._batch_pending_box)

        # "Jobs" pill — always present; opens the Mistral Jobs tab.
        _jrow = QHBoxLayout()
        _jrow.addStretch(1)
        _jobs_pill = QPushButton(self.tr("Jobs"))
        _jobs_pill.setProperty("pill", "true")
        _jobs_pill.setCursor(Qt.CursorShape.PointingHandCursor)
        _jobs_pill.setToolTip(self.tr("Mistral OCR jobs for all projects"))
        _jobs_pill.clicked.connect(self.jobs_tab_requested.emit)
        _jrow.addWidget(_jobs_pill)
        col.addLayout(_jrow)

        self._refresh_cloud_key_status()
        self.refresh_batch_state()
        return wrap

    # ── Mistral batch state ─────────────────────────────────────────────
    def _on_batch_toggled(self, on: bool) -> None:
        from aglaia.app_data import db as cfg
        try:
            with cfg.session() as conn:
                cfg.set(conn, cfg.KEY_MISTRAL_BATCH, bool(on))
                conn.commit()
        except Exception:
            pass
        # Batch is ~half price — refresh the $ estimate.
        self._refresh_cost_estimate()

    def _current_engine(self):
        """Instantiate the selected engine — the capability source the UI
        reads (CloudOCR / BatchableOCR traits) instead of hard-coding names.
        Returns None when no engine / not constructible."""
        from aglaia.workers.ocr import ENGINE_REGISTRY
        name = self.engine_group.current_key()
        cls = ENGINE_REGISTRY.get(name) if name else None
        if cls is None:
            return None
        try:
            return cls()
        except Exception:
            return None

    def batch_enabled(self) -> bool:
        """True when a BatchableOCR engine is selected AND the batch toggle
        is on — the run should submit a batch instead of OCR'ing now."""
        eng = self._current_engine()
        return (eng is not None and getattr(eng, "supports_batch", False)
                and getattr(self, "_batch_toggle", None) is not None
                and self._batch_toggle.isChecked())

    def _on_batch_cancel_clicked(self) -> None:
        from PySide6.QtWidgets import QMessageBox
        if QMessageBox.question(
                self, self.tr("Cancel batch job?"),
                self.tr("Cancel the pending Mistral batch job(s)? The pages "
                        "they cover stay un-OCR'd."),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
        ) == QMessageBox.StandardButton.Yes:
            self.batch_cancel_requested.emit()

    def refresh_batch_state(self) -> None:
        """Show the pending-job row + disable Run while this project has a
        pending Mistral batch. Call after submit / check / on tab show."""
        if getattr(self, "_batch_pending_box", None) is None:
            return
        pending = []
        w = self.window()
        db_path = getattr(w, "db_path", None) if w is not None else None
        if db_path:
            try:
                from aglaia.storage.db import db_session
                from aglaia.storage.repo import MistralBatchRepo
                with db_session(str(db_path)) as conn:
                    pending = MistralBatchRepo(conn).pending()
            except Exception:
                pending = []
        has_run = getattr(self, "run_btn", None) is not None
        if pending:
            from aglaia.gui.timeago import time_ago
            oldest = min((str(p["submitted_at"]) for p in pending), default="")
            self._batch_status_lbl.setText(self.tr(
                "Batch job pending ({n}) — submitted {ago}").format(
                    n=len(pending), ago=time_ago(oldest)))
            self._batch_pending_box.setVisible(True)
            if has_run:
                self.run_btn.setEnabled(False)
                self.run_btn.setToolTip(self.tr(
                    "A Mistral batch job is pending — use 'Check result' to "
                    "pull it, or 'Cancel', before running OCR again."))
        else:
            self._batch_pending_box.setVisible(False)
            if has_run:
                self._refresh_engine_state()

    def _refresh_cloud_key_status(self, *, probe_keychain: bool = False) -> None:
        """Update the cloud-key status line.

        ``probe_keychain`` defaults to False so the common path (startup,
        engine seeding) never reads the OS keychain — on macOS that read pops
        a system password prompt the user hasn't asked for. There we probe
        only when the user actively engages Cloud OCR (picks the cloud engine,
        or opens the key dialog), and until then a key that lives only in the
        keychain shows as a neutral 'click to check' hint.

        Everywhere else the read is silent (`keychain_read_prompts`), so the
        deferral buys nothing and costs the truth: a session that STARTS on
        Cloud OCR never engages it — `_on_engine_picked` only fires on a real
        switch — so the hint stood for the whole session over a key that was
        there all along."""
        lbl = getattr(self, "_cloud_key_status", None)
        if lbl is None:
            return
        try:
            from aglaia.app_data.secrets import (keychain_read_prompts,
                                                 mistral_key_location)
            probe_keychain = probe_keychain or not keychain_read_prompts()
            where = mistral_key_location(include_keychain=probe_keychain)
        except Exception:
            where = ""
        msgs = {
            # Where the key came from, in terms of what the user did — not
            # the name of the variable or the file it landed in.
            "env": self.tr("Key set by your shell environment."),
            "keychain": self.tr("Key stored in your keychain."),
            "env_file": self.tr("Key stored as plain text. Less secure."),
        }
        if where:
            lbl.setText("✓ " + msgs.get(where, self.tr("API key set.")))
            lbl.setStyleSheet(f"color: {COLOR_SUCCESS}; font-size: 10px;")
        elif not probe_keychain:
            # Didn't look in the keychain (no prompt). A key may still be there.
            lbl.setText(self.tr("Select Cloud OCR to use a key from your keychain, "
                                "or add one below."))
            lbl.setStyleSheet(f"color: {COLOR_FONT_MUTED}; font-size: 10px;")
        else:
            lbl.setText(self.tr("No API key set — pages can't be sent yet."))
            lbl.setStyleSheet(f"color: {COLOR_WARNING}; font-size: 10px;")

    def _prompt_cloud_key(self) -> None:
        from PySide6.QtWidgets import (
            QDialog, QDialogButtonBox, QLabel, QLineEdit, QVBoxLayout,
        )
        try:
            from aglaia.app_data import app_data_dir
            env_path = str(app_data_dir() / ".env")
        except Exception:
            env_path = "<APP_DATA>/.env"

        dlg = QDialog(self)
        dlg.setWindowTitle(self.tr("Mistral API key"))
        v = QVBoxLayout(dlg)
        v.setSpacing(8)
        from aglaia.app_data.secrets import keychain_backend
        _kc_ok, _kc_reason = keychain_backend()
        main = QLabel(
            self.tr("Paste your Mistral API key. It is stored in your OS "
                    "keychain. Leave empty to remove.")
            if _kc_ok else
            # Promising the keychain and then writing plain text is the part
            # that surprises. Say it before the key is typed, not after.
            self.tr("Paste your Mistral API key. No OS keychain is reachable "
                    "here, so it will be stored as PLAIN TEXT. Leave empty "
                    "to remove."))
        main.setWordWrap(True)
        v.addWidget(main)
        edit = QLineEdit()
        edit.setEchoMode(QLineEdit.EchoMode.Password)
        edit.setMinimumWidth(440)
        v.addWidget(edit)
        # Smaller, dimmed description — the supersede order.
        # Which key wins, said as an outcome. The variable's name belongs in
        # the log and the docs; a user who set one already knows it, and a
        # user who did not cannot act on it.
        note = QLabel(self.tr(
            "A key set in your shell environment, or stored as plain text, "
            "is used instead of this one."
        ))
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {COLOR_FONT_DIM}; font-size: 11px;")
        v.addWidget(note)
        bb = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        v.addWidget(bb)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        key = edit.text()
        try:
            from aglaia.app_data.secrets import set_mistral_api_key
            where = set_mistral_api_key(key)
        except Exception as e:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(self, self.tr("Key storage failed"), str(e))
            return
        self._refresh_cloud_key_status(probe_keychain=True)
        if where == "env_file":
            from PySide6.QtWidgets import QMessageBox
            from aglaia.app_data.secrets import keychain_backend
            # Say WHICH thing was missing. "No OS keychain was available" was
            # printed for a missing `keyring` PACKAGE too, which reads as a
            # broken Keychain on a Mac whose Keychain is fine (#107).
            _ok, reason = keychain_backend()
            if reason == "not_installed":
                msg = self.tr(
                    "Aglaïa could not load the component that talks to the "
                    "keychain, so the key was saved as plain text in "
                    "{env_path} instead. Reinstalling Aglaïa should fix it."
                ).format(env_path=env_path)
            else:
                msg = self.tr(
                    "No OS keychain answered on this system — the key was "
                    "saved as plain text in {env_path} instead."
                ).format(env_path=env_path)
            QMessageBox.information(self, self.tr("API key saved"), msg)

    def _build_engine_settings_widget(self, eng) -> QWidget:
        """Status line + "Settings…" button for an engine that declares
        `CONFIG_FIELDS` (the OpenAI-compatible endpoint). The dialog is the
        one destination plugins use; saving rebuilds the cards so the
        engine's availability follows its new settings."""
        wrap = QWidget()
        wrap.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        wrap.setAutoFillBackground(False)
        wrap.setStyleSheet("background: transparent;")
        row = QHBoxLayout(wrap)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        summary = getattr(eng, "summary_line", lambda: "")() if eng.available else ""
        status = QLabel(summary or self.tr("Not set up"))
        status.setWordWrap(True)
        status.setStyleSheet(
            f"color: {COLOR_FONT_MUTED if eng.available else COLOR_MEDAL_GOLD};"
            f" font-size: 11px;")
        row.addWidget(status, 1)
        btn = QPushButton(self.tr("Settings…"))
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(lambda: self._open_engine_settings(eng.name))
        row.addWidget(btn)
        return wrap

    def _open_engine_settings(self, engine_name: str) -> None:
        from aglaia.gui.PluginsTab import PluginSettingsDialog
        from aglaia.workers.ocr import get_engine
        eng = get_engine(engine_name)  # fresh: re-reads what is stored
        if PluginSettingsDialog(eng, self).exec():
            self.refresh_engines()

    def _build_install_button(self, engine_display: str) -> QWidget:
        """Compact amber 'Install' pill placed inside an engine card
        when its weights aren't downloaded yet. Clicking opens the
        model downloader (same target as the bigger ``dl_btn`` in the
        run row below)."""
        wrap = QWidget()
        # Transparent wrap so the card's tinted bg shows through —
        # default QWidget palette would paint a Base-colored slab here.
        wrap.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        wrap.setAutoFillBackground(False)
        wrap.setStyleSheet("background: transparent;")
        row = QHBoxLayout(wrap)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        row.addStretch(1)
        btn = QPushButton(
            self.tr("Install {name} model").format(name=engine_display)
        )
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet(
            f"QPushButton {{"
            f"  background-color: {COLOR_SECONDARY_BG_SOFT};"
            f"  color: {COLOR_MEDAL_GOLD};"
            f"  border: 1px solid {COLOR_SECONDARY_BORDER};"
            f"  border-radius: 6px;"
            f"  padding: 4px 12px;"
            f"  font-weight: 600;"
            f"  font-size: 11px;"
            f"}}"
            f"QPushButton:hover {{ background-color: {COLOR_SECONDARY_BG_HOVER}; }}"
        )
        try:
            from aglaia.gui.theme import icon as _icon
            btn.setIcon(_icon("download", color=COLOR_MEDAL_GOLD, size=12))
        except Exception:
            pass
        btn.clicked.connect(self._open_model_downloader)
        row.addWidget(btn)
        return wrap

    # Candidate DPIs offered by the OCR-DPI picker. Caller filters out
    # any entry above the project's chosen-layout DPI cap (upscaling
    # beyond the source resolution gains no information for OCR).
    _OCR_DPI_CHOICES = (72, 100, 150, 200, 300)

    def _build_badge_legend(self) -> QWidget:
        """Mini legend rendered at the bottom of the OCR sidebar tab —
        same Lucide icons as the engine cards, labelled."""
        try:
            from aglaia.gui.theme import icon as _icon
        except Exception:
            _icon = None

        wrap = QWidget()
        wrap.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        wrap.setAutoFillBackground(False)
        wrap.setStyleSheet("background: transparent;")
        row = QHBoxLayout(wrap)
        row.setContentsMargins(0, 4, 0, 0)
        row.setSpacing(10)
        row.addStretch(1)

        def _add_icon(icon_name: str, color: str = COLOR_FONT_SECTION_LABEL) -> None:
            ico_lbl = QLabel()
            ico_lbl.setFixedSize(18, 18)
            ico_lbl.setStyleSheet("background: transparent;")
            if _icon is not None:
                try:
                    ico_lbl.setPixmap(
                        _icon(icon_name, color=color, size=16)
                        .pixmap(16, 16)
                    )
                except Exception:
                    pass
            row.addWidget(ico_lbl)

        def _add_text(text: str) -> None:
            txt = QLabel(text)
            txt.setStyleSheet(
                f"color: {COLOR_FONT_DIM}; font-size: 11px;"
            )
            row.addWidget(txt)

        # 3-tier speed legend reads slow → fast (left → right).
        _add_icon("turtle", COLOR_ERROR)
        _add_icon("turtle", COLOR_WARNING)
        _add_icon("rabbit", COLOR_SUCCESS)
        _add_text(self.tr("speed"))
        _add_text("  ·  ")
        # 3-tier accuracy: bronze → silver → gold (low → high).
        _add_icon("medal", self._MEDAL_BRONZE)
        _add_icon("medal", self._MEDAL_SILVER)
        _add_icon("medal", self._MEDAL_GOLD)
        _add_text(self.tr("accuracy"))

        row.addStretch(1)
        return wrap

    def _build_live_ocr_toggle(self) -> QWidget:
        """Compact toggle row: '⚡ Live OCR' check + tiny help label.
        Persists to ``KEY_LIVE_OCR``; emits ``live_ocr_toggled`` so the
        MainWindow can install (or tear down) the branch_ready hook."""
        from PySide6.QtWidgets import QCheckBox
        from aglaia.app_data import db as _cfg

        wrap = QWidget()
        wrap.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        wrap.setAutoFillBackground(False)
        wrap.setStyleSheet("background: transparent;")
        row = QHBoxLayout(wrap)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)

        cb = QCheckBox(self.tr("Live OCR"))
        cb.setToolTip(
            self.tr(
                "Auto-OCR every page ~10 s after it finishes processing. "
                "The 10 s grace window leaves time to delete a scan before "
                "OCR cost is spent on it."
            )
        )
        cb.setStyleSheet(
            f"QCheckBox {{ color: {COLOR_FONT_MUTED}; font-size: 12px; }}"
        )
        try:
            with _cfg.session() as _conn:
                stored = bool(_cfg.get(_conn, _cfg.KEY_LIVE_OCR, False))
        except Exception:
            stored = False
        cb.setChecked(stored)

        def _on_toggled(checked: bool) -> None:
            try:
                with _cfg.session() as conn:
                    _cfg.set(conn, _cfg.KEY_LIVE_OCR, bool(checked))
            except Exception:
                pass
            self.live_ocr_toggled.emit(bool(checked))

        cb.toggled.connect(_on_toggled)
        row.addWidget(cb)
        row.addStretch(1)
        self._live_ocr_cb = cb
        return wrap

    def is_live_ocr_on(self) -> bool:
        return bool(getattr(self, "_live_ocr_cb", None)
                     and self._live_ocr_cb.isChecked())

    def _build_dpi_picker(self) -> QWidget:
        """Single OCR-DPI dropdown applied to every engine. Persists to
        ``KEY_OCR_DPI``; each engine's ``recognize`` calls
        ``engine.resolve_ocr_dpi()`` to read it back. Choices are capped
        at ``min(project_layout_dpi, 200)`` so we never offer a DPI
        that would up-sample the input."""
        from PySide6.QtWidgets import QComboBox
        from aglaia.app_data import db as _cfg

        wrap = QWidget()
        wrap.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        wrap.setAutoFillBackground(False)
        wrap.setStyleSheet("background: transparent;")
        row = QHBoxLayout(wrap)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)

        cap = self._project_page_dpi_cap()  # ≤ 200 — see helper
        combo = QComboBox()
        combo.setMinimumHeight(28)
        for dpi in self._OCR_DPI_CHOICES:
            if dpi <= cap:
                combo.addItem(self.tr("{dpi} DPI").format(dpi=dpi), dpi)
        try:
            with _cfg.session() as _conn:
                stored = int(_cfg.get(_conn, _cfg.KEY_OCR_DPI, 150) or 150)
        except Exception:
            stored = 150
        # Clamp stored value to the offered range.
        stored = min(stored, cap)
        idx = combo.findData(stored)
        if idx < 0 and combo.count() > 0:
            idx = combo.count() - 1
        if idx >= 0:
            combo.setCurrentIndex(idx)
        combo.setToolTip(
            self.tr(
                "Pages get downsampled to this DPI before being sent to "
                "the engine. 72 = fastest, 150 = balanced default, 200 = "
                "sharper. Capped at the project's layout DPI — upsampling "
                "above the source DPI gains no information."
            )
        )

        def _on_changed(_i: int) -> None:
            try:
                value = int(combo.currentData() or 150)
                with _cfg.session() as conn:
                    _cfg.set(conn, _cfg.KEY_OCR_DPI, value)
            except Exception:
                pass

        combo.currentIndexChanged.connect(_on_changed)
        row.addWidget(combo, 1)
        return wrap

    def _project_page_dpi_cap(self) -> int:
        """Returns the upper bound for the OCR-DPI dropdown, clamped
        to 300. Reads the highest chosen-layout image DPI from the
        active project; falls back to 300 when no project is open
        (Settings tab / first launch) so the full picker still shows."""
        cap = 300
        w = self.window()
        db_path = getattr(w, "db_path", None) if w is not None else None
        if not db_path:
            return cap
        try:
            from aglaia.storage.db import db_session
            with db_session(str(db_path)) as conn:
                row = conn.execute("""
                    SELECT COALESCE(MAX(i.dpi), 0) AS max_dpi
                      FROM images i
                      JOIN nodes n ON n.image_id = i.id
                      JOIN branches b ON b.chosen_node_id = n.id
                      JOIN scans s ON s.id = b.scan_id
                     WHERE s.deleted_at IS NULL
                       AND b.trashed_at IS NULL
                """).fetchone()
            max_dpi = int(row["max_dpi"] or 0) if row else 0
        except Exception:
            max_dpi = 0
        if max_dpi <= 0:
            return cap
        return min(cap, max_dpi)

    def _on_engine_picked(self) -> None:
        """Slot for ``engine_group.currentChanged``. Fires
        ``engine_changed`` only when the active engine key actually
        moves (the signal also fires when ``set_current_key`` runs
        during initial seed)."""
        self._refresh_engine_state()
        self._refresh_cost_estimate()
        self._refresh_language_state()
        new_key = self.engine_group.current_key()
        if getattr(self, "_cloud_key_status", None) is not None:
            # Probe the keychain only when the user actively switches TO the
            # cloud engine — never on the initial seed (avoids a startup
            # password prompt). See _refresh_cloud_key_status.
            engaging_cloud = (new_key == "mistral_cloud"
                              and new_key != self._last_engine)
            self._refresh_cloud_key_status(probe_keychain=engaging_cloud)
        if new_key and new_key != self._last_engine:
            self._last_engine = new_key
            self.engine_changed.emit(new_key)

    _APPLE_ENGINES = ("apple_vision", "apple_docs")

    def _refresh_language_state(self) -> None:
        """The language picker now feeds Apple (recognition), the served VLMs
        (prompt hint + the complement's unexpected-script gate), so it's shown
        for every engine EXCEPT cloud engines that auto-detect and ignore it
        (Mistral) — those show 'Auto' instead."""
        li = getattr(self, "lang_input", None)
        if li is None:
            return
        eng = self._current_engine()
        uses_lang = not (eng is not None and getattr(eng, "cloud", False))
        li.setVisible(uses_lang)
        if getattr(self, "_lang_auto", None) is not None:
            self._lang_auto.setVisible(not uses_lang)

    def _refresh_cost_estimate(self) -> None:
        """Show the red cloud-cost estimate when the Cloud engine is active.

        The estimate is ``pending pages × list price`` (mistral-ocr-latest,
        ~1000 pages/$). Mistral has no balance API, so we can't show live
        credit — the tooltip points at the console instead."""
        lbl = getattr(self, "_cost_lbl", None)
        if lbl is None:
            return
        # Show the cost estimate for any CloudOCR-trait engine with a price —
        # not just Mistral (so a priced plugin engine gets it too).
        eng = self._current_engine()
        if eng is None or not getattr(eng, "cloud", False) \
                or float(getattr(eng, "price_per_page_usd", 0.0) or 0.0) <= 0:
            lbl.setVisible(False)
            return
        std = float(getattr(eng, "price_per_page_usd", 0.0) or 0.0)
        bat = float(getattr(eng, "price_per_page_usd_batch", 0.0) or 0.0)
        is_batch = self.batch_enabled() and bat > 0
        price = bat if is_batch else std
        mode = self.tr("batch") if is_batch else self.tr("standard")
        try:
            from aglaia.workers.ocr.mistral_cloud import CONSOLE_URL
        except Exception:
            CONSOLE_URL = "https://console.mistral.ai/"
        n = int(getattr(self, "_pending_total", 0) or 0)
        cost = n * price
        if n <= 0:
            lbl.setText(self.tr("⚠ Cloud OCR — pages are uploaded to Mistral "
                                "(billed per page)."))
        else:
            lbl.setText(self.tr(
                "⚠ ≈ ${cost:.2f} — {n} page(s) → Mistral cloud ({mode})"
            ).format(cost=cost, n=n, mode=mode))
        # Derive "pages/$" from the price constant (single source of truth) —
        # no second hard-coded rate to drift. Prices change: link the console.
        ppd = int(round(1.0 / price)) if price > 0 else 0
        lbl.setToolTip(self.tr(
            "Estimate at Mistral's {mode} list price (~{ppd} pages/$, "
            "mistral-ocr-latest) — prices may change. No account-balance API; "
            "check remaining credit at {url}"
        ).format(mode=mode, ppd=ppd, url=CONSOLE_URL))
        lbl.setVisible(True)

    def _refresh_engine_state(self) -> None:
        """Toggle the Run OCR button's enabled state based on whether
        the picked engine has its weights ready. When unavailable the
        button stays in place but greyed out — the install affordance
        lives inside the engine card (amber pill)."""
        from aglaia.workers.ocr import ENGINE_REGISTRY
        name = self.engine_group.current_key()
        available = False
        display = name or self.tr("Engine")
        if name:
            cls = ENGINE_REGISTRY.get(name)
            if cls is not None:
                try:
                    eng = cls()
                    available = bool(eng.available)
                    display = getattr(eng, "display", name)
                except Exception:
                    available = False
        if available:
            self.run_btn.setEnabled(True)
            self.run_btn.setToolTip(
                self.tr("OCR all branches with missing or stale text")
            )
        elif name and getattr(ENGINE_REGISTRY.get(name), "CONFIG_FIELDS", ()):
            self.run_btn.setEnabled(False)
            self.run_btn.setToolTip(
                self.tr("{name} isn't set up yet — use Settings… on the "
                        "card.").format(name=display))
        else:
            self.run_btn.setEnabled(False)
            self.run_btn.setToolTip(
                self.tr(
                    "{name} isn't installed yet — use the inline "
                    "Install button on the card to fetch its weights."
                ).format(name=display)
            )
        # Live OCR is gated by the engine's `supports_live` capability
        # (CloudOCR sets it False — auto-firing would spend money per page).
        cb = getattr(self, "_live_ocr_cb", None)
        if cb is not None:
            eng2 = self._current_engine()
            supports_live = bool(getattr(eng2, "supports_live", True)) \
                if eng2 is not None else True
            if not supports_live and cb.isChecked():
                cb.setChecked(False)
            cb.setEnabled(supports_live)
            cb.setToolTip("" if supports_live else self.tr(
                "Unavailable for cloud OCR — it would auto-spend per page. "
                "Run OCR manually."))

    def _open_model_downloader(self) -> None:
        w = self.window()
        opener = getattr(w, "_open_model_downloader", None)
        if callable(opener):
            opener()

    def refresh_engines(self) -> None:
        """Rebuild the engine cards in place — re-probes each engine's
        ``available`` flag so the inline 'Install' pill drops as soon
        as the user's download finishes. MainWindow calls this after
        the model downloader dialog closes."""
        current = self.engine_group.current_key()
        # Wipe + rebuild. Cheap — at most 2 cards today.
        parent_layout = self.engine_group.parentWidget().layout()
        idx = parent_layout.indexOf(self.engine_group)
        from aglaia.gui.sidebar.widgets import RadioCardGroup
        self.engine_group.deleteLater()
        self.engine_group = RadioCardGroup()
        if idx >= 0:
            parent_layout.insertWidget(idx, self.engine_group)
        else:
            parent_layout.addWidget(self.engine_group)
        self._populate_engines()
        # Restore the prior selection only if it survived and stays
        # enabled; otherwise keep the gated default _populate_engines
        # already picked.
        if current and current in self.engine_group.keys():
            c = self.engine_group._cards.get(current)
            if c is not None and c.frame.isEnabled():
                self.engine_group.set_current_key(current)
        self.engine_group.currentChanged.connect(
            lambda *_: self._refresh_engine_state()
        )
        self._refresh_engine_state()

    # ── public API (mirrors OcrFrame) ───────────────────────────────

    def set_pipeline_running(self, running: bool) -> None:
        if running:
            self.setEnabled(False)
            self.status_lbl.setText(
                self.tr("Pipeline running — OCR will unlock when done.")
            )
            self._busy_overlay.set_caption(self.tr("Pipeline running…"))
            self._busy_overlay.start()
        else:
            self.setEnabled(True)
            self.status_lbl.setText(self.tr("Ready."))
            self._busy_overlay.stop()

    def set_ocr_running(self, running: bool) -> None:
        if running:
            self.setEnabled(False)
            self.status_lbl.setText(self.tr("OCR running…"))
            self._busy_overlay.set_caption(self.tr("OCR running…"))
            self._busy_overlay.start()
        else:
            self.setEnabled(True)
            self.status_lbl.setText(self.tr("Ready."))
            self._busy_overlay.stop()

    def set_pending_count(self, missing: int, stale: int) -> None:
        total = int(missing) + int(stale)
        self._pending_total = total
        self._refresh_cost_estimate()
        # Don't disable when nothing's pending — a default run just toasts
        # "OCR already complete"; re-running is via Force all. Enabled state
        # tracks engine availability only (set in _refresh_engine_state).
        if total == 0:
            self.status_lbl.setText(
                self.tr("All branches OCR'd — nothing to do.")
            )
        else:
            bits = []
            if missing:
                bits.append(self.tr("{n} missing").format(n=missing))
            if stale:
                bits.append(self.tr("{n} stale").format(n=stale))
            self.status_lbl.setText(
                self.tr("{summary} · ready.").format(summary=", ".join(bits))
            )

    # ── click handlers ──────────────────────────────────────────────

    def _emit(self, mode: str) -> None:
        engine = self.engine_group.current_key()
        langs = self.lang_input.tags()
        if not engine:
            return
        self.run_requested.emit(engine, langs, mode, self.current_complement())

    def _toast(self, msg: str) -> None:
        fn = getattr(self.window(), "toast", None)
        if callable(fn):
            fn(msg)

    def _existing_ocr_for_engine(self, engine: str) -> int:
        """# branches already OCR'd with THIS engine. Per-engine results are
        kept (a Force re-run only supersedes the same engine's rows — other
        engines' OCR is untouched), so the warning counts + names only the
        concerned engine, not every engine ever run on the project."""
        db = getattr(self.window(), "db_path", None)
        if not db or not engine:
            return 0
        try:
            from aglaia.storage.db import db_session
            with db_session(str(db)) as conn:
                row = conn.execute(
                    "SELECT COUNT(DISTINCT scan_id || '/' || branch_path) AS n"
                    " FROM ocr_runs WHERE status = 'done' AND engine = ?",
                    (engine,)).fetchone()
            return int(row["n"] or 0)
        except Exception:
            return 0

    def _on_default_run(self) -> None:
        if int(getattr(self, "_pending_total", 0) or 0) <= 0:
            self._toast(self.tr(
                "OCR already complete — use “Force all” to re-run."))
            return
        self._emit(self.MODE_DEFAULT)

    def _on_force_run(self) -> None:
        engine = self.engine_group.current_key() or ""
        n = self._existing_ocr_for_engine(engine)
        if n > 0:
            from PySide6.QtWidgets import QMessageBox
            eng = engine or self.tr("this engine")
            reply = QMessageBox.warning(
                self, self.tr("Force OCR on all"),
                self.tr("{n} page(s) already OCR'd with {eng} will be erased "
                        "and re-processed. Continue?").format(n=n, eng=eng),
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel)
            if reply != QMessageBox.StandardButton.Yes:
                return
        self._emit(self.MODE_FORCE)

    def _on_missing_run(self) -> None:
        self._emit(self.MODE_MISSING)
