# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

import json
import os
import sys
import time
import shutil
import cv2
import numpy as np
from pathlib import Path
from typing import Optional
from slugify import slugify
from PySide6.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea, QGroupBox, QMessageBox, QApplication, QTabWidget, QTabBar, QComboBox, QSlider, QDialog, QStackedWidget, QButtonGroup, QToolButton
from PySide6.QtCore import (Qt, QEvent, QTimer, Signal, QObject, QThreadPool,
                            QRunnable)
from PySide6.QtGui import QKeySequence, QPixmap

from aglaia.gui.WebcamThread import WebcamThread
from aglaia.workers.ProcessMonitor import ProcessMonitor
from aglaia.ImageBuffer import ImageBuffer, ImageType
from aglaia.Status import Status
from aglaia.gui.ScanItemWidget import ScanItemWidget
from aglaia.workers.PDFprocessor import (OcrLayerError, create_pdf_from_images,
                                         create_pdf_from_db)
from aglaia.workers.Calibrator import (
    Calibrator, CaptureUndistorter, load_calibration, save_calibration,
)

from aglaia.workers.Initializer import load_pipeline_def
from aglaia.storage.db import db_session
from aglaia.storage.persister import Persister, make_thumb
from aglaia.storage.repo import (
    ImageRepo, ManualOverrideRepo, NodeRepo, OcrRepo, ScanRepo,
    StepOverrideRepo, ThumbRepo,
)
from aglaia.gui.PipelineEditorWidget import PipelineEditorDialog
from aglaia.workers.OcrWorker import OcrWorker
from aglaia.gui.step_defaults import default_steps
from aglaia.gui.sidebar import SidebarPanel
from aglaia.gui.sidebar.tabs import (
    CaptureTab, ExportTab, ImportTab, OcrTab, PipelineTab,
)
from aglaia.gui.colors import (
    COLOR_BG,
    COLOR_BG_BUTTON,
    COLOR_BG_BUTTON_HOVER,
    COLOR_BG_BUTTON_PRESSED,
    COLOR_BG_OVERLAY_HOVER,
    COLOR_BG_SURFACE_ALT,
    COLOR_BG_VIDEO,
    COLOR_ERROR,
    COLOR_FONT_DISABLED,
    COLOR_FONT_INVERSE,
    COLOR_FONT_MUTED,
    COLOR_FONT_ON_BUTTON,
    COLOR_FONT_PLACEHOLDER,
    COLOR_FONT_PRIMARY,
    COLOR_INFO,
    COLOR_OUTLINE_BUTTON,
    COLOR_OUTLINE_GHOST,
    COLOR_OUTLINE_STRONG,
    COLOR_PRIMARY,
    COLOR_PRIMARY_BG_SOFT,
    COLOR_SUCCESS,
)


def _ocr_rank(state: str) -> int:
    return {"none": 0, "stale": 1, "fresh": 2}.get(state, 0)


class _ClickableLabel(QLabel):
    """QLabel that emits a callback on left-click. Used for the bottom
    status bar's status-message slot so the user can click it open to
    the log tab (mirrors the LogStrip behaviour it replaces)."""

    def __init__(self, text: str = "", on_click=None, parent: QWidget | None = None):
        super().__init__(text, parent)
        self._on_click = on_click
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, ev):  # noqa: N802 — Qt API
        if ev.button() == Qt.MouseButton.LeftButton and self._on_click is not None:
            self._on_click()
        super().mousePressEvent(ev)


import threading as _threading

_thumb_tls = _threading.local()


def _thumb_worker_conn(db_path: str):
    """One SQLite connection per thumb-pool worker thread, reused across
    jobs (SQLite connections are not safe to share across threads). Keyed by
    db_path so a project switch on a reused thread reopens the right DB."""
    entry = getattr(_thumb_tls, "entry", None)
    if entry is None or entry[0] != db_path:
        if entry is not None:
            try:
                entry[1].close()
            except Exception:
                pass
        from aglaia.storage.db import open_db
        conn = open_db(db_path)
        _thumb_tls.entry = (db_path, conn)
        return conn
    return entry[1]


class _ThumbJob(QRunnable):
    """Build one thumbnail off the GUI thread: read the full image blob,
    decode + resize + encode, write the thumb back. Emits `done` (a signal
    owned by the long-lived ThumbLoader, so there is no lifetime race)."""

    def __init__(self, db_path: str, image_id: int, max_dim: int, done):
        super().__init__()
        self._db_path = db_path
        self._image_id = image_id
        self._max_dim = max_dim
        self._done = done

    def run(self) -> None:  # noqa: D401 — Qt API
        # `ok` means "a thumb is now available", NOT "the job ran". If the
        # source image was garbage-collected (e.g. a reprocess dropped a branch,
        # so a stale card still references the gone image_id), we must report
        # ok=False — reporting True makes the view re-request, which misses, which
        # re-schedules this same doomed job: an infinite loop that starves the
        # thumb thread-pool (every other thumb stays blank) and pegs the GUI.
        ok = False
        try:
            conn = _thumb_worker_conn(self._db_path)
            thumbs = ThumbRepo(conn)
            if thumbs.get(self._image_id, self._max_dim) is not None:
                ok = True                      # already built
            else:
                src = ImageRepo(conn).get(self._image_id)
                if src is not None:
                    blob, w, h = make_thumb(bytes(src["blob"]), self._max_dim)
                    thumbs.upsert(self._image_id, self._max_dim, w, h, blob)
                    conn.commit()
                    ok = True                  # built it
                # src is None → image gone → ok stays False, no re-request.
        except Exception:
            ok = False
        # Emitted from the worker thread; the receiver (ThumbLoader) lives on
        # the GUI thread, so Qt delivers it queued there.
        self._done.emit(self._image_id, self._max_dim, ok)


class ThumbLoader(QObject):
    """Async thumbnail cache.

    The widgets ask for thumbnails one-by-one as they paint / as pipeline
    steps stream in. A cache HIT returns the small thumb blob via one fast
    indexed read on the GUI thread. A MISS does NOT decode/encode/write on
    the GUI thread — that froze the event loop during processing (full
    multi-MB blob read + 2 resamples + JPEG encode + a DB write contending
    with the worker processes for SQLite's single writer). Instead it
    schedules the build on a small thread pool and returns None (the caller
    shows its "pending" placeholder); when the build lands, `ready` fires and
    the owning view re-requests — now a cache hit.
    """

    ready = Signal(int)           # image_id whose thumb just became available
    _done = Signal(int, int, bool)  # image_id, max_dim, ok — worker → GUI

    def __init__(self, db_path: str):
        super().__init__()
        self._db_path = db_path
        from aglaia.storage.db import open_db
        self._conn = open_db(db_path)     # GUI thread: cached reads only
        # CRITICAL: this connection is read FROM THE GUI THREAD. A large
        # reprocess holds the single SQLite writer for stretches; with the
        # default 5 s busy_timeout a contended thumb-cache read froze the event
        # loop for *seconds* (stall-watch traces). Cap the wait low so a
        # contended read fails fast and we fall through to the async loader
        # below instead of blocking the UI. The thumb just paints a beat later.
        try:
            self._conn.execute("PRAGMA busy_timeout = 75")
        except Exception:
            pass
        self._thumbs = ThumbRepo(self._conn)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(2)
        self._inflight: set[tuple[int, int]] = set()
        self._closed = False
        self._done.connect(self._on_done)

    def __call__(self, image_id: int, max_dim: int = 256) -> bytes | None:
        if image_id is None or self._closed:
            return None
        # A deferred composite refresh (lazy paint / queued QTimer) can fire
        # after close() during app teardown — guard the now-closed conn so
        # shutdown stays traceback-free. A "database is locked" here (writer
        # busy) is NOT an error: treat it as a cache miss and let the async
        # loader fetch it off-thread, keeping the GUI responsive.
        try:
            row = self._thumbs.get(image_id, max_dim)
        except Exception:
            row = None
        if row is not None:
            return bytes(row["blob"])
        key = (int(image_id), int(max_dim))
        if key not in self._inflight:
            self._inflight.add(key)
            self._pool.start(_ThumbJob(self._db_path, key[0], key[1], self._done))
        return None

    def _on_done(self, image_id: int, max_dim: int, ok: bool) -> None:
        self._inflight.discard((image_id, max_dim))
        if ok:
            self.ready.emit(image_id)

    def close(self) -> None:
        self._closed = True
        try:
            self._pool.waitForDone(2000)
        except Exception:
            pass
        try:
            self._conn.close()
        except Exception:
            pass


def _restored_review_meta(row) -> Optional[dict]:
    """The slice of a stored node's meta a restored card needs (#249): its
    status and review reasons, for a REVIEW node only. Every other node is
    restored without meta, as before — parsing every node's JSON at boot
    would cost seconds on a large project for nothing the card shows."""
    if int(row["status_int"] or 0) != int(Status.REVIEW):
        return None
    try:
        meta = json.loads(row["meta_json"]) if row["meta_json"] else {}
    except ValueError:
        meta = {}
    return {"status": int(Status.REVIEW),
            "review_reasons": list(meta.get("review_reasons") or [])}


def _pipeline_rows(pdef: Optional[dict]) -> tuple[list[str], list[dict]]:
    """The steps the chain runs: their instance names, as the chain makes them,
    and their entries of the pipeline file. The final pass (Replay) is the last
    one, unless `replay: false` or AGLAIA_NO_REPLAY turns it off."""
    steps = list((pdef or {}).get("pipeline") or [])
    names = [f"{i:02d}_{slugify(s.get('name', s.get('processor')), separator='_')}"
             for i, s in enumerate(steps, 1)]
    if (steps and pdef.get("replay", True)
            and not os.environ.get("AGLAIA_NO_REPLAY")):
        names.append(f"{len(steps) + 1:02d}_replay")
        steps.append({"processor": "Replay"})
    return names, steps


class MainWindow(QMainWindow):
    # Focal length in px at zoom = 1.0, measured with two cards (#391). Kept
    # besides the distance: it stays true when the camera is moved and the DPI
    # measured again.
    _focal_base: Optional[float] = None
    _distance_mm: Optional[float] = None    # camera distance set in this session

    # Broadcast: per-layout selected stage / visibility changed in DB.
    # All three scan views subscribe and resync their UI. Single source
    # of truth = `branches` table; one signal per kind of change.
    branch_visibility_changed = Signal(int, str, bool)   # scan_id, branch_label, hidden
    # Per-page processor disable: a step toggled on/off for one layout.
    # Replaces exit-stage navigation. Views dim/undim the cell immediately;
    # the scan reruns from raw (worker re-applies the override per branch).
    step_disabled_changed = Signal(int, str, int, bool)  # scan_id, branch_path, step_idx, disabled
    # Fired after any write that affects OCR staleness (chosen_node_id
    # move, OCR run inserted as fresh, OCR forced). Single broadcast =
    # every view + bottom-bar OCR frame resyncs from DB.
    ocr_state_changed = Signal()

    def __init__(self, args, processing_queue, ignored_queue, log_queue,
                 slug_name, start_idx, *, db_path: str, pipeline_version_id: int,
                 source: str = "capture",
                 pipeline_yaml_path: Optional[Path] = None,
                 apply_pipeline_callback=None,
                 force_reprocess_callback=None,
                 reprocess_scans_callback=None,
                 reprocess_branch_callback=None,
                 pipeline_idle_callback=None,
                 stop_pipeline_callback=None):
        super().__init__()
        # Calculate pipeline length for progress indication
        from aglaia.assets import DEFAULT_PIPELINE, config_path
        pipeline_path = args.pipeline if args.pipeline else config_path("pipelines", f"{DEFAULT_PIPELINE}.yaml")
        pdef = load_pipeline_def(pipeline_path)
        self.pipeline_steps, self.pipeline_cards = _pipeline_rows(pdef)

        self.pipeline_length = len(self.pipeline_steps)
        self.setWindowTitle(self.tr("Aglaïa · {name}").format(name=Path(db_path).stem))
        self.showMaximized()
        # Clamp window to screen geometry; growing child minimum sizes can
        # otherwise un-maximise the window mid-session. Reapplied on show/move.
        QTimer.singleShot(0, self._clamp_to_screen)
        
        self.args = args
        # Snapshot the theme value this session was launched with so
        # _apply_settings_changes can spot a user-driven change without
        # re-applying the theme live (every inline f-string baked at
        # widget-construction time would mismatch).
        try:
            from aglaia.app_data import db as _cfg
            with _cfg.session() as _conn:
                self._session_theme = str(
                    _cfg.get(_conn, _cfg.KEY_THEME, "system") or "system"
                )
                # Worker count is fixed when the chain starts (from args, set at
                # startup), so a change needs a restart — stash the value the
                # session is running with to detect that.
                self._session_workers = _cfg.get(_conn, _cfg.KEY_WORKERS, 0)
        except Exception:
            self._session_theme = "system"
            self._session_workers = 0
        self.processing_queue = processing_queue
        self.log_queue = log_queue
        self.slug_name = slug_name
        #: Directories holding an export made only to hand to a plugin.
        self._send_staging: set[str] = set()
        #: The in-flight `DestinationJob`, if any.
        self._send_job = None
        self.current_idx = start_idx

        # M0 DB context
        self.db_path = db_path
        self.pipeline_version_id = pipeline_version_id
        self.source = source
        self.pipeline_yaml_path = pipeline_yaml_path
        self._apply_pipeline_callback = apply_pipeline_callback
        self._force_reprocess_callback = force_reprocess_callback
        self._reprocess_snaps_callback = reprocess_scans_callback
        self._reprocess_branch_callback = reprocess_branch_callback
        self._pipeline_idle_callback = pipeline_idle_callback
        # Consecutive idle ticks before snapping a stuck progress bar to 100%.
        self._progress_idle_ticks = 0
        self._stop_pipeline_callback = stop_pipeline_callback
        # Maps scan_id -> ScanItemWidget
        self.scan_widgets_by_scan: dict[int, ScanItemWidget] = {}
        # One connection per session — widgets call it as a function.
        self.thumb_loader = ThumbLoader(self.db_path)
        
        # Calibration state
        self.calibration = load_calibration()
        # Manual DPI override (set by clicking the DPI readout). Kept apart
        # from `self.calibration` on purpose: fabricating an identity-matrix
        # calibration just to carry a DPI would feed a bogus camera_matrix to
        # PageDewarper (see the identity-K focal-underflow leak). When set, it
        # overrides the uncalibrated input_dpi default; a real calibration
        # takes precedence over it.
        self._manual_dpi: Optional[float] = None
        # Session DPI, decoupled from the camera matrix: the calibrated value
        # normalised to zoom=1.0 plus the zoom it was measured at, so the live
        # readout auto-scales with the camera zoom and warns when extrapolated.
        self._dpi_base: Optional[float] = None     # DPI at zoom = 1.0
        self._dpi_cal_zoom: float = 1.0            # camera zoom when calibrated
        cal_cfg = self.args.config.get("calibration", {})
        self.cal_target_count = cal_cfg.get("calnum", 10)
        # Defaults match the generated board (scripts/gen_calibration_board.py):
        # 7×10 squares → (6, 9) inner corners, 25 mm.
        self.calibrator = Calibrator(
            board_size=(cal_cfg.get("board_cols_inner", 6), cal_cfg.get("board_rows_inner", 9)),
            square_size_mm=cal_cfg.get("square_size_mm", 25)
        )
        self.path_config = self.args.config.get("paths", {})
        self.output_dir_name = self.path_config.get("output_dir", "XX_OUTPUT")
        self.is_calibrating = False
        self.history: list[int] = []  # scan_ids in capture order (for undo)

        # Card-grid zoom band. `_global_zoom` tracks min observed fit_zoom
        # across all cards' final-step thumbs. Cards above (1+tol)*global
        # are clamped down to that upper bound. A new fit_zoom below
        # global*(1-tol) becomes the new global and triggers broadcast.
        display_cfg = self.args.config.get("display", {})
        self._card_max_width_px = (self._stored_card_width()
                                   or int(display_cfg.get("card_max_width_px", 260)))
        self._zoom_tolerance = float(display_cfg.get("zoom_tolerance", 0.2))
        self._global_zoom: Optional[float] = None
        
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        # Outer vertical: horizontal body + bottom status bar.
        outer_layout = QVBoxLayout(main_widget)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)
        self._outer_layout = outer_layout
        
        left_panel = QWidget()
        # Cap the side-panel width so the right-hand tab area dominates.
        # Matches the visual weight of non-capture modes where the left
        # column is narrow (no video preview competing for space).
        left_panel.setMaximumWidth(380)
        left_layout = QVBoxLayout()
        left_layout.setContentsMargins(6, 6, 6, 6)
        left_layout.setSpacing(8)
        left_panel.setLayout(left_layout)
        self._left_panel = left_panel
        # Top-left collapse button — same flat icon style as the pipeline
        # editor button. Click hides the panel; an overlaid "open" button
        # at the scans tab edge brings it back.
        from aglaia.gui.theme import lucide as _lucide_icn
        self._left_panel_close_btn = QPushButton()
        self._left_panel_close_btn.setIcon(_lucide_icn("panel-left-close",
                                                        color=COLOR_FONT_MUTED,
                                                        size=14))
        self._left_panel_close_btn.setFixedSize(26, 26)
        self._left_panel_close_btn.setToolTip(self.tr("Hide side panel"))
        self._left_panel_close_btn.setStyleSheet(
            f"QPushButton{{background:{COLOR_BG_SURFACE_ALT}; "
            f"border:1px solid {COLOR_OUTLINE_GHOST}; border-radius:5px; "
            "padding:0; margin:0;}"
            f"QPushButton:hover{{background:{COLOR_BG_OVERLAY_HOVER};}}"
        )
        self._left_panel_close_btn.clicked.connect(
            lambda: self._toggle_left_panel(False)
        )
        # Mount in a top-aligned row so it lives at the corner.
        _topbar = QHBoxLayout()
        _topbar.setContentsMargins(0, 0, 0, 0)
        _topbar.setSpacing(0)
        _topbar.addWidget(self._left_panel_close_btn, 0,
                           Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        _topbar.addStretch(1)
        left_layout.addLayout(_topbar)

        is_capture = (self.source == "capture")

        # The live webcam preview now lives in the sidebar Capture tab for
        # every mode (compact preview slot), so there's no left-side video
        # pane any more. Hide the panel + its close-toggle entirely; the
        # right-side sidebar owns every control and the status bar handles
        # progress / log / RSS.
        self.video_label = None
        left_panel.setMaximumWidth(0)
        left_panel.setMinimumWidth(0)
        left_panel.hide()
        self._left_panel_close_btn.hide()
        
        # Modern Styled Buttons
        button_style = f"""
            QPushButton {{
                background-color: {COLOR_BG_BUTTON};
                color: {COLOR_FONT_ON_BUTTON};
                border: 1px solid {COLOR_OUTLINE_BUTTON};
                border-radius: 6px;
                padding: 6px 15px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: {COLOR_BG_BUTTON_HOVER};
                border: 1px solid {COLOR_OUTLINE_STRONG};
            }}
            QPushButton:pressed {{
                background-color: {COLOR_BG_BUTTON_PRESSED};
            }}
            QPushButton:disabled {{
                background-color: {COLOR_BG};
                color: {COLOR_FONT_DISABLED};
            }}
        """

        # Transform table — used by `_apply_selected_transform` to map
        # combo index → operation. Always defined so non-capture mode
        # can still reference it without an `is_capture` guard.
        self._transform_items = [
            (None,                  self.tr("— (no change)"), None),
            ("rotate-ccw-square",   self.tr("Rotate -90°"),   -90),
            ("flip-horizontal-2",   self.tr("Mirror"),        "mirror"),
            ("flip-vertical-2",     self.tr("Flip"),          "flip"),
            ("rotate-cw-square",    self.tr("Rotate 90°"),    90),
            ("refresh-cw",          self.tr("Rotate 180°"),   180),
        ]

        # ── Sidebar (replaces every old per-feature group above) ────
        # VS Code-style activity bar + per-tab content stack. Hosts
        # capture controls, import, pipeline, OCR, export — and the
        # tip + settings buttons at the bottom of the bar.
        self._build_sidebar(is_capture)

        # Freehand SIFT-tracked capture — fields exist even when the
        # feature is off so `_freehand_overlay` and friends don't have
        # to guard each attribute access.
        self._sift_tracker = None
        self._sift_gate = None
        self._sift_timer: Optional[QTimer] = None
        self._sift_last_pts = None
        self._sift_last_fraction = 0.0
        self._sift_roi = None
        self._sift_last_quad = None
        self._sift_flash_until: float = 0.0
        import threading as _t
        self._sift_state_lock = _t.Lock()

        self._ocr_worker: Optional[OcrWorker] = None

        # Now that the checkbox exists, set its initial visibility from
        # the pipeline yaml.
        self.refresh_norm_widths_visibility()

        # Status + voice + loading labels are no longer parented to the
        # left panel: in capture mode they're moved to the bottom status
        # bar (see `use_capture_widgets` call below). They're still
        # constructed here so the rest of MainWindow can `.setText()` on
        # them without conditional checks.
        self.status_label = _ClickableLabel(
            self.tr("Ready. Say 'Scan' or Press Space."),
            on_click=lambda: self._open_log_tab(),
        )
        self.status_label.setStyleSheet(
            f"QLabel {{ color: {COLOR_FONT_PRIMARY}; padding: 0 8px; }}"
            f"QLabel:hover {{ color: {COLOR_FONT_INVERSE}; text-decoration: underline; }}"
        )

        self.loading_label = QLabel("")
        self.loading_label.setStyleSheet(
            f"color: {COLOR_PRIMARY}; font-style: italic; padding: 0 8px;"
        )

        # Capture mode shows the spinner in the side panel until the status
        # bar lights up. Non-capture modes have no left panel, so the
        # labels stay un-parented (still constructed because other code
        # calls `setText()` on them); the bottom status bar handles
        # progress + log itself.
        if is_capture:
            left_layout.addWidget(self.loading_label)

        self.workers_started = 0
        # For Integrated Chain, total workers is just the count of integrated workers
        self.total_workers = args.workers
        
        self.spinner_frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
        self.spinner_idx = 0
        self.spinner_timer = QTimer()
        self.spinner_timer.timeout.connect(self.update_spinner)
        self.spinner_timer.start(100)
        
        # ── tabbed area (spans full window width) ──────────────────────
        # Tab 0 = "Scans" (pinned). It owns the left-side controls
        # panel + the scans flow so every other tab (debug, settings,
        # pipeline editor, calibration, …) gets the full window width
        # for its content.
        self.tabs = QTabWidget()
        self.tabs.setTabsClosable(True)
        self.tabs.setMovable(True)
        self.tabs.setDocumentMode(True)
        self.tabs.tabCloseRequested.connect(self._on_tab_close_requested)

        scans_tab = QWidget()
        scans_h = QHBoxLayout(scans_tab)
        scans_h.setContentsMargins(0, 0, 0, 0)
        scans_h.setSpacing(0)
        scans_h.addWidget(left_panel)
        self._scans_tab_widget = scans_tab
        # Overlay "open" button — child of the tab, absolutely positioned
        # near where the close button would sit on the collapsed side.
        self._left_panel_open_btn = QPushButton(scans_tab)
        self._left_panel_open_btn.setIcon(_lucide_icn("panel-left-open",
                                                       color=COLOR_FONT_MUTED,
                                                       size=14))
        self._left_panel_open_btn.setFixedSize(26, 26)
        self._left_panel_open_btn.setToolTip(self.tr("Show side panel"))
        self._left_panel_open_btn.setStyleSheet(
            f"QPushButton{{background:{COLOR_BG_SURFACE_ALT}; "
            f"border:1px solid {COLOR_OUTLINE_GHOST}; border-radius:5px; "
            "padding:0; margin:0;}"
            f"QPushButton:hover{{background:{COLOR_BG_OVERLAY_HOVER};}}"
        )
        self._left_panel_open_btn.clicked.connect(
            lambda: self._toggle_left_panel(True)
        )
        self._left_panel_open_btn.move(6, 6)
        self._left_panel_open_btn.hide()
        self._left_panel_open_btn.raise_()
        if not is_capture:
            # No left pane to re-open outside capture — disable the
            # floating affordance so the corner stays clean.
            self._left_panel_open_btn.setEnabled(False)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._scans_scroll = scroll
        # "Stick to the newest card" latch: `_spawn_widget` arms it for
        # SCANS_PIN_BOTTOM_MS, and while it's up any scrollbar-range growth
        # re-pins to the bottom. See `_on_scans_range_changed` for why the
        # deferred setValue alone misses a card that opens a new row.
        self._scans_pin_bottom = False
        self._scans_pin_timer = QTimer(self)
        self._scans_pin_timer.setSingleShot(True)
        self._scans_pin_timer.timeout.connect(
            lambda: setattr(self, "_scans_pin_bottom", False))
        scroll.verticalScrollBar().rangeChanged.connect(
            self._on_scans_range_changed)
        from aglaia.gui.FlowLayout import FlowLayout, FlowContentWidget
        self.scroll_content = FlowContentWidget()
        self.scroll_content.card_dropped.connect(self._on_card_dropped)
        self.scroll_layout = FlowLayout(self.scroll_content,
                                        margin=8, h_spacing=10, v_spacing=10)
        scroll.setWidget(self.scroll_content)

        # View-mode stack. Grid is the persistent base; the table and gallery
        # are built lazily on first selection and destroyed when deselected
        # (see set_view_mode / _ensure_table / _ensure_gallery / _destroy_*).
        # On a 300+ scan project an always-resident table is a lot of widgets
        # and pixmaps to hold for a view the user may never open.
        self._scans_stack = QStackedWidget()
        self._scans_stack.addWidget(scroll)                  # grid (persistent)
        self._grid_widget = scroll
        self._scans_table = None
        self._scans_gallery = None
        # Single-source-of-truth broadcast: any view's selection/visibility
        # change writes to DB then re-emits; whichever view is live resyncs.
        self.branch_visibility_changed.connect(self._on_branch_visibility_changed)
        self.step_disabled_changed.connect(self._on_step_disabled_changed)
        # OCR state changes fan out to badges + bottom-bar OCR frame.
        self.ocr_state_changed.connect(self._on_ocr_state_changed)
        scans_h.addWidget(self._scans_stack, 1)
        # Sidebar (right edge): ActivityBar + content stack.
        scans_h.addWidget(self.sidebar)

        from aglaia.gui.theme import lucide as _lucide_tab
        self.tabs.addTab(scans_tab, _lucide_tab("layout-grid", size=14), self.tr("Scans"))
        self._install_thumb_size_slider()
        # Hide the close button on tab 0 — it must stay open.
        for side in (QTabBar.ButtonPosition.RightSide,
                     QTabBar.ButtonPosition.LeftSide):
            btn = self.tabs.tabBar().tabButton(0, side)
            if btn is not None:
                btn.deleteLater()
                self.tabs.tabBar().setTabButton(0, side, None)

        outer_layout.addWidget(self.tabs, 1)

        # Per-leaf-node debug viewer cache. Re-opening the same node
        # focuses the existing tab instead of building a second one.
        self._debug_tabs: dict[int, QWidget] = {}
        # Singleton tabs — re-opening focuses the existing tab.
        self._pipeline_editor_tab: Optional[QWidget] = None
        self._dpi_dialog: Optional[QDialog] = None
        self._settings_tab: Optional[QWidget] = None
        self._freehand_tab: Optional[QWidget] = None

        # Toast overlay for "the action just succeeded but the only
        # other visual cue is that the tab closed". Parented on the
        # central widget so it floats above tab content.
        from aglaia.gui.Toast import Toast as _Toast
        self._toast = _Toast(main_widget)

        # Bottom status bar: per-worker RSS bars + pipeline % + last log line.
        from aglaia.gui.StatusBarWidget import StatusBarWidget, LogViewerWidget
        self._LogViewerWidget = LogViewerWidget  # captured for tab opening
        self.status_bar_widget = StatusBarWidget()
        self.status_bar_widget.log_clicked.connect(self._open_log_tab)
        self.status_bar_widget.settings_clicked.connect(self._on_settings_clicked)
        self.status_bar_widget.stop_clicked.connect(self._on_stop_pipeline_clicked)
        self.status_bar_widget.stop_ocr_clicked.connect(self._on_stop_ocr_clicked)
        self._outer_layout.addWidget(self.status_bar_widget)
        # Cache for the open Log tab (so a second click focuses instead
        # of building a duplicate viewer).
        self._log_tab: QWidget | None = None

        # Capture mode: keep the bottom-bar progress + stop, show the capture
        # status message. Voice control lives entirely in the capture sidebar
        # (the split Voice button), so there's no bottom-bar voice widget.
        if is_capture:
            self.status_bar_widget.use_capture_widgets(self.status_label)

        if is_capture:
            self._active_cam_id = getattr(args, "camera_id", 0)
            self.webcam_thread = WebcamThread(args.camera_id)
            self._apply_camera_transform(args.camera_id, getattr(args, 'transform', None))
            self.webcam_thread.change_pixmap_signal.connect(self.update_image)
            # Capture-flash overlay installed for the camera's lifetime
            # so voice / keyboard captures get the same visual cue SIFT
            # already had. SIFT still wraps additional draws (the
            # tracked-quad polyline) on top.
            self.webcam_thread.set_overlay_fn(self._freehand_overlay)
            self.webcam_thread.start()
            # No DPI set yet → ask now, not after the book is shot (#174).
            QTimer.singleShot(0, self.prompt_dpi_if_uncalibrated)
        else:
            self.webcam_thread = None

        self.monitor_thread = ProcessMonitor(log_queue)
        # Image events arrive batched (see ProcessMonitor) to keep the GUI
        # responsive during a large reprocess.
        self.monitor_thread.image_events_batch_signal.connect(self.on_image_events_batch)
        self.monitor_thread.snap_imported_signal.connect(self.on_scan_imported)
        self.monitor_thread.worker_started_signal.connect(self.on_worker_started)
        # Status bar wiring
        self.monitor_thread.rss_signal.connect(
            self.status_bar_widget.rss.update_values
        )
        self.monitor_thread.log_signal.connect(self._on_log_line)
        # Anything in the GUI that has no handle on this window — a plugin
        # settings dialog, a destination's refusal and the server answer
        # inside it — reaches the Log tab through this sink instead of
        # printing to a stdout the packaged app does not have.
        from aglaia.gui import gui_log
        gui_log.set_sink(self._on_log_line)
        # Live per-step pipeline timing → sidebar Pipeline tab.
        # First sample swaps the idle step list out for the live view.
        self.monitor_thread.timing_signal.connect(
            self._pipeline_tab.record_timing
        )
        # Seed the idle step list with the loaded pipeline's steps so
        # the tab has something to show before any sample lands.
        try:
            self._pipeline_tab.set_steps(
                self.pipeline_steps, self.pipeline_cards,
                default_steps(pdef or {}))
        except Exception:
            pass
        self.monitor_thread.snap_imported_signal.connect(
            self._on_status_scan_imported
        )
        self.monitor_thread.branch_ready_signal.connect(
            self._on_status_branch_ready
        )
        self.monitor_thread.start()

        # Self-heal a progress bar stuck below 100% (e.g. 309/311): once the
        # chain has been idle for a few ticks, no more branch_ready events are
        # coming, so reconcile the bar to finished. See _reconcile_progress.
        self._progress_idle_timer = QTimer(self)
        self._progress_idle_timer.setInterval(2000)
        self._progress_idle_timer.timeout.connect(self._reconcile_progress_if_idle)
        self._progress_idle_timer.start()

        # Voice control. Auto-start with --voice-control or the setting;
        # otherwise stays inactive but can be flipped on by clicking the
        # voice label in the status bar. _start_voice / _stop_voice live
        # on the class so the click handler can reuse them.
        self.voice_thread = None
        self.last_voice_cmd_time = 0
        if is_capture and (args.voice_control or self._voice_at_startup()):
            self._start_voice()

        # Load existing scans from project DB
        QTimer.singleShot(100, self.load_existing_scans)

        # Platform-aware keyboard shortcuts. `StandardKey.Quit` maps to
        # ⌘Q on macOS and Ctrl+Q elsewhere; `StandardKey.Close` to ⌘W /
        # Ctrl+W. Letter-only bindings (Q for quit, etc.) fired even when
        # an input field had focus, which is too easy to trigger by
        # accident. Modifier-gated shortcuts fix that.
        self._install_global_shortcuts()
        # Capture bindings, taken before the focused widget sees them. Must
        # be on the APPLICATION: a filter on the window is still downstream
        # of its children, which is the whole problem (#119).
        try:
            app = QApplication.instance()
            if app is not None:
                app.installEventFilter(self)
        except Exception:
            pass

    def _install_global_shortcuts(self) -> None:
        """⌘Q quit · ⌘W close project → launcher · ⌘N new · ⌘O open ·
        ⌘, settings. Built on every platform so Help (docs / bug report /
        diagnostics / about) is always reachable: macOS shows a native menu
        bar (Qt relocates Settings/Quit/About via their MenuRoles), Linux /
        Windows show an in-window menu bar. StandardKey resolves the platform
        modifier automatically."""
        self._build_menu_bar()

    def _build_menu_bar(self) -> None:
        """Native macOS menu bar. Qt relocates the PreferencesRole +
        QuitRole actions into the application menu; New/Open/Close sit in
        a standard File menu."""
        from PySide6.QtGui import QAction
        mb = self.menuBar()

        def _act(text, seq, fn, role=None):
            a = QAction(text, self)
            if seq is not None:
                a.setShortcut(QKeySequence(seq))
            if role is not None:
                a.setMenuRole(role)
            a.triggered.connect(fn)
            return a

        app_menu = mb.addMenu("Aglaïa")
        app_menu.addAction(_act(
            self.tr("Settings…"), QKeySequence.StandardKey.Preferences,
            lambda: self._on_settings_clicked(),
            QAction.MenuRole.PreferencesRole))
        app_menu.addAction(_act(
            self.tr("Quit Aglaïa"), QKeySequence.StandardKey.Quit,
            self.close, QAction.MenuRole.QuitRole))

        file_menu = mb.addMenu(self.tr("File"))
        # Disabled cue where a Save item would normally sit: Aglaïa
        # projects persist to their SQLite DB continuously, so there is no
        # manual save. Greyed-out + no shortcut so it reads as a hint.
        _autosave = _act(self.tr("No save : project autosaves"), None,
                         lambda: None)
        _autosave.setEnabled(False)
        file_menu.addAction(_autosave)
        file_menu.addSeparator()
        file_menu.addAction(_act(
            self.tr("New Project…"), QKeySequence.StandardKey.New,
            lambda: self._confirm_then_restart("new")))
        file_menu.addAction(_act(
            self.tr("Open Project…"), QKeySequence.StandardKey.Open,
            lambda: self._confirm_then_restart("open")))
        file_menu.addSeparator()
        file_menu.addAction(_act(
            self.tr("Slim-down current project…"), None,
            lambda: self._on_slim_down_in_place()))
        file_menu.addSeparator()
        # The square-x icon / this no-shortcut item returns the whole
        # project to the launcher (⌘W is Close Tab, in the View menu).
        file_menu.addAction(_act(
            self.tr("Close Project"), None,
            lambda: self._request_restart("landing")))

        # View menu — downloader, close tab, and the scans-view selector.
        from PySide6.QtGui import QActionGroup
        view_menu = mb.addMenu(self.tr("View"))
        view_menu.addAction(_act(
            self.tr("Show downloader"), None,
            lambda: self._open_model_downloader()))
        view_menu.addAction(_act(
            self.tr("Mistral OCR jobs…"), None,
            lambda: self.open_mistral_jobs_tab()))
        view_menu.addAction(_act(
            self.tr("Close Tab"), QKeySequence.StandardKey.Close,
            self._close_current_tab))
        view_menu.addSeparator()
        self._view_mode_actions = {}
        _vm_group = QActionGroup(self)
        _vm_group.setExclusive(True)
        for _label, _mode in ((self.tr("Table"), "list"),
                              (self.tr("Grid"), "grid"),
                              (self.tr("Gallery"), "gallery")):
            a = _act(_label, None,
                     lambda checked=False, m=_mode: self.set_view_mode(m))
            a.setCheckable(True)
            a.setChecked(getattr(self, "_view_mode", "grid") == _mode)
            _vm_group.addAction(a)
            view_menu.addAction(a)
            self._view_mode_actions[_mode] = a

        # Plugins menu — contributed windows grouped under the owning plugin's
        # name (so two plugins cannot collide even with the same window title),
        # plus the single way into the Plugins tab. It used to be reachable
        # from View as well, which put two identical entries in the menu bar.
        self._build_plugin_menu(mb, _act)

        help_menu = mb.addMenu(self.tr("Help"))
        help_menu.addAction(_act(
            self.tr("Aglaïa Documentation"), None, self._open_docs))
        help_menu.addAction(_act(
            self.tr("Diagnostics…"), None, lambda: self._on_diagnostics()))
        help_menu.addAction(_act(
            self.tr("Report a Bug…"), None, lambda: self._on_report_bug()))
        help_menu.addAction(_act(
            self.tr("Contact (aglaia@bibli.cc)…"), None,
            lambda: self._open_contact()))
        help_menu.addSeparator()
        help_menu.addAction(_act(
            self.tr("About Aglaïa"), None, lambda: self._open_about(),
            QAction.MenuRole.AboutRole))

    def _open_about(self) -> None:
        from aglaia.gui.AboutDialog import show_about
        show_about(self)

    def _open_docs(self) -> None:
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl
        QDesktopServices.openUrl(QUrl("https://aglaia.bibli.cc/docs"))

    def _open_contact(self) -> None:
        """Open the user's mail client to aglaia@bibli.cc (forwards to the
        maintainer). Falls back silently if no mail handler is registered."""
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl
        QDesktopServices.openUrl(QUrl(
            "mailto:aglaia@bibli.cc?subject=Agla%C3%AFa"))

    # ── launcher round-trip ────────────────────────────────────────────

    def _request_restart(self, action: str) -> None:
        """Close this project window and hand back to the launcher. The
        ``action`` ("landing" / "new" / "open") pre-navigates the
        relaunched StartupWindow; the main() loop reads it off the app
        property once this window has closed (which stops the chain)."""
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance()
        if app is not None:
            app.setProperty("aglaia_restart", action)
        self.close()

    def _confirm_then_restart(self, action: str) -> None:
        from PySide6.QtWidgets import QMessageBox
        reply = QMessageBox.question(
            self, self.tr("Close current project?"),
            self.tr("Close the current project and return to the launcher?"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._request_restart(action)

    def _on_report_bug(self) -> None:
        from aglaia.gui.BugReportDialog import open_bug_report
        open_bug_report(self)

    def _on_diagnostics(self) -> None:
        from aglaia.gui.BugReportDialog import open_diagnostics
        open_diagnostics(self)

    def _close_current_tab(self) -> None:
        """⌘W / Ctrl+W handler. Closes the active right-side tab unless
        it's the pinned Scans tab (idx 0). Re-uses the same teardown
        path as the close button on the tab itself."""
        idx = self.tabs.currentIndex()
        if idx <= 0:
            return
        self._on_tab_close_requested(idx)

    def load_existing_scans(self):
        """Rebuild widgets from the project SQLite DB (M0 source of truth)."""
        self.status_label.setText(self.tr("Loading existing scans…"))
        n_spawned = 0
        completed_scan_ids: list[int] = []
        with db_session(self.db_path) as conn:
            scans = ScanRepo(conn).list_active(newest_first=False)
            node_repo = NodeRepo(conn)
            max_idx = 0
            for scan_row in scans:
                scan_id = scan_row["id"]
                idx = int(scan_row["idx"])
                max_idx = max(max_idx, idx)
                root_node_id = scan_row["root_node_id"]
                if root_node_id is None:
                    # Orphan scan (no root node persisted) — skip widget
                    # AND don't count it toward the progress denominator,
                    # otherwise the bar reads "N/N+1 (…%)" forever.
                    continue
                root_node = node_repo.get(root_node_id)
                if root_node is None:
                    continue
                widget = self._spawn_widget(scan_id, idx, root_node["id"], root_node["image_id"],
                                            root_node["filestem"])
                n_spawned += 1
                # Replay non-root nodes as restored events
                max_step = 0
                for n in node_repo.by_scan(scan_id):
                    if n["id"] == root_node_id:
                        continue
                    max_step = max(max_step, int(n["step_idx"] or 0))
                    widget.restore_node(
                        node_id=n["id"],
                        parent_node_id=n["parent_id"],
                        image_id=n["image_id"],
                        step_name=n["step_name"] or "",
                        filestem=n["filestem"],
                        meta=_restored_review_meta(n),
                    )
                # Restore per-page hidden state from `branches.trashed_at`
                # (a branch's nodes share one filestem, so the chosen
                # node's filestem is the page's card stem).
                for b in conn.execute(
                    "SELECT chosen_node_id FROM branches "
                    "WHERE scan_id = ? AND trashed_at IS NOT NULL",
                    (scan_id,),
                ).fetchall():
                    bn = node_repo.get(b["chosen_node_id"])
                    if bn is not None:
                        widget.set_stem_trashed(bn["filestem"], True)
                # If the scan already reached the last pipeline step (or
                # the Replay/MarginSetter that follows it), it's done —
                # don't keep the spinner spinning for completed scans.
                if max_step >= len(self.pipeline_steps):
                    widget.set_processing(False)
                    completed_scan_ids.append(scan_id)

        if max_idx >= self.current_idx:
            self.current_idx = max_idx + 1
        self.status_label.setText(self.tr("Ready. Scans loaded from project DB."))
        # Seed the pipeline progress bar with the count of WIDGETS actually
        # spawned, not raw `len(scans)` — orphan rows skipped above never
        # emit branch_ready, so counting them inflates the denominator
        # forever ("10/11 (91%)" with one mystery missing scan).
        self.status_bar_widget.progress.bump_imported_if_below(n_spawned)
        # For scans that already reached the last pipeline step on disk,
        # mark them done now: the chain won't reprocess them, so
        # branch_ready won't fire. Without this the bar reads 0/N for
        # an already-finished project until a fresh capture/import hits.
        for sid in completed_scan_ids:
            self.status_bar_widget.progress.mark_done(sid)
        # Initial OCR-state pull so already-OCR'd scans light up their badges.
        self._refresh_ocr_ui()
        self._update_ocr_frame_state()
        # If the persisted view mode is `list` or `gallery`, those panes
        # were instantiated before `load_existing_scans` ran and therefore
        # showed empty. Repopulate now that the scan widgets are alive.
        self._refresh_alt_views_if_visible()

    def _spawn_widget(self, scan_id: int, idx: int, raw_node_id: int, raw_image_id: int,
                      filestem: str) -> ScanItemWidget:
        # Idempotent: race between `load_existing_scans` (T=100ms after
        # window init) and `on_scan_imported` events fired by the catchup
        # thread can otherwise spawn the same scan twice → duplicate row
        # in the scans column. Reuse the existing widget instead.
        existing = self.scan_widgets_by_scan.get(scan_id)
        if existing is not None:
            return existing
        # Look up the raw image's source DPI so the scan title can show
        # it — a quick visual consistency check that the importer / PDF
        # extractor handed in what we expected (e.g. 300 dpi, not 72).
        raw_dpi = None
        try:
            with db_session(self.db_path) as conn:
                row = ImageRepo(conn).get(raw_image_id)
                if row is not None:
                    raw_dpi = float(row["dpi"]) if row["dpi"] is not None else None
        except Exception:
            pass

        widget = ScanItemWidget(
            scan_id=scan_id,
            idx=idx,
            raw_node_id=raw_node_id,
            raw_image_id=raw_image_id,
            raw_filestem=filestem,
            pipeline_steps=self.pipeline_steps,
            thumb_loader=self.thumb_loader,
            raw_dpi=raw_dpi,
            max_card_width_px=self._card_max_width_px,
            zoom_tolerance=self._zoom_tolerance,
            # Parent the card straight to its eventual host so it never
            # exists as a parentless QWidget (which macOS would briefly
            # render as a top-level window with native chrome).
            parent=self.scroll_content,
        )
        widget.delete_requested.connect(self.delete_scan)
        widget.debug_requested.connect(self._open_debug_viewer)
        widget.final_zoom_observed.connect(self._on_card_final_zoom)
        # Per-page disable: round stage-toggle → flip override + rerun.
        # State for the toggle + band comes from a per-scan provider.
        widget.step_states_provider = self.cell_disable_states
        widget.manual_fields_provider = self.manual_fields_for_layout
        widget.step_toggle_requested.connect(self.toggle_step_disabled)
        widget.rerun_requested.connect(self._on_rerun_scan)
        # Visibility (eye) still writes branches.trashed_at so gallery +
        # table see the same hide state. (selection_changed is vestigial.)
        widget.visibility_changed.connect(self._on_card_visibility_changed)
        if self._global_zoom is not None:
            widget.set_global_zoom(self._global_zoom)
        # Mark in-flight by default — every freshly spawned widget is
        # for either a new capture / import or a reloaded scan whose
        # pipeline is about to run. `branch_ready_signal` clears it.
        widget.set_processing(True)
        # Append: oldest scans stay at the top, newest at the bottom.
        self.scroll_layout.insertWidget(self.scroll_layout.count(), widget)
        if getattr(self, "_review_filter_on", False):
            widget.set_review_filter(True)
        self.scan_widgets_by_scan[scan_id] = widget
        self.history.append(scan_id)
        # FlowLayout needs to lay out the new row before the scrollbar
        # range updates — defer the scroll-to-bottom by one event loop, and
        # latch so the range-growth path catches the new-row case too.
        self._scans_pin_bottom = True
        self._scans_pin_timer.start(self.SCANS_PIN_BOTTOM_MS)
        QTimer.singleShot(0, self._scroll_scans_to_bottom)
        return widget

    def _scroll_scans_to_bottom(self):
        bar = self._scans_scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    SCANS_PIN_BOTTOM_MS = 400
    """How long after a card is spawned the scans grid keeps following the
    bottom. Long enough to cover the layout passes triggered by the new card
    (including the thumbnail that sets its final height), short enough that a
    user who then scrolls up is left alone."""

    def _on_scans_range_changed(self, _lo: int, hi: int) -> None:
        """Finish a pending scroll-to-newest once the range has grown.

        `insertWidget` only invalidates the FlowLayout; the scroll host's
        heightForWidth — and so the scrollbar's maximum — is recomputed in a
        posted layout pass. When the new card lands on the CURRENT row the
        range doesn't move and the deferred `setValue(maximum())` lands it;
        when it opens a NEW ROW that setValue runs against the pre-growth
        maximum and silently does nothing — the reported symptom. So follow
        the range while the post-spawn latch is up.
        """
        if not getattr(self, "_scans_pin_bottom", False):
            return
        self._scans_scroll.verticalScrollBar().setValue(hi)

    def _on_rerun_scan(self, scan_id: int) -> None:
        """Re-run one scan from its raw capture.

        The reprocess controls act on the whole project, which is the wrong
        granularity for the common case: one page came out wrong, and rerunning
        three hundred to fix it is a coffee break. Manual per-page tuning
        survives the rerun — that is the point of storing it — so this replays
        the chain with the user's corrections in place."""
        try:
            self._rerun_scans_from_raw({int(scan_id)})
        except Exception as e:  # noqa: BLE001
            self._on_log_line("error", f"rerun of scan {scan_id} failed: "
                                       f"{type(e).__name__}: {e}")
            self.toast(self.tr("Could not re-run this scan. See the Log tab."),
                       6000)

    def _rerun_scans_from_raw(self, scan_ids) -> None:
        """Reprocess these scans from their raw image.

        Drops each card's per-layout columns first. `handle_event` only ever
        ADDS a stem, so a rerun that produces FEWER layouts left the extra
        ones on the card — deleting a layout still showed its thumbnail, from
        nodes the rerun had already removed from the DB (#123). The incoming
        events rebuild whatever the new run actually produces."""
        cb = self._reprocess_snaps_callback
        ids = {int(s) for s in (scan_ids or set())}
        if cb is None or not ids:
            return
        for sid in ids:
            w = self.scan_widgets_by_scan.get(sid)
            if w is None:
                continue
            try:
                w.forget_layouts()
                w.set_processing(True)
            except Exception:
                pass
        cb(ids)

    def _prepare_cards_for_rerun(self) -> int:
        """Put every card back to "only the raw source" before a project-wide
        reprocess, and spin it up. Returns how many cards were reset.

        The per-scan rerun has done this since #123; the two project-wide
        paths — Reprocess all, and Apply pipeline + reprocess — only set the
        spinner, so they kept painting a node tree the wipe was about to
        delete: ghost layouts, and pixmaps served from the previous run for
        image ids the rebuild reuses (#162). The worst of it was that a scan
        the rerun never got to looked exactly like one it finished."""
        n = 0
        for w in self.scan_widgets_by_scan.values():
            try:
                w.forget_layouts()
                w.set_processing(True)
                n += 1
            except Exception:  # noqa: BLE001 — one bad card is not a dead rerun
                continue
        return n

    def _refresh_debug_tabs(self, scan_id: int, branch_path: str,
                            node_id=None) -> None:
        """Point every open debug tab of that page-branch at the new nodes.

        Re-key `_debug_tabs` as we go: it is keyed by the leaf node id, and
        the rerun replaced it — leaving the old key would spawn a duplicate
        tab the next time the user clicks the same page."""
        tabs = getattr(self, "_debug_tabs", None)
        if not tabs:
            return
        for old_id, viewer in list(tabs.items()):
            try:
                if not viewer.reload_for(scan_id, branch_path, node_id):
                    continue
            except Exception:
                continue
            new_id = int(getattr(viewer, "leaf_node_id", old_id))
            if new_id != old_id:
                tabs.pop(old_id, None)
                tabs[new_id] = viewer

    def _reprocess_for_editor(self, scan_id: int, branch_path: str,
                              from_step: int | None = None) -> None:
        # The editor just wrote an override; the views' memoised marks are now
        # a step behind.
        self.invalidate_manual_fields(int(scan_id))
        """Rerun one page-branch after a manual-override edit.

        Same fallback ladder as `set_step_disabled`: the branch rerun resumes
        from the split point, and a scan that isn't split (or a missing branch
        callback) falls back to the whole-scan rerun rather than silently
        doing nothing. ``from_step`` is the edited node's ``step_idx``: the
        branch rerun starts there instead of at the split point (#211)."""
        # An empty branch_path means the SPLIT itself changed — the layout set
        # was edited (#118), so which branches exist is what is being decided.
        # Resuming from a split point would rerun children about to be
        # renumbered or deleted, so this one goes from raw. (`reprocess_branch`
        # happens to fall back the same way, since trunk nodes carry a NULL
        # label and never match `branch_label = ''` — but relying on that is
        # relying on an accident.)
        if not str(branch_path or ""):
            self._rerun_scans_from_raw({int(scan_id)})
            return
        cb = self._reprocess_branch_callback
        if cb is not None:
            try:
                cb(int(scan_id), str(branch_path), from_step)
                return
            except Exception:
                pass
        self._rerun_scans_from_raw({int(scan_id)})

    def _step_options_for_editor(self, step_name: str):
        """The running chain's option object for a step (`NN_name`), so the
        debug view's live dewarp preview solves with what a rerun solves
        with — calibration included (#273). None without a chain."""
        chain = getattr(self, "chain", None)
        for el in getattr(chain, "elements", None) or []:
            if el.instance_name == step_name:
                return el.options
        return None

    def _open_debug_viewer(self, node_id: int, label: str):
        """Open a debug viewer for `node_id` as a new closable tab.

        If the same leaf already has a tab, switch to it rather than
        spawning a duplicate — the debug render is ~250 ms and the user
        usually clicks the same node multiple times while iterating.
        """
        existing = self._debug_tabs.get(node_id)
        if existing is not None:
            self.tabs.setCurrentWidget(existing)
            return

        from aglaia.gui.DebugViewerTab import DebugViewerWidget
        from aglaia.gui.theme import lucide as _lucide_tab
        # The viewer is also the per-page editor (M9 #97): a manual override
        # it stores has to rerun that page-branch to be visible.
        viewer = DebugViewerWidget(self.db_path, node_id, title_hint=label,
                                   reprocess_cb=self._reprocess_for_editor,
                                   step_options_cb=self._step_options_for_editor)
        tab_label = (self.tr("Inspect · {label}").format(label=label) if label
                     else self.tr("Inspect · node {nid}").format(nid=node_id))
        idx = self.tabs.addTab(viewer, _lucide_tab("image", size=14), tab_label)
        self.tabs.setTabToolTip(idx, tab_label)
        self.tabs.setCurrentIndex(idx)
        self._debug_tabs[node_id] = viewer

    def _on_tab_close_requested(self, idx: int):
        """Close a debug / log / pipeline-editor tab. Tab 0 (Scans) has
        no close button so this is never called for it."""
        w = self.tabs.widget(idx)
        if w is None or idx == 0:
            return
        # Drop from the leaf→tab cache so the next click on that leaf
        # opens a fresh tab.
        for node_id, tab in list(self._debug_tabs.items()):
            if tab is w:
                del self._debug_tabs[node_id]
                break
        if self._log_tab is w:
            self._log_tab = None
        if getattr(self, "_pipeline_editor_tab", None) is w:
            try:
                w.stop_preview_worker()
            except Exception:
                pass
            self._set_pipeline_editor_tab(None)
        if getattr(self, "_settings_tab", None) is w:
            self._settings_tab = None
        if getattr(self, "_fix_dpi_tab", None) is w:
            self._fix_dpi_tab = None
        if getattr(self, "_mistral_jobs_tab", None) is w:
            self._mistral_jobs_tab = None
        self.tabs.removeTab(idx)
        w.deleteLater()

    def toast(self, text: str, duration_ms: int | None = None) -> None:
        """Show a brief overlay confirmation. Used after invisible
        operations (settings saved, pipeline applied, export finished)
        so the user has a quick visual receipt that the action ran."""
        if getattr(self, "_toast", None) is not None:
            self._toast.show_message(text, duration_ms)

    def _reveal_in_finder(self, path: Path) -> None:
        """Reveal a just-written export in the OS file manager so the user
        can see where it landed. Cross-platform, best-effort."""
        from aglaia.gui.path_reveal import reveal_path
        reveal_path(path)

    def resizeEvent(self, ev):  # noqa: N802 — Qt API
        super().resizeEvent(ev)
        # Reposition the toast …
        if getattr(self, "_toast", None) is not None:
            self._toast.reposition()
        # … and keep the window within the active screen (oversized restore).
        # (Merged from a second resizeEvent that used to silently shadow this
        # one, dropping the toast reposition.)
        scr = self.screen() if hasattr(self, "screen") else None
        if scr is not None:
            avail = scr.availableGeometry()
            if self.width() > avail.width() or self.height() > avail.height():
                self.setGeometry(avail)

    def update_spinner(self):
        self.spinner_idx = (self.spinner_idx + 1) % len(self.spinner_frames)
        frame = self.spinner_frames[self.spinner_idx]
        progress = f"({self.workers_started}/{self.total_workers})"
        self.loading_label.setText(self.tr("{frame} Workers loading {progress}…").format(
            frame=frame, progress=progress,
        ))

    def on_worker_started(self):
        self.workers_started += 1
        if self.workers_started >= self.total_workers:
            self.loading_label.hide()
            self.spinner_timer.stop()
            self.status_label.setText(self.tr("Ready. All workers active."))

    def _apply_camera_transform(self, cam_id, cli_transform) -> None:
        """Start the feed the way this camera was last left.

        An explicit `--transform` on the command line wins. Otherwise the rig
        has not moved since the last project, so neither should the
        correction."""
        from aglaia.gui import camera_memory as _cm
        explicit = cli_transform is not None and str(cli_transform) not in ("", "0")
        if explicit:
            self.webcam_thread.set_transform(cli_transform)
            return
        remembered = _cm.load(_cm.camera_key(cam_id or 0))
        if remembered:
            self.webcam_thread.set_transform(remembered)

    def _remember_camera_transform(self) -> None:
        from aglaia.gui import camera_memory as _cm
        w = self.webcam_thread
        if w is None:
            return
        _cm.save(_cm.camera_key(getattr(self, "_active_cam_id", 0) or 0),
                 int(w.rotation), bool(w.mirror), bool(w.flip))

    def rotate_camera(self, delta=90):
        self.webcam_thread.rotate(delta)
        self._remember_camera_transform()
        self.status_label.setText(self.tr("Rotated to {deg}°").format(deg=self.webcam_thread.rotation))

    def toggle_mirror(self):
        self.webcam_thread.toggle_mirror()
        self._remember_camera_transform()
        state = self.tr("ON") if self.webcam_thread.mirror else self.tr("OFF")
        self.status_label.setText(self.tr("Mirror: {state}").format(state=state))

    def toggle_flip(self):
        self.webcam_thread.toggle_flip()
        self._remember_camera_transform()
        state = self.tr("ON") if self.webcam_thread.flip else self.tr("OFF")
        self.status_label.setText(self.tr("Flip: {state}").format(state=state))

    def _apply_selected_transform(self):
        """Run the action picked in `transform_combo`, then scan back to
        the "—" default so the Apply button disables itself again."""
        idx = self.transform_combo.currentIndex()
        if idx <= 0:
            return
        _, _, value = self._transform_items[idx]
        if value == "mirror":
            self.toggle_mirror()
        elif value == "flip":
            self.toggle_flip()
        elif isinstance(value, int):
            self.rotate_camera(value)
        # Reset to default; the index change handler disables Apply.
        self.transform_combo.blockSignals(True)
        self.transform_combo.setCurrentIndex(0)
        self.transform_combo.blockSignals(False)
        self.btn_apply_transform.setEnabled(False)

    def _build_capture_placeholder(self) -> QWidget:
        """Capture-tab body used when the project was opened from disk
        (no webcam thread spun up at launch).

        Shows a camera picker + "Activate Capture" button. Clicking
        the button lazily builds a real ``CaptureTab`` and spins the
        ``WebcamThread`` against the chosen device — the live CaptureTab
        then replaces the placeholder inside a small QStackedWidget so
        the sidebar icon stays put and the user keeps their place in
        the project."""
        from aglaia.gui.CameraEnum import list_cameras

        host = QWidget()
        host_v = QVBoxLayout(host)
        host_v.setContentsMargins(0, 0, 0, 0)
        host_v.setSpacing(0)

        # Stack: 0 = picker, 1 = future live CaptureTab.
        stack = QStackedWidget()
        host_v.addWidget(stack)
        self._capture_stack = stack

        picker_wrap = QWidget()
        v = QVBoxLayout(picker_wrap)
        v.setContentsMargins(16, 16, 16, 16)
        v.setSpacing(10)

        title = QLabel(self.tr("Capture"))
        title.setObjectName("SectionTitle")
        v.addWidget(title)

        cam_label = QLabel(self.tr("Camera"))
        cam_label.setObjectName("FieldLabel")
        v.addWidget(cam_label)

        cam_combo = QComboBox()
        cam_combo.setMinimumHeight(28)
        cams = list_cameras() or [(0, self.tr("Default camera"))]
        for cam_id, name in cams:
            cam_combo.addItem(self.tr("{name}  (id {cid})").format(name=name, cid=cam_id), int(cam_id))
        v.addWidget(cam_combo)
        self._capture_cam_combo = cam_combo

        btn = QPushButton(self.tr("Activate capture"))
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setMinimumHeight(36)
        btn.setStyleSheet(
            f"QPushButton {{ background-color: {COLOR_BG_BUTTON}; color: {COLOR_FONT_ON_BUTTON}; "
            f"border: 1px solid {COLOR_OUTLINE_BUTTON}; border-radius: 6px; "
            "padding: 8px 14px; font-weight: 600; font-size: 13px; }"
            f"QPushButton:hover {{ background-color: {COLOR_BG_BUTTON_HOVER}; }}"
        )
        btn.clicked.connect(self._activate_capture_clicked)
        v.addWidget(btn)
        v.addStretch(1)

        stack.addWidget(picker_wrap)  # index 0
        return host

    def _activate_capture_clicked(self) -> None:
        """Slot for the placeholder's Activate button. Spins the
        ``WebcamThread`` against the picked camera, builds a real
        ``CaptureTab``, wires it the same way the launch-time
        ``is_capture`` branch does, then swaps the QStackedWidget so
        the icon now opens the live capture UI."""
        if getattr(self, "webcam_thread", None) is not None:
            return  # already activated
        cam_id = 0
        try:
            cam_id = int(self._capture_cam_combo.currentData() or 0)
        except Exception:
            cam_id = 0
        self._active_cam_id = cam_id
        try:
            self.webcam_thread = WebcamThread(cam_id)
            self.webcam_thread.change_pixmap_signal.connect(self.update_image)
            self.webcam_thread.set_overlay_fn(self._freehand_overlay)
            self.webcam_thread.start()
        except Exception as e:
            QMessageBox.critical(
                self, self.tr("Capture"),
                self.tr("Failed to start camera #{cid}: {err}").format(cid=cam_id, err=e),
            )
            self.webcam_thread = None
            return

        # Apply any launch-time transform the user passed on the CLI.
        try:
            if getattr(self.args, "transform", None):
                self._apply_camera_transform(getattr(self, '_active_cam_id', 0), getattr(self.args, 'transform', None))
        except Exception:
            pass

        ct = self._make_live_capture_tab()
        # Swap the picker for the live tab.
        self._capture_stack.addWidget(ct)  # index 1
        self._capture_stack.setCurrentIndex(1)
        self._capture_tab = ct
        self.toast("Capture activated — webcam ready.")
        self.prompt_dpi_if_uncalibrated()

    def _deactivate_capture_clicked(self) -> None:
        """Tear down the late-activated webcam session: stop the
        ``WebcamThread``, drop the live ``CaptureTab`` from the sidebar
        stack, and swap back to the picker so the user can pick a
        different device or simply free the camera."""
        wt = getattr(self, "webcam_thread", None)
        if wt is not None:
            try:
                wt.change_pixmap_signal.disconnect(self.update_image)
            except Exception:
                pass
            try:
                wt.stop()
            except Exception:
                pass
            self.webcam_thread = None
        # The next camera is a new session — possibly a new distance, so a new
        # DPI. Arm the prompt again.
        self._dpi_prompted = False
        self._focal_base = None
        ct = getattr(self, "_capture_tab", None)
        if ct is not None and hasattr(ct, "set_preview_pixmap"):
            # Cleanly toggle off any hands-free trigger before tearing
            # the widget down so the underlying worker stops too.
            try:
                if ct.btn_voice.isChecked():
                    ct.btn_voice.setChecked(False)
            except Exception:
                pass
            try:
                if ct.btn_freehand.isChecked():
                    ct.btn_freehand.setChecked(False)
            except Exception:
                pass
            try:
                self._capture_stack.removeWidget(ct)
                ct.deleteLater()
            except Exception:
                pass
        self._capture_tab = None
        # Drop legacy button aliases so reactivation rebuilds them.
        self.btn_full_calibrate = None
        self.btn_dpi_calibrate = None
        self.btn_freehand = None
        if getattr(self, "_capture_stack", None) is not None:
            self._capture_stack.setCurrentIndex(0)
        self.toast("Capture deactivated — camera released.")

    def _build_sidebar(self, is_capture: bool) -> None:
        """Construct the right-side activity bar + tab content stack.

        Builds five tabs (Capture, Import, Pipeline, OCR, Export) and
        the two bottom items (Tip dev, Settings). Pipes the
        ProcessMonitor's ``timing_signal`` into the PipelineTab's live
        timing view.
        """
        from aglaia.gui.theme import icon as _icon

        # ── Build tabs ─────────────────────────────────────────────
        # Capture tab is always the picker/stack host. In capture mode we
        # immediately build + show the live tab inside its stack (at the end
        # of this method) so the session opens straight into the preview; in
        # open-from-disk mode it stays on the picker until the user clicks
        # "Activate Capture".
        self._capture_tab = self._build_capture_placeholder()
        self._import_tab = ImportTab()
        self._pipeline_tab = PipelineTab()
        self._ocr_tab = OcrTab()
        self._export_tab = ExportTab()
        self._export_tab.inspect_page_requested.connect(self._open_debug_viewer)
        self._export_tab.set_pages_provider(self._export_rows_for_inspect,
                                            self._export_blob_for_inspect)

        # Capture-tab live wiring is handled by `_make_live_capture_tab`,
        # called either here (capture mode, at the end of this method) or
        # later from `_activate_capture_clicked` (open-from-disk).

        # ── Pipeline-tab wiring ────────────────────────────────────
        self._pipeline_tab.btn_edit.clicked.connect(self.open_pipeline_editor)
        self._pipeline_tab.timing_view.options_set.connect(self._on_step_options_set)
        self._pipeline_tab.timing_view.edit_all.connect(self._edit_step_in_full)
        self._pipeline_tab.btn_force.clicked.connect(self._on_force_rerun_clicked)
        self._pipeline_tab.btn_fix_dpi.clicked.connect(self.open_fix_dpi_tab)

        # ── OCR-tab seeding + wiring ───────────────────────────────
        try:
            from aglaia.app_data import db as _cfg
            with _cfg.session() as _conn:
                _defaults = _cfg.get(_conn, _cfg.KEY_OCR_DEFAULTS, {}) or {}
            _langs = list(_defaults.get("languages") or [])
            if _langs:
                self._ocr_tab.lang_input.set_tags(_langs)
            # A stored engine that is gated off here (apple_docs on a pre-26
            # Mac) or no longer exists keeps the tab's default selection.
            self._ocr_tab.restore_saved_engine(_defaults.get("engine"))
        except Exception:
            pass
        self._ocr_tab.run_requested.connect(self._on_ocr_run_requested)
        # Live-OCR toggle — sidebar fires a bool; we install / tear down
        # the auto-OCR scheduler accordingly.
        self._ocr_tab.live_ocr_toggled.connect(self._on_live_ocr_toggled)
        # Engine switch — mark all done runs of the OLD engine as
        # stale so badges + default OCR run mode pick them up.
        self._ocr_tab.engine_changed.connect(self._on_ocr_engine_changed)
        # Mistral batch card buttons.
        self._ocr_tab.batch_check_requested.connect(
            self._on_batch_check_requested)
        self._ocr_tab.batch_cancel_requested.connect(
            self._on_batch_cancel_requested)
        self._ocr_tab.jobs_tab_requested.connect(self.open_mistral_jobs_tab)

        # ── Export-tab wiring ──────────────────────────────────────
        self._export_tab.btn_export.clicked.connect(self._on_export_clicked)
        self._export_tab.destination_settings_requested.connect(
            self._on_destination_settings)
        self._export_tab.chk_norm_widths.stateChanged.connect(
            self._on_norm_widths_toggled
        )

        # ── Import-tab wiring ──────────────────────────────────────
        self._import_tab.import_requested.connect(self._on_sidebar_import_requested)
        self._import_tab.receive_requested.connect(self._receive_from_phone)

        # ── Assemble panel ────────────────────────────────────────
        self.sidebar = SidebarPanel(self)
        # Capture tab is ALWAYS visible — in non-capture project mode
        # the tab body is a placeholder pointing the user back to the
        # startup window. Hiding the icon entirely made the sidebar
        # look incomplete when reopening an existing project.
        self.sidebar.add_tab("capture", self._capture_tab,
                              icon_name="camera", tooltip=self.tr("Capture"))
        self.sidebar.add_tab("import", self._import_tab,
                              icon_name="download", tooltip=self.tr("Import"))
        self.sidebar.add_tab("pipeline", self._pipeline_tab,
                              icon_name="sliders-horizontal",
                              tooltip=self.tr("Pipeline"), scrollable=False)
        self.sidebar.add_tab("ocr", self._ocr_tab,
                              icon_name="scan-text", tooltip=self.tr("OCR"))
        self.sidebar.add_tab("export", self._export_tab,
                              icon_name="export", tooltip=self.tr("Export"))
        # Bottom toolbox, top-to-bottom: close project, report bug, settings.
        self.sidebar.add_bottom_action(
            "close_project", "square-x", self.tr("Close project (⌘W)"),
            lambda: self._request_restart("landing"),
        )
        self.sidebar.add_bottom_action(
            "report_bug", "bug", self.tr("Report a bug"),
            lambda: self._on_report_bug(),
        )
        self.sidebar.add_bottom_action(
            "plugins", "unplug", self.tr("Plugins"),
            lambda: self.open_plugins_tab(),
        )
        self.sidebar.add_bottom_action(
            "settings", "settings", self.tr("Settings"),
            lambda: self._on_settings_clicked(),
        )
        # Tip heart sits centred in the mid block (see ActivityBar).
        self.sidebar.add_tip_button(lambda: self._open_tip_url())
        self._show_tip_button()
        # Restore last-session tab + collapsed state if any.
        stored_tab: Optional[str] = None
        stored_collapsed = False
        try:
            from aglaia.app_data import db as _cfg
            with _cfg.session() as _conn:
                stored_tab = _cfg.get(_conn, _cfg.KEY_SIDEBAR_TAB, None)
                stored_collapsed = bool(
                    _cfg.get(_conn, _cfg.KEY_SIDEBAR_COLLAPSED, False)
                )
        except Exception:
            pass
        # A fresh capture session always opens on the Capture tab — the camera
        # controls are the whole point of entering capture mode. The stored-tab
        # restore is for *reopening a project* (viewer mode), where landing back
        # on the last tab (Export, OCR, …) is what the user wants; there, fall
        # back to pipeline when nothing is stored.
        if is_capture:
            active: Optional[str] = "capture"
        else:
            active = stored_tab if stored_tab in self.sidebar._tabs else "pipeline"
        self.sidebar.set_active(active)
        if stored_collapsed:
            self.sidebar.set_collapsed(True)
        # Persist state on every change.
        self.sidebar.state_changed.connect(self._persist_sidebar_state)

        # ── Legacy attribute aliases ──────────────────────────────
        # Old call sites keep working without per-line rewrites.
        self.ocr_frame = self._ocr_tab
        self.btn_force_rerun = self._pipeline_tab.btn_force
        self.btn_export = self._export_tab.btn_export
        self.chk_pdf_ocr_layer = self._export_tab.chk_ocr_layer
        self.chk_norm_widths = self._export_tab.chk_norm_widths

        # In capture mode, open straight into the live tab: pre-select the
        # chosen camera in the picker and build + show the live CaptureTab
        # inside the stack now. The webcam itself is started in __init__
        # (auto-start); the preview slot fills once the first frame lands.
        # "Deactivate camera" swaps the stack back to the picker, where
        # "Activate Capture" rebuilds the live tab on the chosen device.
        if is_capture:
            self._select_capture_camera(getattr(self.args, "camera_id", 0))
            ct = self._make_live_capture_tab()
            self._capture_stack.addWidget(ct)        # index 1 = live
            self._capture_stack.setCurrentIndex(1)
            self._capture_tab = ct

    def _select_capture_camera(self, cam_id) -> None:
        """Pre-select ``cam_id`` in the picker combo (best-effort)."""
        combo = getattr(self, "_capture_cam_combo", None)
        if combo is None:
            return
        try:
            cam_id = int(cam_id)
        except (TypeError, ValueError):
            return
        idx = combo.findData(cam_id)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _make_live_capture_tab(self) -> "CaptureTab":
        """Build a live ``CaptureTab``, wire its handlers, show + connect
        the Deactivate button, refresh the legacy button aliases, and kick
        off the max-zoom probe. Shared by launch-from-camera and the
        late-activation (open-from-disk) path. Does NOT touch the webcam
        thread or the stack — callers own that."""
        from aglaia.gui.theme import icon as _icon
        ct = CaptureTab()
        for ico_name, label, _ in self._transform_items:
            if ico_name is None:
                ct.transform_combo.addItem(label)
            else:
                ct.transform_combo.addItem(_icon(ico_name), label)
        ct.transform_combo.setCurrentIndex(0)
        ct.btn_full_calibrate.clicked.connect(self.calibrate_camera)
        # Full (chessboard) camera calibration isn't production-ready — disabled
        # for now. Tracked in issue #16 ("Complete calibration routine"). DPI is
        # set via the DPI-estimation dialog, which stays enabled.
        ct.btn_full_calibrate.setEnabled(False)
        ct.btn_full_calibrate.setToolTip(self.tr(
            "Full camera calibration isn't ready yet — use “Calibrate DPI”."))
        ct.btn_dpi_calibrate.clicked.connect(self.calibrate_dpi)
        ct.dpi_label.clicked.connect(self._prompt_manual_dpi)
        ct.distance_label.clicked.connect(self._prompt_manual_distance)
        ct.btn_freehand.clicked.connect(self._on_freehand_clicked)
        ct.btn_apply_transform.clicked.connect(self._apply_selected_transform)
        ct.zoom_slider.valueChanged.connect(self._on_zoom_slider)
        ct.zoom_spin.valueChanged.connect(self._on_zoom_spin)
        ct.btn_voice.toggled.connect(self._on_voice_toggle)
        # Voice is Vosk-only now — one engine, so the split button auto-hides
        # its ▾ chevron and renders as a plain toggle.
        _engines = self._available_voice_engines()
        self._voice_engine = _engines[0][0] if _engines else "vosk"
        ct.set_voice_engines(_engines, self._voice_engine)
        ct.voice_engine_changed.connect(self._on_voice_engine_changed)
        self._capture_tab = ct
        ct.edit_shortcuts_requested.connect(self._edit_shortcuts)
        try:
            self._refresh_shortcut_legend()
            ct.set_voice_command_legend(self.args.config.get("voicecontrols") or {})
        except Exception:
            pass
        # Primary capture button — same action as SPACE / voice "photo".
        ct.btn_capture.clicked.connect(self.capture)
        ct.btn_deactivate.show()
        ct.btn_deactivate.clicked.connect(self._deactivate_capture_clicked)
        # Legacy button aliases so other call sites keep working.
        self.btn_full_calibrate = ct.btn_full_calibrate
        self.btn_dpi_calibrate = ct.btn_dpi_calibrate
        self.btn_freehand = ct.btn_freehand
        self.transform_combo = ct.transform_combo
        self.btn_apply_transform = ct.btn_apply_transform
        self.zoom_slider = ct.zoom_slider
        self.zoom_spin = ct.zoom_spin
        # Webcam max-zoom resolves after the first frame.
        self._zoom_init_timer = QTimer(self)
        self._zoom_init_timer.setSingleShot(True)
        self._zoom_init_timer.timeout.connect(self._init_zoom_range)
        self._zoom_init_timer.start(1500)
        # Camera + format pickers (Continuity Camera exposes several modes).
        self._populate_capture_devices(ct)
        ct.camera_combo.currentIndexChanged.connect(self._on_capture_device_changed)
        ct.format_combo.currentIndexChanged.connect(self._on_capture_format_changed)
        # Seed the DPI readout (uncalibrated default until calibration runs).
        try:
            ct.set_dpi(self.effective_dpi(),
                       calibrated=self._dpi_base is not None, manual=False)
        except Exception:
            pass
        ct.set_distance(self.camera_distance_mm(),
                        calibrated=self._distance_mm is not None)
        return ct

    def _refresh_dpi_readout(self) -> None:
        """Push the current effective DPI into the capture tab's readout. Flags
        zoom_scaled when the live zoom differs from the calibration zoom, so the
        readout warns that the DPI is extrapolated (recalibrate for accuracy)."""
        ct = getattr(self, "_capture_tab", None)
        if ct is None or not hasattr(ct, "set_dpi"):
            return
        zoom_scaled = (self._dpi_base is not None
                       and abs(self._current_zoom() - self._dpi_cal_zoom) > 0.01)
        try:
            ct.set_dpi(self.effective_dpi(),
                       calibrated=self._dpi_base is not None,
                       manual=False, zoom_scaled=zoom_scaled)
        except Exception:
            pass

    def _prompt_manual_dpi(self) -> None:
        """Let the user type the scan DPI directly (the readout is clickable).

        Stored as a standalone override (`self._manual_dpi`), NOT a fake
        calibration — see the note where `_manual_dpi` is initialised. Also
        updates the `input_dpi` general option so the spawned workers pick the
        new value up on the `reload_params` broadcast below."""
        from PySide6.QtWidgets import QInputDialog
        cur = self.effective_dpi()
        val, ok = QInputDialog.getDouble(
            self, self.tr("Set DPI manually"),
            self.tr("Scan resolution in DPI:"),
            float(cur), 10.0, 4800.0, 0)
        if not ok:
            return
        self._apply_dpi(float(val))
        self.toast(self.tr("DPI set manually — {dpi:.0f} dpi.").format(dpi=float(val)))

    def _current_zoom(self) -> float:
        if self.webcam_thread is not None:
            return max(float(getattr(self.webcam_thread, "current_zoom", 1.0)), 1e-6)
        return 1.0

    def _apply_dpi(self, dpi: float, at_zoom: Optional[float] = None) -> None:
        """Apply a per-session scan DPI (manual entry / card / measure-distance).
        DPI is distance-dependent — NOT a camera intrinsic. ``at_zoom`` is the
        camera zoom the value was measured at; it's stored normalised to zoom=1.0
        so :meth:`effective_dpi` auto-scales as the camera zooms. Fed to workers
        via ``input_dpi``; captured scans persist their own DPI. Never written to
        camera_params.json."""
        z = float(at_zoom) if at_zoom is not None else self._current_zoom()
        z = max(z, 1e-6)
        self._dpi_base = float(dpi) / z
        self._dpi_cal_zoom = z
        self._manual_dpi = float(dpi)
        try:
            self.args.options["general"]["input_dpi"] = self.effective_dpi()
        except Exception:
            pass
        # The camera was moved: the focal length is the same, the distance not.
        if self._focal_base is not None:
            self._set_distance(self._focal_base * 25.4 / self._dpi_base)
        # Next session starts from this value, flagged uncalibrated (#208).
        from aglaia.app_data import db as _cfg
        _cfg.remember_capture_dpi(self.effective_dpi())
        if self.processing_queue:
            for _ in range(self.total_workers + 2):
                self.processing_queue.put(('reload_params',))
        self._refresh_dpi_readout()

    def _populate_capture_devices(self, ct) -> None:
        """Fill the camera + format combos and pre-select the active device.
        Signals are blocked so populating doesn't trigger a restart."""
        from aglaia.gui.CameraEnum import list_cameras, list_camera_formats
        cam_id = getattr(self, "_active_cam_id", getattr(self.args, "camera_id", 0))
        ct.camera_combo.blockSignals(True)
        ct.camera_combo.clear()
        for cid, name in (list_cameras() or [(0, "Default camera")]):
            ct.camera_combo.addItem(name, int(cid))
        i = ct.camera_combo.findData(int(cam_id))
        if i >= 0:
            ct.camera_combo.setCurrentIndex(i)
        ct.camera_combo.blockSignals(False)
        self._populate_capture_formats(ct, cam_id)

    def _populate_capture_formats(self, ct, cam_id) -> None:
        """Fill the format combo for ``cam_id``; first entry = auto-pick."""
        from aglaia.gui.CameraEnum import list_camera_formats
        ct.format_combo.blockSignals(True)
        ct.format_combo.clear()
        # First item = auto (None → WebcamThread picks widest FOV / sensor).
        ct.format_combo.addItem(self.tr("Auto (widest)"), None)
        for f in list_camera_formats(int(cam_id)):
            ct.format_combo.addItem(f["label"], int(f["index"]))
        ct.format_combo.setCurrentIndex(0)
        ct.format_combo.blockSignals(False)

    def _on_capture_device_changed(self, _idx: int) -> None:
        ct = getattr(self, "_capture_tab", None)
        if ct is None or not hasattr(ct, "camera_combo"):
            return
        cam_id = ct.camera_combo.currentData()
        if cam_id is None:
            return
        self._populate_capture_formats(ct, cam_id)   # reset to Auto for new device
        self._restart_webcam(int(cam_id), None)

    def _on_capture_format_changed(self, _idx: int) -> None:
        ct = getattr(self, "_capture_tab", None)
        if ct is None or not hasattr(ct, "format_combo"):
            return
        fmt_index = ct.format_combo.currentData()   # None = auto
        self._restart_webcam(getattr(self, "_active_cam_id", 0), fmt_index)

    def _restart_webcam(self, cam_id: int, format_index) -> None:
        """Stop the current webcam and start a fresh one on ``cam_id`` with
        the given AVFoundation format index (None = auto). Re-wires the
        preview, overlay, and transform; re-probes the zoom range."""
        self._focal_base = None      # another camera or format, another focal
        old = getattr(self, "webcam_thread", None)
        if old is not None:
            try:
                old.change_pixmap_signal.disconnect(self.update_image)
            except Exception:
                pass
            try:
                old.stop()
            except Exception:
                pass
        try:
            self.webcam_thread = WebcamThread(cam_id, format_index)
            self.webcam_thread.change_pixmap_signal.connect(self.update_image)
            self.webcam_thread.set_overlay_fn(self._freehand_overlay)
            if getattr(self.args, "transform", None):
                self._apply_camera_transform(getattr(self, '_active_cam_id', 0), getattr(self.args, 'transform', None))
            self.webcam_thread.start()
            self._active_cam_id = int(cam_id)
        except Exception as e:
            QMessageBox.critical(
                self, self.tr("Capture"),
                self.tr("Failed to start camera #{cid}: {err}").format(cid=cam_id, err=e))
            self.webcam_thread = None
            return
        # Re-probe max-zoom against the new device/format.
        self._zoom_init_timer = QTimer(self)
        self._zoom_init_timer.setSingleShot(True)
        self._zoom_init_timer.timeout.connect(self._init_zoom_range)
        self._zoom_init_timer.start(1500)

    def _persist_sidebar_state(self) -> None:
        try:
            from aglaia.app_data import db as _cfg
            with _cfg.session() as _conn:
                _cfg.set(_conn, _cfg.KEY_SIDEBAR_TAB, self.sidebar.active())
                _cfg.set(_conn, _cfg.KEY_SIDEBAR_COLLAPSED,
                         bool(self.sidebar.collapsed()))
        except Exception:
            pass

    def _show_tip_button(self) -> None:
        from aglaia.app_data import db as _cfg
        self.sidebar.set_tip_visible(not _cfg.tip_buttons_disabled())

    def _open_tip_url(self) -> None:
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl
        QDesktopServices.openUrl(QUrl("https://ko-fi.com/yb_85"))

    def _on_voice_toggle(self, on: bool) -> None:
        if on:
            self._start_voice()
        else:
            self._stop_voice()

    def _on_sidebar_import_requested(self, items, dpi: float) -> None:
        """Handle Import tab's import-button click. Fans out to the
        existing ``enqueue_image_files`` / ``enqueue_pdf_files`` workers,
        preserving the in-queue order — files land in the scans gallery
        in the same order they appear in the tab."""
        from pathlib import Path as _P
        from aglaia.workers.ImportHelpers import (
            enqueue_image_files, enqueue_pdf_files,
        )
        images = [p for p, k in items if k == "image"]
        pdfs = [p for p, k in items if k == "pdf"]
        slug = _P(self.db_path).stem or "scan"
        try:
            if images:
                enqueue_image_files(
                    db_path=self.db_path,
                    pipeline_version_id=self.pipeline_version_id,
                    slug=slug, chain=self.chain,
                    image_paths=images, default_dpi=float(dpi),
                    log_queue=self.log_queue,
                )
            if pdfs:
                enqueue_pdf_files(
                    db_path=self.db_path,
                    pipeline_version_id=self.pipeline_version_id,
                    slug=slug, chain=self.chain,
                    pdf_paths=pdfs, render_dpi=float(dpi),
                    log_queue=self.log_queue,
                )
        finally:
            self._import_tab.clear_queue()

    def _receive_from_phone(self) -> None:
        """Open the aglaia-bridge listening-mode dialog; ingest the pushed
        ``.aglbundle`` through the same import path as loose images (#47)."""
        from pathlib import Path as _P

        from aglaia.gui.bridge_receive import BridgeReceiveDialog
        from aglaia.workers.bridge_bundle import read_bundle
        from aglaia.workers.ImportHelpers import enqueue_image_files

        def ingest(zip_path: str) -> int:
            tmp = _P(zip_path)
            bundle = read_bundle(tmp, extract_dir=tmp.parent / "extract")
            slug = _P(self.db_path).stem or "scan"
            enqueue_image_files(
                db_path=self.db_path,
                pipeline_version_id=self.pipeline_version_id,
                slug=slug, chain=self.chain,
                image_paths=bundle.image_paths,
                default_dpi=float(bundle.dpi or 120.0),
                force_dpi=bundle.dpi is not None,
                log_queue=self.log_queue,
            )
            return len(bundle.pages)

        BridgeReceiveDialog(ingest, parent=self).exec()

    def _on_export_clicked(self):
        """Single Export button — dispatch by currently selected format
        card."""
        fmt = self._export_tab.current_format() or ""
        prefix = self._export_tab.SEND_PREFIX
        if fmt.startswith(prefix):
            self._export_to_destination(fmt[len(prefix):])
        elif fmt == "pdf":
            self.make_pdf("output")
        elif fmt == "markdown":
            self._export_markdown()
        elif fmt == "textpack":
            self._export_textpack()
        elif fmt == "slim":
            self._export_slim_project()

    def _export_to_destination(self, name: str) -> None:
        """Export in the format the destination card asks for, then hand the
        file over.

        Sending is not a different kind of export — it is an export whose
        destination happens to be a plugin rather than a folder. So this runs
        the ordinary export routine; the only difference is that
        `_pending_send` is armed, which sends the file to a private staging
        directory instead of asking the user to name it."""
        from aglaia.workers import destinations as dest
        d = dest.load_all().get(name)
        if d is None:
            self._warn_plugin_broken(name)
            return
        if d.missing_settings():
            self._on_destination_settings(name)
            return
        self._pending_send = name
        fmt = self._export_tab.destination_format(name)
        if fmt == "md":
            self._export_markdown()
        elif fmt == "textpack":
            self._export_textpack()
        else:
            self.make_pdf("output")

    def _warn_plugin_broken(self, name: str) -> None:
        """Tell the user a plugin will not load, and log why.

        The reason is not the same sentence for both audiences. The user
        installed this from the registry and did not break it; every failure
        here leaves them the same two options. The missing decorator, the
        exception type and the slug are for whoever wrote it, and go to the
        log."""
        from aglaia.workers import destinations as dest
        detail = dest.load_detail(name)
        if detail:
            self._on_log_line("error", f"[plugins] {name}: {detail}")
        QMessageBox.warning(
            self, self.tr("{name} cannot be used").format(name=name),
            self.tr("This plugin is damaged. Remove it from the Plugins tab, "
                    "or report it to whoever wrote it."))

    def _on_destination_settings(self, name: str) -> None:
        """Open one export plugin's settings from the Export tab."""
        from aglaia.gui.PluginsTab import PluginSettingsDialog
        from aglaia.workers import destinations as dest
        d = dest.load_all().get(name)
        if d is None:
            self._warn_plugin_broken(name)
            return
        PluginSettingsDialog(d, self).exec()
        # Its "Needs: …" line is now stale.
        self._export_tab.refresh_destinations()

    def _export_destination(self, default_name: str, title: str,
                            filt: str):
        """Where this export should be written.

        Normally: ask, because the user wants the file. But when the export
        exists only to be handed to a plugin — "Send to Calibre" — the file is
        a courier, not a deliverable. Asking for a name and a folder to put a
        file the user will never open is a dialog for nothing, and it invites
        the one failure a courier must not have: overwriting last week's
        export because both were called `Book.pdf`.

        So a send goes to a fresh private directory. The FILENAME is kept
        exactly as the save dialog would have proposed it, because it is not
        incidental — Kindle attaches it under that name and calibre reads a
        book title out of it.

        Returns None if the user cancelled the dialog.
        """
        from pathlib import Path as _P
        if not getattr(self, "_pending_send", ""):
            from PySide6.QtWidgets import QFileDialog
            default = self.args.workspace_dir / default_name
            dest, _ = QFileDialog.getSaveFileName(
                self, title, str(default), filt)
            return _P(dest) if dest else None
        import tempfile
        staged = _P(tempfile.mkdtemp(prefix="aglaia-send-")) / default_name
        self._send_staging.add(str(staged.parent))
        return staged

    def _discard_if_staged(self, path) -> bool:
        """Remove a courier file and its directory. True if it was one."""
        from pathlib import Path as _P
        import shutil
        parent = str(_P(path).parent)
        if parent not in getattr(self, "_send_staging", ()):
            return False
        self._send_staging.discard(parent)
        shutil.rmtree(parent, ignore_errors=True)
        return True

    def send_export_to_pending(self, path) -> None:
        """Called by an export path once it has written a file.

        Named rather than wired to a signal because the three export routines
        finish in three different places; each one that knows its output path
        can call this, and the ones that do not simply never send.

        The send itself runs on a worker thread. Its duration is unbounded and
        not ours: mailing a 45 MB PDF opens an SMTP session with a 60 s timeout
        and then uploads over the user's link, and a calibre server on a
        sleeping laptop answers when it answers. On the GUI thread that is a
        beach ball for as long as the far end takes."""
        name = getattr(self, "_pending_send", "")
        self._pending_send = ""
        if not name or not path:
            return
        from pathlib import Path as _P
        from aglaia.gui.plugin_jobs import DestinationJob
        from aglaia.plugin_api import BookMeta
        from aglaia.workers import destinations as dest
        d = dest.load_all().get(name)
        if d is None:
            return
        label = d.display or name
        meta = BookMeta(title=self._project_title(),
                        project_path=str(self.db_path))
        self.toast(self.tr("Sending to {name}…").format(name=label))
        self.status_label.setText(
            self.tr("Sending to {name}…").format(name=label))
        # The toast is gone in four seconds and the status bar holds one line.
        # A send is a transfer to somebody else's machine: what went where,
        # and what came back, belongs in the log, where it can still be read
        # tomorrow.
        self._on_log_line("info", f"[{name}] sending {_P(path).name} "
                                  f"({_P(path).stat().st_size / 1e6:.1f} MB)")
        # Two sends at once would be two plugin calls sharing one settings
        # object and one progress line. The overlay both says so and enforces
        # it; it comes down in `_done`, which runs whichever way the send
        # ends.
        self._export_tab.set_busy(
            self.tr("Sending to {name}…").format(name=label))

        src = _P(path)

        def _done(outcome) -> None:
            self._export_tab.set_busy("")
            # The courier copy goes whether the send worked or not: keeping it
            # helps nobody, since the user cannot find it and would not know
            # it was there.
            self._discard_if_staged(src)
            msg = outcome.message or (
                self.tr("{name}: done.").format(name=label))
            self.toast(f"{label}: {msg}" if outcome.error else msg,
                       6000 if not outcome.ok else 4000)
            line = f"[{name}] {msg}"
            if getattr(outcome, "url", ""):
                line += f" — {outcome.url}"
            detail = getattr(outcome, "detail", None)
            if detail:
                line += f" · {detail}"
            self._on_log_line("info" if outcome.ok else "error", line)
            self.status_label.setText(self.tr("Ready."))

        job = DestinationJob(lambda: d.send(src, meta), self)
        job.done.connect(_done)
        self._send_job = job
        self._track_worker(job, attr="_send_job")
        job.start()

    def _project_title(self) -> str:
        """A title for a destination, from the project file's name — the one
        piece of metadata Aglaïa always has."""
        try:
            from pathlib import Path as _P
            return _P(str(self.db_path)).stem.strip()
        except Exception:
            return ""

    def _init_zoom_range(self):
        """Pull the device max_zoom from WebcamThread once it has resolved."""
        if self.webcam_thread is None:
            return
        # Late-activated capture sessions populate the legacy aliases
        # (``self.zoom_slider`` / ``self.zoom_spin``) inside
        # ``_activate_capture_clicked``; pull from the live CaptureTab
        # as a fallback so this timer-driven slot doesn't AttributeError
        # if it fires before the alias was wired.
        zoom_slider = getattr(self, "zoom_slider", None)
        zoom_spin = getattr(self, "zoom_spin", None)
        if zoom_slider is None or zoom_spin is None:
            ct = getattr(self, "_capture_tab", None)
            if ct is not None and hasattr(ct, "zoom_slider"):
                zoom_slider = ct.zoom_slider
                zoom_spin = ct.zoom_spin
                self.zoom_slider = zoom_slider
                self.zoom_spin = zoom_spin
            else:
                return
        max_z = float(getattr(self.webcam_thread, "max_zoom", 1.0))
        cur_z = float(getattr(self.webcam_thread, "current_zoom", 1.0))
        if max_z <= 1.0:
            # Device doesn't support zoom — leave widgets disabled.
            zoom_slider.setEnabled(False)
            zoom_spin.setEnabled(False)
            return
        self.zoom_slider.blockSignals(True)
        self.zoom_spin.blockSignals(True)
        self.zoom_slider.setRange(100, int(max_z * 100))
        self.zoom_slider.setValue(int(cur_z * 100))
        self.zoom_spin.setRange(1.0, max_z)
        self.zoom_spin.setValue(cur_z)
        self.zoom_slider.blockSignals(False)
        self.zoom_spin.blockSignals(False)

    def _on_zoom_slider(self, val: int):
        if self.webcam_thread is None:
            return
        f = self.webcam_thread.set_zoom(val / 100.0)
        self.zoom_spin.blockSignals(True)
        self.zoom_spin.setValue(f)
        self.zoom_spin.blockSignals(False)
        self.status_label.setText(self.tr("Zoom: {f:.2f}x").format(f=f))
        self._refresh_dpi_readout()   # DPI scales with zoom

    def _on_zoom_spin(self, val: float):
        if self.webcam_thread is None:
            return
        f = self.webcam_thread.set_zoom(val)
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(int(f * 100))
        self.zoom_slider.blockSignals(False)
        self.status_label.setText(self.tr("Zoom: {f:.2f}x").format(f=f))
        self._refresh_dpi_readout()   # DPI scales with zoom

    def update_image(self, cv_img):
        from PySide6.QtGui import QPixmap
        pix = QPixmap.fromImage(cv_img)
        if pix.isNull() or pix.width() <= 0:
            return
        # Mirror the frame into the CaptureTab preview slot when present
        # so the sidebar's "Capture" tab shows the live camera too.
        # Done unconditionally — in open-from-disk projects the
        # left-pane video_label is None, but the sidebar CaptureTab is
        # the only surface that needs the feed.
        ct = getattr(self, "_capture_tab", None)
        if ct is not None and hasattr(ct, "set_preview_pixmap"):
            try:
                ct.set_preview_pixmap(pix)
            except Exception:
                pass
        if self.video_label is None:
            return
        # Width comes from the layout (column cap). Drive the label
        # height from the camera's native aspect so the preview shows
        # the full frame, no letterbox, no crop.
        w = self.video_label.width()
        if w <= 0:
            return
        target_h = int(round(w * pix.height() / pix.width()))
        if self.video_label.height() != target_h:
            self.video_label.setFixedHeight(target_h)
        scaled = pix.scaled(
            w, target_h,
            Qt.AspectRatioMode.IgnoreAspectRatio,  # already proportional
            Qt.TransformationMode.SmoothTransformation,
        )
        self.video_label.setPixmap(scaled)

    def update_voice_label(self, text):
        # The worker sends pre-trimmed rich-text (coloured <span> words) —
        # forward it verbatim. Splitting on whitespace here would cut through
        # the HTML tags (each span contains spaces) and corrupt the markup.
        # Only plain text gets the last-10-words trim.
        if "<span" not in text:
            words = text.split()
            if len(words) > 10:
                text = "... " + " ".join(words[-10:])
        ct = getattr(self, "_capture_tab", None)
        if ct is not None and hasattr(ct, "set_voice_transcript"):
            ct.set_voice_transcript(text)

    # ── voice engines + on/off ─────────────────────────────────────────
    def _available_voice_engines(self):
        """[(key, label)] usable on this platform. Voice control is Vosk only
        (offline, constrained grammar, cross-platform). Apple's recognizers
        were dropped: free-form transcription mishears the command words and
        SFSpeechRecognizer/SpeechAnalyzer add multi-second latency."""
        engines = [("vosk", self.tr("Vosk — offline"))]
        return engines

    def _on_voice_engine_changed(self, key: str) -> None:
        self._voice_engine = key
        if self.voice_thread is not None and self.voice_thread.isRunning():
            self._stop_voice()
            self._start_voice()

    def _start_voice(self):
        # Voice control is Vosk only (offline, constrained grammar).
        try:
            from aglaia.gui.VoiceWorkerVosk import (
                VoskVoiceWorker, HAS_VOSK, _model_dir)
        except Exception:
            HAS_VOSK, _model_dir = False, (lambda: None)
        if not HAS_VOSK:
            self._voice_unavailable(self.tr(
                "Voice control is not available in this build."),
                offer_download=False)
            return
        if _model_dir() is None:
            self._voice_unavailable(self.tr(
                "The Vosk voice model isn't downloaded yet."),
                offer_download=True)
            return
        # QThread can't restart once finished — spin a fresh worker.
        self.voice_thread = VoskVoiceWorker(self.args.config)
        self.voice_thread.command_detected.connect(self.handle_voice_command)
        self.voice_thread.transcription_update.connect(self.update_voice_label)
        self.voice_thread.start()

    def _voice_unavailable(self, message: str, *, offer_download: bool) -> None:
        """Reset the toggle + explain why voice didn't start; when a model
        download would fix it, offer to open the downloader."""
        ct = getattr(self, "_capture_tab", None)
        if ct is not None and hasattr(ct, "btn_voice"):
            ct.btn_voice.blockSignals(True)
            ct.btn_voice.setChecked(False)
            ct.btn_voice.blockSignals(False)
        from PySide6.QtWidgets import QMessageBox
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle(self.tr("Voice control"))
        box.setText(message)
        if offer_download:
            dl = box.addButton(self.tr("Open downloader"),
                               QMessageBox.ButtonRole.AcceptRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            if box.clickedButton() is dl:
                self._open_model_downloader()
        else:
            box.exec()

    def _stop_voice(self):
        t = self.voice_thread
        self.voice_thread = None
        if t is None:
            return
        # Signal the audio loop to exit, then RETAIN the QThread until it
        # actually finishes (via _track_worker → deleteLater). It runs a
        # custom run() with no event loop, so quit() is a no-op, and its
        # blocking mic read / one-time model load can outlast any short
        # wait(): dropping the reference here would GC a running QThread →
        # the fatal 'QThread: Destroyed while thread is still running' abort.
        try:
            t.stop()
        except Exception:
            pass
        self._track_worker(t)

    # ── Freehand SIFT-tracked capture ──────────────────────────────
    def _on_freehand_clicked(self, checked: bool) -> None:
        """Toolbar entry point. When toggled on, open the registration
        tab; when toggled off, stop tracking. The toggle state mirrors
        whether the tracker is live, not the tab — registration may be
        in flight while the toggle stays off until success."""
        if checked:
            self._open_freehand_tab()
            # The button stays toggled-off until registration succeeds;
            # toggle back if the user clicked while not registered.
            if self._sift_tracker is None:
                self.btn_freehand.setChecked(False)
        else:
            self._freehand_stop()

    def _open_freehand_tab(self) -> None:
        if self.webcam_thread is None:
            QMessageBox.warning(self, self.tr("Hands-free"),
                                self.tr("Hands-free capture needs the webcam preview."))
            return
        if self._freehand_tab is not None:
            self._freehand_tab.raise_()
            self._freehand_tab.activateWindow()
            return
        from aglaia.gui.CalibrationDialogs import FreehandRegistrationDialog
        # Pixel-based ROI — independent of zoom / DPI so the registration
        # box covers the same chunk of screen real estate no matter how
        # the user has framed the live preview.
        dlg = FreehandRegistrationDialog(
            self.webcam_thread, side_px=160, parent=self,
        )
        dlg.registered.connect(self._on_freehand_registered)
        dlg.finished.connect(self._close_freehand_tab)
        self._freehand_tab = dlg
        dlg.show()

    def _on_freehand_registered(self, patch, roi) -> None:
        from aglaia.workers.SiftTracker import ClickGate, SiftTracker
        if patch is None or roi is None:
            self._close_freehand_tab()
            return
        frame = self.webcam_thread.get_frame() if self.webcam_thread else None
        if frame is None:
            self._close_freehand_tab()
            return
        tracker = SiftTracker()
        n_kp = tracker.register(frame, roi)
        if n_kp < 12:
            QMessageBox.information(
                self, self.tr("Hands-free"),
                self.tr(
                    "Could not extract a stable pattern from that frame "
                    "(only {n} keypoints). Try a busier pattern."
                ).format(n=n_kp))
            return  # leave the tab open so the user can re-try
        with self._sift_state_lock:
            self._sift_tracker = tracker
            self._sift_gate = ClickGate()
            self._sift_last_pts = None
            self._sift_last_fraction = 0.0
            self._sift_roi = roi
        # 5 Hz matcher tick — combined with the in-tracker frame
        # downsample (≤960 px) this keeps the GUI thread under ~10 ms
        # per tick on Apple Silicon. The IoU-based click gate works
        # off ≥0.5 s occlusion so 5 Hz is plenty of sampling.
        self._sift_timer = QTimer(self)
        self._sift_timer.setInterval(200)
        self._sift_timer.timeout.connect(self._freehand_tick)
        self._sift_timer.start()
        self.webcam_thread.set_overlay_fn(self._freehand_overlay)
        self.btn_freehand.setChecked(True)
        self.status_label.setText(
            self.tr("Hands-free armed ({n} keypoints) — cover pattern to capture.").format(n=n_kp)
        )
        self._close_freehand_tab()

    def _close_freehand_tab(self, *_args) -> None:
        dlg = self._freehand_tab
        if dlg is None:
            return
        try:
            dlg.accept()
        except Exception:
            pass
        try:
            dlg.deleteLater()
        except Exception:
            pass
        self._freehand_tab = None

    def _freehand_stop(self) -> None:
        t = self._sift_timer
        if t is not None:
            t.stop()
        with self._sift_state_lock:
            self._sift_timer = None
            self._sift_tracker = None
            self._sift_gate = None
            self._sift_last_pts = None
            self._sift_last_fraction = 0.0
            self._sift_roi = None
            self._sift_last_quad = None
            self._sift_flash_until = 0.0
        # Keep overlay fn installed — it now also paints the shared
        # capture flash (voice / keyboard). SIFT-specific polyline drops
        # out automatically because tracker is None.
        self.status_label.setText(self.tr("Hands-free disabled."))

    def _freehand_tick(self) -> None:
        tracker = getattr(self, "_sift_tracker", None)
        gate = getattr(self, "_sift_gate", None)
        if tracker is None or gate is None:
            return
        if self.webcam_thread is None:
            return
        frame = self.webcam_thread.get_frame()
        if frame is None:
            return
        res = tracker.update(frame)
        # Hand the per-frame fraction + projected quad to the click gate;
        # the gate uses the quad to confirm the pattern came back to the
        # same spot before firing.
        fired = gate.feed(res.fraction, res.quad)
        with self._sift_state_lock:
            self._sift_last_pts = res.points
            self._sift_last_fraction = float(res.fraction)
            self._sift_last_quad = res.quad
        if fired:
            # capture() sets the shared flash flag.
            self.capture()

    def _freehand_overlay(self, bgr):
        """Runs on the webcam thread. Draws the inferred tracked-square
        as a green polyline + a green capture-fired flash on the live
        preview. Single polyline keeps the per-frame paint cost
        negligible."""
        import time as _time
        with self._sift_state_lock:
            quad = self._sift_last_quad
            pts_match = self._sift_last_pts
            flash_until = float(self._sift_flash_until)
        # Capture-fired feedback: translucent green wash + thick border
        # around the whole preview for ~450 ms.
        if flash_until > _time.monotonic():
            h, w = bgr.shape[:2]
            wash = bgr.copy()
            cv2.rectangle(wash, (0, 0), (w - 1, h - 1), (0, 220, 0), -1)
            cv2.addWeighted(wash, 0.18, bgr, 0.82, 0, dst=bgr)
            cv2.rectangle(bgr, (0, 0), (w - 1, h - 1), (0, 220, 0),
                          thickness=max(14, h // 60), lineType=cv2.LINE_AA)
        # Tracked-quad polyline. Gate on ≥10 matches so a degenerate
        # 4-match homography doesn't paint a flickering rhombus.
        n_matches = 0 if pts_match is None else len(pts_match)
        if quad is not None and len(quad) == 4 and n_matches >= 10:
            pts = quad.astype(np.int32).reshape(-1, 1, 2)
            thick = max(3, bgr.shape[0] // 90)
            cv2.polylines(bgr, [pts], isClosed=True, color=(0, 220, 0),
                          thickness=thick, lineType=cv2.LINE_AA)
        return bgr

    def _match_key(self, event, action_name) -> bool:
        """Does this key press fire `action_name`?

        Delegates to `gui.keybindings`, which compares `QKeySequence`s. The
        hand-rolled matcher this replaced looked at `event.text()` and a table
        of seven key names and NEVER at the modifiers, so a combination was
        not expressible — and a presentation remote sends combinations."""
        from aglaia.gui import keybindings as _kb
        return _kb.matches(event, self.key_bindings(), action_name)

    def key_bindings(self) -> dict:
        """The bindings in force: the user's, falling back to the YAML
        `keycontrols`. Cached — `keyPressEvent` runs on every key."""
        cached = self.__dict__.get("_key_bindings")
        if cached is None:
            from aglaia.gui import keybindings as _kb
            cached = _kb.resolve(getattr(self.args, "config", None))
            self._key_bindings = cached
        return cached

    def _edit_shortcuts(self) -> None:
        """Open the keybinding editor and apply what comes back (#103)."""
        from aglaia.gui import keybindings as _kb
        from aglaia.gui.KeybindingDialog import KeybindingDialog
        defaults = _kb.defaults_from_config(getattr(self.args, "config", None))
        dlg = KeybindingDialog(self.key_bindings(), defaults, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            _kb.save(dlg.bindings())
        except Exception as e:
            QMessageBox.warning(self, self.tr("Capture shortcuts"),
                                self.tr("Could not save: {err}").format(err=e))
            return
        self._key_bindings = None       # re-resolved on the next key press
        self._refresh_shortcut_legend()

    def _refresh_shortcut_legend(self) -> None:
        from aglaia.gui import keybindings as _kb
        ct = getattr(self, "_capture_tab", None)
        if ct is None:
            return
        try:
            ct.set_shortcut_legend(_kb.legend(self.key_bindings()))
        except Exception:
            pass

    #: What each bindable action does. One table, used by both the
    #: application-level filter and the window's own fallback.
    def _capture_actions(self) -> dict:
        return {"scan": self.capture,
                "trash": self.undo,
                "rotate": self.rotate_camera}

    def _capture_keys_have_priority(self) -> bool:
        """Should a capture binding be taken BEFORE the focused widget?

        Only while capture is genuinely in front. `keyPressEvent` is the last
        stop in Qt's propagation, so a key any focused widget accepts never
        reached the window at all: PgUp paged the list view's scroll area
        instead of capturing, and the first press after a click was eaten by
        whatever had just taken focus (#119)."""
        if not self.isActiveWindow():
            return False
        # A dialog owns the keyboard — including the keybinding recorder,
        # which must RECORD a bound key rather than fire it.
        if QApplication.activeModalWidget() is not None:
            return False
        ct = getattr(self, "_capture_tab", None)
        if ct is None or not ct.isVisible():
            return False
        from aglaia.gui import keybindings as _kb
        return not _kb.is_text_entry(QApplication.focusWidget())

    def eventFilter(self, obj, event):  # noqa: N802 — Qt API
        """Application-level capture bindings (#119).

        Installed on the QApplication, so it sees a key press before the
        focused widget does. Everything that decides whether that is
        appropriate lives in `_capture_keys_have_priority`; this only has to
        stay cheap, because it runs on every event in the process."""
        if event.type() == QEvent.Type.KeyPress:
            # Held keys must not spray captures — a remote sends discrete
            # presses, a stuck key does not.
            if not event.isAutoRepeat() and self._capture_keys_have_priority():
                from aglaia.gui import keybindings as _kb
                action = _kb.action_for(event, self.key_bindings())
                fn = self._capture_actions().get(action) if action else None
                if fn is not None:
                    fn()
                    return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event):
        # Quit is bound to the platform-standard ⌘Q / Ctrl+Q via
        # `_install_global_shortcuts`. Don't accept a bare letter here:
        # it would fire whenever an input field briefly lost focus.
        #
        # The filter above normally gets here first; this stays as the path
        # for a press that reached the window on its own (capture panel
        # hidden, filter not installed).
        if event.isAutoRepeat():
            return
        from aglaia.gui import keybindings as _kb
        fn = self._capture_actions().get(
            _kb.action_for(event, self.key_bindings()) or "")
        if fn is not None:
            fn()
            
    def handle_voice_command(self, cmd):
        if time.time() - self.last_voice_cmd_time < 1.0:
            return
        self.last_voice_cmd_time = time.time()
        
        self.status_label.setText(self.tr("Voice Command Detected: {cmd}").format(cmd=cmd.upper()))
        QTimer.singleShot(2000, lambda: self.status_label.setText(self.tr("Ready.")))

        # Run the action on the next event-loop tick, never inline. The voice
        # callback may land on the main thread; doing heavy work (capture /
        # delete) inline would block recognition until it finishes. Deferring
        # lets the callback return immediately so listening stays responsive.
        if cmd == "scan":
            QTimer.singleShot(0, self.capture)
        elif cmd == "trash":
            QTimer.singleShot(0, self.undo)
        elif cmd == "quit":
            QTimer.singleShot(0, self.close)

    def capture(self):
        if self.webcam_thread is None:
            self.status_label.setText(self.tr("Capture unavailable in this mode."))
            return
        # Shared visual cue — every capture trigger (SIFT / voice /
        # keyboard / button) flashes the preview frame. Single source of
        # truth for the flash so the timing reads the same regardless of
        # how the user fired the capture.
        import time as _time
        self._sift_flash_until = _time.monotonic() + 0.45
        if self._ocr_worker is not None and self._ocr_worker.isRunning():
            self.status_label.setText(self.tr("OCR running — capture disabled until it finishes."))
            return
        frame = self.webcam_thread.get_frame()
        if frame is None:
            return

        # Apply Undistortion if available
        if self.calibration:
            mtx = self.calibration["mtx"]
            dist = self.calibration["dist"]
            # Same geometry as the DPI calibration dialog measures in.
            frame = CaptureUndistorter(mtx, dist)(frame)

        # The dpi the panel shows: it follows the live camera zoom (#392).
        capture_dpi = self.effective_dpi()
        raw_meta = self._distance_meta()

        # Convert BGR → RGB (the chain expects RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Persist scan + root node (raw) in the project DB.
        with db_session(self.db_path) as conn:
            persister = Persister(conn)
            scan_repo = ScanRepo(conn)
            # Encode the camera id in source_ref ("webcam#<id>") so the
            # Fix-input-DPI view can show "capture #<id>" without a schema
            # change. Legacy scans carry the bare "webcam".
            _cam_id = getattr(self, "_active_cam_id", getattr(self.args, "camera_id", 0))
            scan_id = scan_repo.create(
                "capture", self.pipeline_version_id,
                source_ref=f"webcam#{_cam_id}", capture_dpi=capture_dpi,
            )
            idx_str = f"{scan_repo.get(scan_id)['idx']:03d}"
            filestem = f"{self.slug_name}_{idx_str}"
            image_id = persister.persist_image(rgb_frame, ImageType.COLOR.value, capture_dpi)
            root_node_id = persister.persist_node(
                scan_id=scan_id, parent_id=None,
                pipeline_version_id=self.pipeline_version_id,
                step_idx=0, step_name=None, processor_name=None,
                branch_label=None, depth=0, filestem=filestem, image_id=image_id,
                meta=raw_meta or None,
            )
            scan_repo.set_root(scan_id, root_node_id)

        scan_idx = int(idx_str)
        widget = self._spawn_widget(scan_id, scan_idx, root_node_id, image_id, filestem)
        widget.restore_node(node_id=root_node_id, parent_node_id=None,
                            image_id=image_id, step_name="raw", filestem=filestem, meta=None)

        # Enqueue the raw for processing as an ImageBuffer — the same shape
        # the import path uses (`ImportHelpers.enqueue_image_files`). The
        # worker loop only consumes ImageBuffers / ("routed", …) tuples; an
        # earlier ("ref", …) DB-reference form was produced here but never
        # implemented worker-side, so captures were silently never processed.
        buf = ImageBuffer(
            rgb_frame, ImageType.COLOR, dpi=capture_dpi,
            filestem=filestem, scan_id=int(scan_id),
            parent_node_id=int(root_node_id),
            pipeline_version_id=self.pipeline_version_id, depth=0,
        )
        buf.meta.update(raw_meta)
        self.processing_queue.put(buf)
        self.current_idx = max(self.current_idx, scan_idx + 1)
        self.status_label.setText(self.tr("Captured {stem}").format(stem=filestem))
        from aglaia.gui import capture_sound
        capture_sound.play_if_enabled()     # the page is saved: it can be turned
        self._scan_added_to_views(scan_id)

    def undo(self):
        if not self.history:
            self.status_label.setText(self.tr("Nothing to undo."))
            return
        last_scan_id = self.history[-1]
        self.delete_scan(last_scan_id)
        self.status_label.setText(self.tr("Undid scan {sid}").format(sid=last_scan_id))

    def delete_scan(self, scan_id: int):
        if scan_id in self.history:
            self.history.remove(scan_id)
        widget = self.scan_widgets_by_scan.pop(scan_id, None)
        if widget is not None:
            self.scroll_layout.removeWidget(widget)
            widget.deleteLater()
        # Soft-delete in DB so the scan disappears from list_active.
        with db_session(self.db_path) as conn:
            ScanRepo(conn).soft_delete(scan_id)
        self.status_label.setText(self.tr("Deleted scan #{sid}").format(sid=scan_id))
        # Drop the row from the visible alt view only (incremental). Hidden
        # views (incl. the common grid mode) do nothing and rebuild lazily
        # when selected — no 300-row rebuild on a single delete.
        self._scan_removed_from_views(scan_id)

    def on_scan_imported(self, payload: dict):
        """Background import → spawn raw widget immediately so the user sees
        the scan before any worker stage completes."""
        if not isinstance(payload, dict):
            return
        scan_id = payload.get("scan_id")
        if scan_id is None or scan_id in self.scan_widgets_by_scan:
            return
        try:
            self._spawn_widget(
                scan_id,
                int(payload.get("idx") or 0),
                int(payload.get("root_node_id") or 0),
                int(payload.get("raw_image_id") or 0),
                payload.get("filestem") or "",
            )
            idx = int(payload.get("idx") or 0)
            if idx + 1 > self.current_idx:
                self.current_idx = idx + 1
            # Incremental add to the visible alt view — importing a 300-page
            # PDF must not trigger a full table rebuild per page.
            self._scan_added_to_views(scan_id)
        except Exception:
            pass

    def on_image_event(self, payload: dict):
        """M0 dict-form event handler. Routes by scan_id."""
        if not isinstance(payload, dict):
            return
        scan_id = payload.get("scan_id")
        target = self.scan_widgets_by_scan.get(scan_id) if scan_id is not None else None
        if target is None:
            return
        target.handle_event(
            node_id=payload.get("node_id"),
            parent_node_id=payload.get("parent_node_id"),
            image_id=payload.get("image_id"),
            step_name=payload.get("event_type") or "",
            filestem=payload.get("filestem") or "",
            meta=payload.get("meta") or {},
        )

    def on_image_events_batch(self, events: list):
        """Batched image events (see ProcessMonitor.image_events_batch_signal).

        Applies each event's node registration, but defers the per-widget
        header refresh to ONCE per affected widget per batch — the dominant
        per-event cost during a large reprocess. Thumbnails already rebuild via
        each widget's coalesced refresh timer."""
        affected = set()
        widgets = self.scan_widgets_by_scan
        for payload in events:
            if not isinstance(payload, dict):
                continue
            scan_id = payload.get("scan_id")
            target = widgets.get(scan_id) if scan_id is not None else None
            if target is None:
                continue
            target.handle_event(
                node_id=payload.get("node_id"),
                parent_node_id=payload.get("parent_node_id"),
                image_id=payload.get("image_id"),
                step_name=payload.get("event_type") or "",
                filestem=payload.get("filestem") or "",
                meta=payload.get("meta") or {},
                defer_header=True,
            )
            affected.add(target)
        for w in affected:
            try:
                w.update_header()
            except Exception:
                pass

    def make_pdf(self, source_type, *, step_name: Optional[str] = None):
        """Build a PDF from DB blobs.

        source_type:
          - 'output' → chosen branch terminals (final result per scan)
          - any other → an intermediate `step_name` (also passed via step_name=)
        """
        if source_type == "output":
            suffix = ""
            step_filter = None
        else:
            step_filter = step_name or source_type
            suffix = f"_{step_filter}"

        compression = "auto"
        if hasattr(self, "_export_tab"):
            compression = self._export_tab.compression_hint()
        add_ocr_layer = bool(
            getattr(self, "chk_pdf_ocr_layer", None)
            and self.chk_pdf_ocr_layer.isEnabled()
            and self.chk_pdf_ocr_layer.isChecked()
        )
        # Tag the file with the OCR engine used when the user opted to
        # embed a text layer — makes it obvious which Aglaïa run
        # produced the searchable PDF (apple / surya / paddle).
        # Which OCR layer (engine) to embed — None = the latest layer.
        ocr_engine = self._export_tab.selected_ocr_engine() if add_ocr_layer else None
        ocr_suffix = ""
        if add_ocr_layer:
            try:
                from aglaia.workers.md_export import ocr_engine_suffix
                with db_session(self.db_path) as _conn:
                    ocr_suffix = ocr_engine_suffix(_conn, ocr_engine)
            except Exception:
                ocr_suffix = ""
        output_filename = f"{self.slug_name}{suffix}{ocr_suffix}.pdf"
        output_path = self._export_destination(
            output_filename, self.tr("Export PDF"), self.tr("PDF (*.pdf)"))
        if output_path is None:
            self._pending_send = ""
            return
        self.status_label.setText(
            self.tr("Generating PDF ({src}, {comp})…").format(src=source_type, comp=compression)
        )
        # The build itself still runs on the GUI thread, so the overlay is
        # painted by the singleShot's turn of the event loop and then stays
        # up, frozen, until the PDF is written. Frozen-with-a-caption beats
        # frozen-with-nothing: the window at least says what it is doing.
        self._export_tab.set_busy(self.tr("Generating PDF…"))
        match_page = self._export_tab.match_page_options()
        QTimer.singleShot(100, lambda: self._run_pdf_maker(
            step_filter, output_path, compression, add_ocr_layer, ocr_engine,
            match_page))

    def _export_rows_for_inspect(self):
        """The rows a PDF export would use (chosen page per branch, reading
        order) — for the Inspect page-sizes plot (#228). Without the image
        blobs: a thousand pages of them is hundreds of MB, and the plot only
        shows the thumbnail of the page under the mouse."""
        if not getattr(self, "db_path", None):
            return []
        from aglaia.workers.PDFprocessor import _select_export_rows
        try:
            with db_session(self.db_path) as conn:
                return [{k: r[k] for k in r.keys() if k != "blob"}
                        for r in _select_export_rows(conn, None)]
        except Exception:
            return []

    def _export_blob_for_inspect(self, row) -> Optional[bytes]:
        """One page's image bytes, for the Inspect tooltip thumbnail."""
        try:
            with db_session(self.db_path) as conn:
                hit = conn.execute(
                    "SELECT i.blob FROM nodes n JOIN images i ON i.id = n.image_id "
                    "WHERE n.id = ?", (int(row["node_id"]),)).fetchone()
            return bytes(hit[0]) if hit else None
        except Exception:
            return None

    def _run_pdf_maker(self, step_name: Optional[str], output_path: Path,
                       compression: str = "auto", add_ocr_layer: bool = False,
                       ocr_engine: Optional[str] = None, match_page=None):
        from aglaia.workers.page_geometry import ExcludeListError
        layer_error: Optional[OcrLayerError] = None
        exclude_error: Optional[ExcludeListError] = None
        success = False
        try:
            with db_session(self.db_path) as conn:
                success = create_pdf_from_db(
                    conn, output_path, step_name=step_name,
                    compression=compression,
                    add_ocr_layer=add_ocr_layer, engine=ocr_engine,
                    match_page=match_page,
                )
        except OcrLayerError as exc:
            # #149: the text layer could not be written — say so instead of
            # shipping a PDF that looks searchable and is not.
            layer_error = exc
        except ExcludeListError as exc:
            # The list parsed but names a page this export does not have.
            exclude_error = exc
        finally:
            # Down before the send, which puts its own caption up. Nothing
            # repaints in between, so there is no flicker — and an exception
            # here must not leave the tab locked behind a spinner.
            self._export_tab.set_busy("")
        if success:
            self.status_label.setText(self.tr("Saved: {name}").format(name=output_path.name))
            if not getattr(self, "_pending_send", ""):
                self.toast(self.tr("PDF saved — {name}").format(
                    name=output_path.name))
                self._reveal_in_finder(output_path)
            self.send_export_to_pending(output_path)
        else:
            self._pending_send = ""
            self._discard_if_staged(output_path)
            if layer_error is not None:
                self.status_label.setText(self.tr("PDF not saved: {err}").format(
                    err=str(layer_error)))
                self.toast(self.tr("PDF export failed — OCR layer incomplete."), 6000)
            elif exclude_error is not None:
                self.status_label.setText(self.tr(
                    "PDF not saved — exclude list: {err}").format(
                        err=self._export_tab.exclude_error_text(exclude_error)))
                self.toast(self.tr("PDF export failed — check the exclude list."),
                           6000)
            else:
                self.status_label.setText(self.tr("Failed to create PDF (no images)."))
                self.toast(self.tr("PDF export failed."), 3000)
        QTimer.singleShot(3000, lambda: self.status_label.setText(self.tr("Ready.")))

    def _on_slim_down_in_place(self):
        """Prune the *current* project file in place (same keep-set as the
        slim export: raw captures + chosen outputs + their OCR), dropping
        all intermediate pipeline states. Confirms first, then closes and
        reopens the project so the view rebuilds against the slimmed DB.

        The prune itself runs in main() once this window has closed (chain
        stopped → DB free); here we only gate, confirm, and arm the
        reopen round-trip."""
        from PySide6.QtWidgets import QApplication

        if self._ocr_worker is not None and self._ocr_worker.isRunning():
            QMessageBox.warning(self, self.tr("Slim-down"),
                                self.tr("Wait for the OCR pass to finish first."))
            return
        if not self._pipeline_idle():
            QMessageBox.warning(
                self, self.tr("Slim-down"),
                self.tr("Wait for the pipeline to finish before slimming down."))
            return

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(self.tr("Slim-down current project"))
        box.setText(self.tr(
            "After slimming down, the intermediate processing states are "
            "not available anymore (they can be regenerated since the "
            "originals are kept)."))
        box.setInformativeText(self.tr(
            "The current view will close and re-open."))
        cancel_btn = box.addButton(QMessageBox.StandardButton.Cancel)
        slim_btn = box.addButton(self.tr("Slim down"),
                                 QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(cancel_btn)
        box.exec()
        if box.clickedButton() is not slim_btn:
            return

        # Arm the in-place slim + reopen round-trip handled by main().
        app = QApplication.instance()
        if app is not None:
            app.setProperty("aglaia_reopen_path", str(self.db_path))
            app.setProperty("aglaia_slim_before_reopen", True)
            app.setProperty("aglaia_restart", "reopen")
        self.close()

    def _export_slim_project(self):
        """Save a pruned copy of the project DB. Asks for a destination
        path (defaulting to `<project>-slim.scanproj.sqlite`), then runs
        the slim_export pass on a worker thread so the GUI stays
        responsive on large projects."""
        from PySide6.QtWidgets import QFileDialog
        from aglaia.workers.slim_export import slim_export, default_slim_path

        if self._ocr_worker is not None and self._ocr_worker.isRunning():
            QMessageBox.warning(self, self.tr("Slim export"),
                                self.tr("Wait for the OCR pass to finish first."))
            return
        if not self._pipeline_idle():
            reply = QMessageBox.question(
                self, self.tr("Slim export"),
                self.tr(
                    "The pipeline is still running. Export the current "
                    "DB anyway? (In-flight nodes won't be in the result.)"
                ),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        from aglaia.storage import PROJECT_DIALOG_FILTER
        src = Path(self.db_path)
        default = default_slim_path(src)
        dest, _ = QFileDialog.getSaveFileName(
            self, self.tr("Export slimmed project"), str(default),
            PROJECT_DIALOG_FILTER,
        )
        if not dest:
            return
        dest_path = Path(dest)
        if dest_path == src:
            QMessageBox.warning(self, self.tr("Slim export"),
                                self.tr("Destination must differ from the active project."))
            return

        self.status_label.setText(self.tr("Building slim project…"))
        # NB: don't disable btn_export here. The done/fail callbacks are
        # dispatched via QTimer.singleShot from a worker thread (no event
        # loop) so they may never fire — which left the button greyed for
        # every format after a slim export. The modal save dialog already
        # guards against re-entry, so keep it enabled (matches PDF/MD).

        import threading as _t

        def _run():
            try:
                stats = slim_export(src, dest_path)
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                QTimer.singleShot(0, lambda: self._on_slim_export_failed(err))
                return
            QTimer.singleShot(0, lambda: self._on_slim_export_done(dest_path, stats))

        _t.Thread(target=_run, daemon=True, name="SlimExport").start()

    def _on_slim_export_done(self, dest: Path, stats: dict) -> None:
        before_mb = stats["size_before"] / (1024 * 1024)
        after_mb = stats["size_after"] / (1024 * 1024)
        msg = self.tr(
            "Slim export saved: {name}\n"
            "{after_mb:.1f} MB (was {before_mb:.1f} MB) · "
            "{kept} kept, {dropped} dropped image(s)"
        ).format(
            name=dest.name, after_mb=after_mb, before_mb=before_mb,
            kept=stats['kept_images'], dropped=stats['dropped_images'],
        )
        self.status_label.setText(self.tr("Saved: {name}").format(name=dest.name))
        self.toast(msg, 4000)
        QTimer.singleShot(3000, lambda: self.status_label.setText(self.tr("Ready.")))

    def _on_slim_export_failed(self, err: str) -> None:
        self._on_log_line("error", f"Slim export failed: {err}")
        self.status_label.setText(self.tr("Slim export failed."))
        QTimer.singleShot(3000, lambda: self.status_label.setText(self.tr("Ready.")))
        QMessageBox.critical(self, self.tr("Slim export"), err)

    def _export_markdown(self):
        from aglaia.workers.md_export import write_markdown, ocr_engine_suffix
        ocr_engine = self._export_tab.selected_ocr_engine()
        try:
            with db_session(self.db_path) as conn:
                suffix = ocr_engine_suffix(conn, ocr_engine)
        except Exception:
            suffix = ""
        output_path = self._export_destination(
            f"{self.slug_name}{suffix}.md", self.tr("Export Markdown"),
            self.tr("Markdown (*.md)"))
        if output_path is None:
            self._pending_send = ""
            return
        use_llm = bool(
            getattr(self._export_tab, "chk_llm_refine", None)
            and self._export_tab.chk_llm_refine.isEnabled()
            and self._export_tab.chk_llm_refine.isChecked()
        )
        refine = "apple_fm" if use_llm else None
        caption = (self.tr("Polishing with Apple Intelligence…") if use_llm
                   else self.tr("Writing Markdown…"))
        self.status_label.setText(caption)
        self._export_tab.set_busy(caption)
        # No deferral here as there is for the PDF, so nothing would paint the
        # overlay before the write blocks the thread.
        QApplication.processEvents()
        try:
            with db_session(self.db_path) as conn:
                ok = write_markdown(conn, output_path, refine=refine, engine=ocr_engine)
        except Exception as e:
            self._export_tab.set_busy("")
            self._pending_send = ""
            self._discard_if_staged(output_path)
            self.toast(self.tr("Markdown export failed. See the Log tab."),
                       6000)
            self._on_log_line(
                "error", f"Markdown export failed: {type(e).__name__}: {e}")
            self.status_label.setText(self.tr("Markdown export failed."))
            QTimer.singleShot(3000, lambda: self.status_label.setText(self.tr("Ready.")))
            return
        self._export_tab.set_busy("")
        if ok:
            self.status_label.setText(self.tr("Saved: {name}").format(name=output_path.name))
            if not getattr(self, "_pending_send", ""):
                self.toast(self.tr("Markdown saved — {name}").format(
                    name=output_path.name))
                self._reveal_in_finder(output_path)
            self.send_export_to_pending(output_path)
        else:
            self._pending_send = ""
            self._discard_if_staged(output_path)
            self.status_label.setText(self.tr("No OCR text to export."))
            self.toast(self.tr("Markdown export skipped — no OCR text."), 3000)
        QTimer.singleShot(3000, lambda: self.status_label.setText(self.tr("Ready.")))

    def _export_textpack(self):
        """OCR textpack for corpus (#148): source.pdf + text.md + raw OCR."""
        from aglaia.workers.PDFprocessor import OcrLayerError
        from aglaia.workers.page_geometry import ExcludeListError
        from aglaia.workers.textpack_export import (
            TextpackError, default_name, write_textpack)
        try:
            with db_session(self.db_path) as conn:
                name = default_name(conn)
        except Exception:
            name = f"{self.slug_name}_OCR.textpack"
        output_path = self._export_destination(
            name, self.tr("Export OCR textpack"),
            self.tr("Textpack (*.textpack)"))
        if output_path is None:
            self._pending_send = ""
            return
        caption = self.tr("Building OCR textpack…")
        self.status_label.setText(caption)
        self._export_tab.set_busy(caption)
        QApplication.processEvents()
        error = ""
        try:
            with db_session(self.db_path) as conn:
                write_textpack(conn, output_path,
                               compression=self._export_tab.compression_hint(),
                               engine=self._export_tab.selected_ocr_engine(),
                               match_page=self._export_tab.match_page_options())
        except (OcrLayerError, TextpackError, ExcludeListError) as e:
            error = str(e)
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        self._export_tab.set_busy("")
        if error:
            self._pending_send = ""
            self._discard_if_staged(output_path)
            self._on_log_line("error", f"Textpack export failed: {error}")
            self.status_label.setText(
                self.tr("Textpack not saved: {err}").format(err=error))
            self.toast(self.tr("Textpack export failed. See the Log tab."), 6000)
            return
        self.status_label.setText(self.tr("Saved: {name}").format(name=output_path.name))
        if not getattr(self, "_pending_send", ""):
            self.toast(self.tr("Textpack saved — {name}").format(
                name=output_path.name))
            self._reveal_in_finder(output_path)
        self.send_export_to_pending(output_path)
        QTimer.singleShot(3000, lambda: self.status_label.setText(self.tr("Ready.")))

    def refresh_norm_widths_visibility(self):
        """Show + pre-tick the checkbox when the loaded pipeline asks
        for batch width normalisation (any TrapezoidalCorrection or
        PageDewarper step with `norm_width: true`). Hide otherwise.

        Called after pipeline (re)load. Reads the current yaml from
        `pipeline_yaml_path` rather than relying on a live `args`
        attribute — that way we don't need a separate elements
        accessor on the chain.
        """
        wants = False
        if self.pipeline_yaml_path:
            try:
                import yaml as _yaml
                doc = _yaml.safe_load(
                    Path(self.pipeline_yaml_path).read_text(encoding="utf-8")
                ) or {}
                for step in doc.get("pipeline", []) or []:
                    proc = step.get("processor", "")
                    if proc not in ("TrapezoidalCorrection", "PageDewarper"):
                        continue
                    if bool((step.get("options") or {}).get("norm_width")):
                        wants = True
                        break
            except Exception:
                wants = False
        # Block stateChanged during the programmatic tick — we only
        # want the user click to trigger the batch run.
        self.chk_norm_widths.blockSignals(True)
        self.chk_norm_widths.setChecked(wants)
        self.chk_norm_widths.blockSignals(False)
        self.chk_norm_widths.setVisible(wants)

    def _on_norm_widths_toggled(self, state: int):
        from PySide6.QtCore import Qt
        if state != Qt.CheckState.Checked.value:
            return  # untick = passive; output stays in DB
        out_dir = self.args.workspace_dir / "results-norm"
        self.status_label.setText(self.tr("Normalising widths (computing scales)…"))
        QTimer.singleShot(100, lambda: self._run_blob_normalizer(out_dir))

    def _run_blob_normalizer(self, out_dir: Path):
        from aglaia.workers.BlobNormalizer import compute_scales, apply_scales
        try:
            scales = compute_scales(self.db_path)
            if not scales:
                self.status_label.setText(
                    self.tr("Normalise: no terminal images found."))
                QTimer.singleShot(3000,
                                  lambda: self.status_label.setText(self.tr("Ready.")))
                return
            self.status_label.setText(
                self.tr("Normalising widths (writing {n} files)…").format(n=len(scales)))
            QApplication.processEvents()
            n = apply_scales(self.db_path, scales, out_dir)
            self.status_label.setText(
                self.tr("Normalised {n} files → {dir}/").format(n=n, dir=out_dir.name))
        except Exception as e:
            self.status_label.setText(self.tr("Normalise failed: {err}").format(err=e))
        QTimer.singleShot(4000, lambda: self.status_label.setText(self.tr("Ready.")))


    def calibrate_camera(self):
        frame = self.webcam_thread.get_frame()
        if frame is None:
            self.status_label.setText(self.tr("Error: No frame from camera."))
            return

        if not self.is_calibrating:
            # Start fresh
            self.is_calibrating = True
            self.calibrator.reset()
            self.status_label.setText(self.tr("Calibration Mode: Capture 1/{total}").format(
                total=self.cal_target_count,
            ))

        success, msg = self.calibrator.collect_sample(frame)

        if not success:
            self.status_label.setText(self.tr("Sample failed: {msg}").format(msg=msg))
            return

        current_count = len(self.calibrator.imgpoints)

        if current_count < self.cal_target_count:
            remaining = self.cal_target_count - current_count
            if current_count == self.cal_target_count - 1:
                self.btn_full_calibrate.setText(self.tr("Last one : put the board flat, at book distance"))
                self.status_label.setText(self.tr("Prepare final sample: {n}/{total}").format(
                    n=current_count + 1, total=self.cal_target_count,
                ))
            else:
                self.btn_full_calibrate.setText(self.tr("Retake ({n} more ...)").format(n=remaining))
                self.status_label.setText(self.tr("Sample added! Capture {n}/{total}").format(
                    n=current_count + 1, total=self.cal_target_count,
                ))
        else:
            # We have enough samples, finalize
            self.status_label.setText(self.tr("Finalizing calibration... please wait."))
            self.btn_full_calibrate.setText(self.tr("Processing…"))
            self.btn_full_calibrate.setEnabled(False)
            QApplication.processEvents()

            success, mtx, dist, dpi, msg = self.calibrator.finalize_calibration()

            if success:
                h, w = frame.shape[:2]
                newcameramtx, _ = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))

                # Update persistent config/parameters
                save_calibration(mtx, dist, (h, w), new_mtx=newcameramtx)
                self.calibration = {"mtx": mtx, "dist": dist, "resolution": (h, w), "new_mtx": newcameramtx}
                self._apply_dpi(float(dpi))   # DPI is per-session, not a camera param
                self.status_label.setText(self.tr("Full Calibration Success! DPI: {dpi:.1f}").format(dpi=dpi))

                # Notify workers to reload parameters
                num_signals = self.total_workers + 2
                if self.processing_queue:
                    for _ in range(num_signals):
                        self.processing_queue.put(('reload_params',))
            else:
                self.status_label.setText(self.tr("Full Calibration Failed: {msg}").format(msg=msg))

            # Reset state
            self.is_calibrating = False
            self.btn_full_calibrate.setText(self.tr("Full calibration"))
            self.btn_full_calibrate.setEnabled(True)

    def prompt_dpi_if_uncalibrated(self) -> bool:
        """Open the DPI dialog once when a camera comes up uncalibrated.

        The capture DPI is per-session and distance-dependent — not a camera
        intrinsic — and `effective_dpi()` quietly falls back to `input_dpi`
        (100) until someone calibrates. Nothing on screen insists, so a whole
        book gets shot at the default, and `dpi_normalize_output` then takes
        every page to 300: three times the pixels that were ever captured,
        large files and soft text. By the time the export looks wrong the rig
        has moved and the DPI cannot be recovered — the pages have to be shot
        again (#174).

        So ask at the one moment the answer is cheap: the rig is in place and
        the card is to hand. Once per activation, and closing it proceeds with
        the default — this is a reminder, not a gate. Returns whether it asked,
        for the test.
        """
        if getattr(self, "webcam_thread", None) is None:
            return False
        if self._dpi_base is not None:
            return False          # already calibrated this session
        if getattr(self, "_dpi_prompted", False):
            return False
        self._dpi_prompted = True
        # Deferred: at launch this runs before the window is on screen, and a
        # dialog parented to an unshown window opens behind it.
        QTimer.singleShot(400, self.calibrate_dpi)
        return True

    def calibrate_dpi(self):
        """Open the medium DPI calibration dialog. Live preview + card
        auto-detect; two action buttons (capture-and-refine, trace-
        manually) close the dialog as soon as a calibration is
        committed."""
        if self.webcam_thread is None:
            self.status_label.setText(self.tr("No webcam available."))
            return
        existing = getattr(self, "_dpi_dialog", None)
        if existing is not None:
            existing.raise_()
            existing.activateWindow()
            return
        from aglaia.gui.CalibrationDialogs import DpiCalibrationDialog
        from aglaia.workers.CreditCardDPI import ID1_LONG_MM, ID1_SHORT_MM
        # Measure in the capture geometry: captures are undistorted (and
        # rescaled) once a camera calibration exists, so the card must be.
        cal = self.calibration
        dlg = DpiCalibrationDialog(
            self.webcam_thread,
            id1_long_mm=ID1_LONG_MM, id1_short_mm=ID1_SHORT_MM,
            undistort=CaptureUndistorter(cal["mtx"], cal["dist"]) if cal else None,
            parent=self,
        )
        dlg.calibration_committed.connect(self._on_dpi_calibration_committed)
        dlg.focal_committed.connect(self._on_focal_committed)
        dlg.finished.connect(lambda _r: setattr(self, "_dpi_dialog", None))
        self._dpi_dialog = dlg
        dlg.show()

    def _on_dpi_calibration_committed(self, dpi: float, base_dpi: float,
                                      zoom: float, frame_bgr, _quad) -> None:
        # DPI (from the card or measure-a-distance method) is a per-session,
        # distance-dependent value — NOT a camera intrinsic. Apply it as the
        # session DPI; do NOT write camera_params.json and do NOT touch the
        # camera matrix. (The previous code routed this through save_calibration
        # to a read-only relative path in the frozen app, which threw and left
        # the readout stuck at the uncalibrated 100 dpi.)
        self._apply_dpi(float(dpi), at_zoom=zoom)
        self.toast(self.tr("DPI calibrated — {dpi:.0f} dpi.").format(dpi=float(dpi)))
        # The dialog auto-closes on `accept()`; nothing more to do here.


    def _on_focal_committed(self, focal_px: float, zoom: float) -> None:
        self._focal_base = float(focal_px) / max(float(zoom), 1e-6)
        if not self._dpi_base:
            return
        # Zoom changes the focal length and the DPI alike: the distance is the
        # ratio of their values at zoom 1.
        self._set_distance(self._focal_base * 25.4 / self._dpi_base)
        self.toast(self.tr("Focal length calibrated — camera at {mm:.0f} mm.").format(
            mm=self._distance_mm))

    def _set_distance(self, mm: float) -> None:
        """Camera distance of this session, remembered for the next one."""
        self._distance_mm = float(mm)
        from aglaia.app_data import db as _cfg
        _cfg.remember_camera_distance(self._distance_mm)
        ct = getattr(self, "_capture_tab", None)
        if ct is not None and hasattr(ct, "set_distance"):
            ct.set_distance(self._distance_mm, calibrated=True)

    def camera_distance_mm(self) -> float:
        """Distance from the camera to the page: set in this session, else the
        last one set, else 300 mm (the page rectifier's default)."""
        from aglaia.app_data import db as _cfg
        return self._distance_mm or _cfg.camera_distance_default() or 300.0

    def _distance_meta(self) -> dict:
        """What a capture records of the camera distance. Nothing while it was
        never set: the pipeline's own default applies."""
        from aglaia.app_data import db as _cfg
        measured = self._distance_mm is not None
        if not measured and _cfg.camera_distance_default() is None:
            return {}
        return {"camera_distance_mm": self.camera_distance_mm(),
                "camera_distance_measured": measured}

    def _prompt_manual_distance(self) -> None:
        """Let the user type the camera distance (the readout is clickable)."""
        from PySide6.QtWidgets import QInputDialog
        val, ok = QInputDialog.getDouble(
            self, self.tr("Set the camera distance manually"),
            self.tr("Distance from the camera to the page, in mm:"),
            self.camera_distance_mm(), 100.0, 2000.0, 0)
        if not ok:
            return
        self._focal_base = None      # the typed value wins over the cards
        self._set_distance(val)
        self.toast(self.tr("Camera distance set manually — {mm:.0f} mm.").format(mm=val))

    def effective_dpi(self) -> float:
        """Current scan DPI = the calibrated base (at zoom 1.0) scaled by the
        live camera zoom. Per-session, decoupled from the camera matrix."""
        if self._dpi_base is not None:
            return float(self._dpi_base) * self._current_zoom()
        return float(self.args.options["general"].get("input_dpi", 100.0))

    # ── Pipeline editor ────────────────────────────────────────────────
    def open_fix_dpi_tab(self):
        """Open the Fix-input-DPI scans table as a closable main tab
        (singleton — re-clicking focuses the existing one)."""
        if getattr(self, "_fix_dpi_tab", None) is not None:
            self.tabs.setCurrentWidget(self._fix_dpi_tab)
            return

        def _reprocess(scan_ids: set) -> None:
            if not scan_ids:
                return
            self._rerun_scans_from_raw(set(scan_ids))
            self.status_bar_widget.progress.reset()

        from aglaia.gui.ScansDpiTab import ScansDpiTab
        from aglaia.gui.theme import lucide as _lucide_tab
        tab = ScansDpiTab(str(self.db_path), self.thumb_loader, _reprocess)
        self._fix_dpi_tab = tab
        idx = self.tabs.addTab(tab, _lucide_tab("search-alert", size=14),
                               self.tr("Fix input DPI"))
        self.tabs.setCurrentIndex(idx)

    def open_pipeline_editor(self):
        """Open the pipeline editor as a closable tab in the right-side
        strip. Only one such tab is allowed: re-clicking the action just
        focuses the existing one."""
        if not self.pipeline_yaml_path:
            QMessageBox.warning(self, self.tr("Pipeline editor"),
                                self.tr("No pipeline yaml path was set for this session."))
            return
        # Singleton: focus existing tab if it's already open.
        if getattr(self, "_pipeline_editor_tab", None) is not None:
            self.tabs.setCurrentWidget(self._pipeline_editor_tab)
            return
        try:
            initial_yaml = Path(self.pipeline_yaml_path).read_text(encoding="utf-8")
        except Exception as e:
            QMessageBox.warning(self, self.tr("Pipeline editor"),
                                self.tr("Could not load pipeline: {err}").format(err=e))
            return
        default_scan_id: Optional[int] = None
        try:
            ids = sorted(self.scan_widgets_by_scan.keys())
            if ids:
                default_scan_id = int(ids[0])
        except Exception:
            default_scan_id = None
        from aglaia.gui.PipelineEditorWidget import PipelineEditorTab
        from aglaia.gui.theme import lucide as _lucide_tab
        tab = PipelineEditorTab(
            initial_yaml, allow_reprocess=True,
            db_path=str(self.db_path) if self.db_path else None,
            default_scan_id=default_scan_id,
        )
        tab.apply_requested.connect(self._on_pipeline_tab_apply)
        tab.cancel_requested.connect(self._close_pipeline_tab)
        idx = self.tabs.addTab(tab, _lucide_tab("sliders", size=14), self.tr("Edit pipeline"))
        self.tabs.setTabToolTip(idx, self.tr("Edit pipeline"))
        self.tabs.setCurrentIndex(idx)
        self._set_pipeline_editor_tab(tab)

    def _set_pipeline_editor_tab(self, tab: Optional[QWidget]) -> None:
        """The step cards cannot be edited while the editor is open."""
        self._pipeline_editor_tab = tab
        self._pipeline_tab.timing_view.set_locked(tab is not None)

    def _edit_step_in_full(self, instance: str) -> None:
        """Open the pipeline editor on the step of this card."""
        self.open_pipeline_editor()
        tab = getattr(self, "_pipeline_editor_tab", None)
        if tab is not None and instance in self.pipeline_steps:
            tab.select_step(self.pipeline_steps.index(instance))

    def _on_step_options_set(self, instance: str, changes: dict,
                             reprocess: bool) -> None:
        """"Set" on a step card: change this step in the project's pipeline.
        The saved pipeline file, which other projects use, stays as it is."""
        idle = self._pipeline_idle_callback
        if idle is not None and not idle():
            # A new pipeline replaces the chain, and the pages still in it.
            self.toast(self.tr("Pages are still in progress. Try again when they are ready."))
            return
        from aglaia.gui.PipelineEditorWidget import dump_yaml, parse_yaml
        try:
            doc = parse_yaml(Path(self.pipeline_yaml_path).read_text(encoding="utf-8"))
            step = doc["pipeline"][self.pipeline_steps.index(instance)]
            step["options"] = {**(step.get("options") or {}), **changes}
        except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
            QMessageBox.warning(self, self.tr("Pipeline"),
                                self.tr("Could not load pipeline: {err}").format(err=e))
            return
        self._on_pipeline_tab_apply(dump_yaml(doc), reprocess)

    def _on_pipeline_tab_apply(self, new_yaml: str, reprocess: bool) -> None:
        if self._apply_pipeline_callback is None:
            QMessageBox.information(self, self.tr("Pipeline editor"),
                                    self.tr("Pipeline saved but no live-swap callback is wired."))
            Path(self.pipeline_yaml_path).write_text(new_yaml, encoding="utf-8")
            self._close_pipeline_tab()
            return
        self.status_label.setText(
            self.tr("Applying pipeline + reprocessing…") if reprocess
            else self.tr("Applying pipeline…")
        )
        # Only seed the progress bar / spinners when there's actual work
        # coming. Without reprocess the chain is swapped but no scans
        # get re-enqueued — the spinner overlay would lie about activity.
        if reprocess:
            self.status_bar_widget.progress.set_label_prefix(self.tr("Pipeline"))
            self.status_bar_widget.progress.reset()
            n_active = len(self.scan_widgets_by_scan)
            if n_active:
                self.status_bar_widget.progress.set_imported(n_active)
            for w in self.scan_widgets_by_scan.values():
                w.set_processing(True)
        try:
            self._apply_pipeline_callback(new_yaml, reprocess)
        except Exception as e:
            QMessageBox.critical(self, self.tr("Pipeline editor"),
                                 self.tr("Apply failed: {err}").format(err=e))
            return
        self.status_label.setText(self.tr("Pipeline updated."))
        self.toast(self.tr("Pipeline applied. Reprocessing started.") if reprocess
                   else self.tr("Pipeline applied."))
        self._close_pipeline_tab()
        # Reprocess path wipes ocr_runs.node_id + marks is_stale=1 in
        # `reprocess_active_scans` — broadcast so badges turn yellow now.
        if reprocess:
            self.ocr_state_changed.emit()

    def _close_pipeline_tab(self) -> None:
        tab = getattr(self, "_pipeline_editor_tab", None)
        if tab is None:
            return
        try:
            tab.stop_preview_worker()
        except Exception:
            pass
        idx = self.tabs.indexOf(tab)
        if idx >= 0:
            self.tabs.removeTab(idx)
        tab.deleteLater()
        self._set_pipeline_editor_tab(None)

    def update_pipeline_context(self, *, processing_queue, pipeline_version_id: int,
                                 reprocess: bool = False):
        """Called by the entry script after a chain rebuild — wires the new queue.

        `reprocess=True` means scans will be re-enqueued shortly; only
        in that case do we seed the progress bar + spinners. A plain
        apply (no reprocess) leaves the existing UI state alone."""
        self.processing_queue = processing_queue
        self.pipeline_version_id = pipeline_version_id
        # Pipeline yaml may have flipped the `norm_width` flag; re-evaluate.
        self.refresh_norm_widths_visibility()
        # Rebuild step list from the (possibly edited) yaml — denominator
        # used by ScanItemWidget headers must match the new chain length.
        try:
            pdef = load_pipeline_def(Path(self.pipeline_yaml_path))
        except Exception:
            pdef = None
        if pdef:
            self.pipeline_steps, self.pipeline_cards = _pipeline_rows(pdef)
            self.pipeline_length = len(self.pipeline_steps)
            # Reseed the sidebar's step list + drop stale samples so
            # the rows match the new pipeline.
            try:
                self._pipeline_tab.clear_timing()
                self._pipeline_tab.set_steps(
                    self.pipeline_steps, self.pipeline_cards,
                    default_steps(pdef))
            except Exception:
                pass
        # An edited pipeline changes the rail every card navigates. Push it
        # into the live widgets — they were built with the old one and
        # `_spawn_widget` reuses them for the session (#162). Done whether or
        # not scans are re-enqueued: a plain apply still renames the steps the
        # NEXT capture will emit.
        for w in self.scan_widgets_by_scan.values():
            try:
                w.set_pipeline_steps(self.pipeline_steps)
            except Exception:  # noqa: BLE001
                continue
        if not reprocess:
            return
        # Reprocess re-fires branch_ready but NOT scan_imported (scans exist).
        # Reseed totals from on-screen widget count, not list_active() — DB
        # orphans (root_node_id IS NULL) never produce a widget and would stall
        # the bar at "N-1/N".
        n_active = len(self.scan_widgets_by_scan)
        self.status_bar_widget.progress.reset()
        if n_active:
            self.status_bar_widget.progress.set_imported(n_active)
        # All existing scan widgets are about to be re-fed through the
        # new pipeline → drop the tree the wipe is deleting and spin them up
        # again. branch_ready clears each one as its replay finishes.
        self._prepare_cards_for_rerun()

    # ── status bar wiring ──────────────────────────────────────────────
    def _on_log_line(self, level: str, text: str):
        """Show in the status bar's compact log strip and append to any
        open log tab. ProcessMonitor's internal buffer keeps history for
        late-opened tabs.

        Lines emitted by Qt-thread workers (OcrWorker.log_line) skip the
        multiprocessing log_queue, so we ALSO need to push them into the
        rolling buffer here — otherwise a later-opened Log tab seeds
        from a buffer that's missing every OCR error / engine print.

        Nothing in here may raise. Its callers are error paths: they log the
        reason, then show the user a dialog. A log call that throws replaces a
        handled failure with an unhandled one — the user loses the dialog that
        was about to explain what happened, and gains a traceback. The status
        bar is also not up during early startup and window teardown, which is
        exactly when the interesting failures happen."""
        try:
            self.status_bar_widget.log.push(level, text)
        except Exception:
            pass
        try:
            buf = self.monitor_thread.log_buffer
            buf.append(f"[{level.upper()}] {text}")
        except Exception:
            pass
        try:
            if self._log_tab is not None:
                self._log_tab.append(level, text)
        except Exception:
            pass
        # Always reaches somewhere readable, even with no window left.
        if str(level).lower() in ("error", "warning"):
            print(f"[{level.upper()}] {text}", file=sys.stderr)

    def _on_status_scan_imported(self, _payload: dict):
        # Pipeline activity resumed — make sure the bar header reads
        # "Pipeline" again even if the previous run was an OCR pass.
        self.status_bar_widget.progress.set_label_prefix(self.tr("Pipeline"))
        sid = _payload.get("scan_id") if isinstance(_payload, dict) else None
        self.status_bar_widget.progress.note_imported(sid)
        self._update_ocr_frame_state()

    def _reconcile_progress_if_idle(self):
        """Snap a stuck progress bar to 100% AND clear stuck per-card spinners
        once the chain has gone idle.

        `done`/`total` are independent event counters that can permanently
        desync (a scan completes on disk but its branch_ready never reaches the
        bar — partial-open, mid-run re-enable, a dropped event). The per-card
        spinner has the SAME failure: it's cleared only by branch_ready, so a
        dropped event leaves one card dimmed + spinning forever even after the
        chain is idle and the bar reads 100% (observed: one stuck card at
        175/175). Polling the chain's idle state and requiring a few
        consecutive idle ticks (so a slow single stage doesn't trip it) lets us
        reconcile both without chasing every off-by-one cause. The card sweep
        runs even when the bar is already finished — that is exactly the stuck
        state."""
        cb = self._pipeline_idle_callback
        if cb is None:
            return
        try:
            idle = bool(cb())
        except Exception:
            idle = False
        if not idle:
            self._progress_idle_ticks = 0
            return
        self._progress_idle_ticks += 1
        if self._progress_idle_ticks < 3:   # need ~6 s of sustained idle
            return
        self._progress_idle_ticks = 0
        bar = getattr(self.status_bar_widget, "progress", None)
        if bar is not None and not bar.is_finished():
            bar.force_complete()
        # Sweep any card left spinning despite an idle chain (dropped
        # branch_ready). set_processing(False) is idempotent / cheap.
        for w in self.scan_widgets_by_scan.values():
            try:
                if getattr(w, "_is_processing", False):
                    w.set_processing(False)
            except Exception:
                pass
        self._report_scans_left_unprocessed()

    def _report_scans_left_unprocessed(self) -> None:
        """Name the scans the finished run produced nothing for.

        Forcing the bar to 100% and clearing the spinners is how this method
        rescues a dropped event — and it is also how a run that genuinely lost
        work reports itself complete. A reprocess wipes each scan's subtree
        before re-enqueuing it, so a scan the chain never got back to is left
        holding its raw node and nothing else; on screen it is identical to a
        finished one. One such run lost 35 of 121 scans and said 100%, and the
        hole only surfaced at export (#162).

        The DB is the only honest source here, so ask it: an active scan with
        no branch row produced no output. Said once per hole, not once per
        idle tick — the state does not change until something reruns."""
        try:
            with db_session(str(self.db_path)) as conn:
                rows = conn.execute(
                    "SELECT s.idx FROM scans s "
                    " WHERE s.deleted_at IS NULL "
                    "   AND NOT EXISTS (SELECT 1 FROM branches b "
                    "                    WHERE b.scan_id = s.id "
                    "                      AND b.trashed_at IS NULL) "
                    " ORDER BY s.idx"
                ).fetchall()
        except Exception as e:  # noqa: BLE001 — a failed check is not a failed run
            self._on_log_line("warning",
                              f"could not check for unprocessed scans: {e}")
            return
        missing = [int(r["idx"]) for r in rows]
        if missing == getattr(self, "_reported_unprocessed", None):
            return
        self._reported_unprocessed = missing
        if not missing:
            return
        shown = ", ".join(str(i) for i in missing[:12])
        more = f" (+{len(missing) - 12})" if len(missing) > 12 else ""
        self._on_log_line(
            "warning",
            f"{len(missing)} scan(s) have no output after the run: "
            f"{shown}{more}. Re-run them from their cards, or use "
            f"Reprocess all.")
        self.toast(self.tr("{n} scans produced no pages. See the Log tab.")
                   .format(n=len(missing)), 8000)

    def _on_status_branch_ready(self, payload: dict):
        scan_id = payload.get("scan_id")
        self.status_bar_widget.progress.mark_done(scan_id)
        # Clear the in-flight spinner / dim on the matching scan widget.
        # A multi-branch scan reaches branch_ready once per branch, but
        # `set_processing(False)` is idempotent so extra fires are cheap.
        if scan_id is not None:
            # A (re)processed scan has FRESH node ids. cell_disable_states is
            # memoised per scan and keyed by node id, so drop this scan's entry
            # — otherwise the stale map misses every new node, every round
            # stage-toggle resolves to (toggleable=False) and locks, and since a
            # locked button can't fire set_step_disabled the cache never clears:
            # the per-page disable stays dead after any processing/reprocess.
            self.__dict__.get("_cell_disable_cache", {}).pop(int(scan_id), None)
            # Same reason for the manual-override marks: a rerun rewrites the
            # nodes the views key their cues by.
            self.invalidate_manual_fields(int(scan_id))
            w = self.scan_widgets_by_scan.get(int(scan_id))
            if w is not None:
                w.set_processing(False)   # per-scan spinner clear — immediate
            # An open debug/editor tab is looking at nodes this rerun just
            # replaced. Re-target it, or it keeps showing the pre-edit chain
            # and the manual editor reads as broken (M9 #97).
            self._refresh_debug_tabs(
                int(scan_id), str(payload.get("branch_path") or ""),
                payload.get("chosen_node_id"))
        # The expensive bits — OCR badge fan-out (DB queries) + a full
        # ScansTableView.refresh() (rebuild every block, re-decode every
        # thumb) — are THROTTLED to ~1 per 150 ms. A 100-page × 8-branch
        # batch fires branch_ready hundreds of times; refreshing per event
        # was a GUI-thread storm. Leading-edge + re-arm = at most one refresh
        # per window, with a final one ~150 ms after the last branch.
        t = getattr(self, "_batch_refresh_timer", None)
        if t is None:
            t = QTimer(self)
            t.setSingleShot(True)
            t.setInterval(150)
            t.timeout.connect(self._do_batch_refresh)
            self._batch_refresh_timer = t
        if not t.isActive():
            t.start()
        # Live-OCR: a freshly-finished branch is fair game for auto-OCR
        # once the 10 s grace window elapses (gives the user time to
        # delete the scan first). The debounce timer collapses several
        # branch_ready events in a row into a single OCR pass.
        self._maybe_schedule_live_ocr()

    def _do_batch_refresh(self) -> None:
        """Coalesced badge + alt-view refresh (throttled branch_ready storm)."""
        self.ocr_state_changed.emit()
        self._refresh_alt_views_if_visible()

    def _scan_added_to_views(self, scan_id: int) -> None:
        """One scan appeared (capture / import) → add its row to the visible
        alt view only. Grid already has the live widget; hidden views rebuild
        lazily on `set_view_mode`. Incremental so a 300+ scan table doesn't
        rebuild on every photo."""
        mode = getattr(self, "_view_mode", "grid")
        if mode == "list" and self._scans_table is not None:
            try:
                self._scans_table.add_snap(int(scan_id))
            except Exception:
                pass
        elif mode == "gallery" and self._scans_gallery is not None:
            try:
                # A brand-new scan is what the user wants to look at — the
                # gallery showing only one scan at a time otherwise stays
                # parked on whatever was focused and the capture looks lost.
                # `jump_to_latest` also puts the gallery in follow mode, so it
                # advances through the stages as this scan's nodes land
                # (see ScansGalleryView.reload).
                self._scans_gallery.reload(jump_to_latest=True)
            except Exception:
                pass

    def _scan_removed_from_views(self, scan_id: int) -> None:
        """One scan deleted → drop its row from the visible alt view only.
        Grid widget is removed by the caller; hidden views rebuild lazily."""
        mode = getattr(self, "_view_mode", "grid")
        if mode == "list" and self._scans_table is not None:
            try:
                self._scans_table.remove_snap(int(scan_id))
            except Exception:
                pass
        elif mode == "gallery" and self._scans_gallery is not None:
            try:
                self._scans_gallery.reload()
            except Exception:
                pass

    def _refresh_alt_views_if_visible(self) -> None:
        """Push fresh data into whichever view is currently shown.
        Grid uses the live widgets, no refresh needed."""
        mode = getattr(self, "_view_mode", "grid")
        if mode == "list" and self._scans_table is not None:
            self._scans_table.refresh()
        elif mode == "gallery" and self._scans_gallery is not None:
            # Preserve the user's current focus across background events
            # (branch_ready, OCR). Yanking them to the newest scan
            # mid-review is annoying. `reload()` without `jump_to_latest`
            # keeps `prev_scan` + `prev_stage` — unless the gallery is still
            # following a just-captured scan, in which case it advances that
            # scan's stage as nodes land (see ScansGalleryView.reload).
            # `invalidate_nodes`: branch_ready means a (re)processed scan
            # just landed new node ids — drop the cached node_ids so the
            # per-stage toggle doesn't point at a dead node.
            self._scans_gallery.reload(invalidate_nodes=True)

    # ── live-OCR debounced scheduler ──────────────────────────────────

    LIVE_OCR_GRACE_MS = 10_000
    """Wall-time grace after the last branch_ready before the auto-OCR
    fires. Lets the user delete an unwanted scan before any OCR token
    cost is spent. Restarts on every fresh branch_ready, so a burst of
    8 pages produces a single batched run 10 s after the last one."""

    def _on_ocr_engine_changed(self, new_engine: str) -> None:
        """Flip every done OCR row produced by a different engine to
        ``is_stale = 1``. Triggered when the user picks a new engine
        in the sidebar — the badges + Run-OCR-default mode then treat
        old rows as needing re-OCR, which matches the user's intent
        of "switching engines invalidates the prior output"."""
        if not new_engine:
            return
        # Remember the pick so it's the default selection next launch
        # ("last used"). Stored in the config DB's OCR defaults.
        try:
            from aglaia.app_data import db as _cfg
            with _cfg.session() as _conn:
                _d = _cfg.get(_conn, _cfg.KEY_OCR_DEFAULTS, {}) or {}
                _d["engine"] = new_engine
                _cfg.set(_conn, _cfg.KEY_OCR_DEFAULTS, _d)
                _conn.commit()
        except Exception:
            pass
        try:
            with db_session(str(self.db_path)) as conn:
                n = OcrRepo(conn).mark_stale_for_engine_switch(new_engine)
        except Exception as e:
            self._on_log_line(
                "error", f"engine switch → stale-update failed: {e}"
            )
            return
        if n > 0:
            self._on_log_line(
                "info",
                f"engine → {new_engine}: marked {n} previous OCR "
                "row(s) as stale",
            )
        self.ocr_state_changed.emit()
        self._refresh_alt_views_if_visible()

    def _on_live_ocr_toggled(self, on: bool) -> None:
        """Wired from OcrTab's checkbox. When the user flips off mid-
        debounce, cancel any pending timer so we don't surprise them
        with a delayed OCR pass."""
        if on:
            # The OCR pass is kicked from ``_maybe_schedule_live_ocr``
            # which is called on every branch_ready. Nothing to do here
            # except make sure no stale timer survives a toggle cycle.
            return
        timer = getattr(self, "_live_ocr_timer", None)
        if timer is not None and timer.isActive():
            timer.stop()

    def _maybe_schedule_live_ocr(self) -> None:
        ocr_tab = getattr(self, "_ocr_tab", None)
        if ocr_tab is None or not ocr_tab.is_live_ocr_on():
            return
        # Lazy-init: keep one shared timer + restart on every fresh
        # event so we batch within the grace window.
        timer = getattr(self, "_live_ocr_timer", None)
        if timer is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(self._fire_live_ocr)
            self._live_ocr_timer = timer
        timer.start(self.LIVE_OCR_GRACE_MS)

    def _fire_live_ocr(self) -> None:
        """Run an OCR pass only on branches that still have no OCR
        history. Concurrent with pipeline workers — Apple Vision is
        cheap; Surya/Paddle's extra ~700 MB of weights fits the M4
        16 GB unified mem budget alongside the chain workers. Only
        bails when another OCR worker is already in flight, so we
        don't stomp it; the next branch_ready re-arms the timer."""
        ocr_tab = getattr(self, "_ocr_tab", None)
        if ocr_tab is None or not ocr_tab.is_live_ocr_on():
            return
        if (self._ocr_worker is not None
                and self._ocr_worker.isRunning()):
            # Another OCR pass is mid-flight — re-arm. When it ends,
            # the next branch_ready will trigger a fresh debounce.
            self._maybe_schedule_live_ocr()
            return
        # Mode MISSING = only branches without any prior OCR. Avoids
        # eating cycles re-OCRing pages the user kept from a stale pass.
        engine = ocr_tab.engine_group.current_key() or "apple_vision"
        langs = list(ocr_tab.lang_input.tags() or [])
        comp = ocr_tab.current_complement()
        self._on_ocr_run_requested(engine, langs, OcrWorker.MODE_MISSING, comp)

    def _pipeline_idle(self) -> bool:
        """True iff no pipeline worker is currently processing a scan
        and no OCR worker is in flight. Drives the OCR run button's
        enabled state — pipeline + OCR are mutually exclusive.

        Uses scan-widget processing state rather than bar counts so the
        gate doesn't lock up after edge cases like an OCR run with
        nothing to do (which leaves the bar at 0/0)."""
        if self._ocr_worker is not None and self._ocr_worker.isRunning():
            return False
        for w in self.scan_widgets_by_scan.values():
            if w.is_processing():
                return False
        return True

    def _update_ocr_frame_state(self) -> None:
        if not hasattr(self, "ocr_frame"):
            return
        if self._ocr_worker is not None and self._ocr_worker.isRunning():
            self.ocr_frame.set_ocr_running(True)
            self._update_stop_btn_state(False)
            self._update_ocr_stop_btn_state(True)
            return
        pipeline_running = not self._pipeline_idle()
        self.ocr_frame.set_pipeline_running(pipeline_running)
        self._update_stop_btn_state(pipeline_running)
        self._update_ocr_stop_btn_state(False)
        # Reflect any pending Mistral batch job on the OCR card (also gates
        # the Run button when a batch is in flight).
        self._refresh_batch_card()
        # DB-derived pending counts → keeps the OCR frame in sync with
        # whatever the badges show. Single source of truth.
        if not pipeline_running:
            try:
                with db_session(str(self.db_path)) as conn:
                    state = OcrRepo(conn).branch_status_map()
                missing = sum(1 for v in state.values() if v["state"] == "none")
                stale = sum(1 for v in state.values() if v["state"] == "stale")
                self.ocr_frame.set_pending_count(missing, stale)
            except Exception:
                pass

    def _update_stop_btn_state(self, running: bool) -> None:
        bar = getattr(self, "status_bar_widget", None)
        if bar is None:
            return
        bar.set_pipeline_running(bool(running))

    def _update_ocr_stop_btn_state(self, running: bool) -> None:
        bar = getattr(self, "status_bar_widget", None)
        if bar is None:
            return
        bar.set_ocr_running(bool(running))

    def _on_stop_ocr_clicked(self) -> None:
        w = self._ocr_worker
        if w is None or not w.isRunning():
            return
        try:
            w.cancel()
            self.status_label.setText(self.tr("Stopping OCR…"))
        except Exception:
            pass

    def _on_force_rerun_clicked(self) -> None:
        if self._force_reprocess_callback is None:
            self.toast(self.tr("Force rerun not wired in this build."))
            return
        if not self.scan_widgets_by_scan:
            self.toast(self.tr("No scans to reprocess."))
            return
        n = len(self.scan_widgets_by_scan)
        msg = self.tr(
            "Reprocess every active scan ({n})?\n\n"
            "This wipes every branch + intermediate node for those "
            "scans (including any page selection) and re-enqueues "
            "the raw inputs."
        ).format(n=n)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(self.tr("Force rerun"))
        box.setText(msg)
        box.setInformativeText(self.tr(
            "Manual per-page tuning (deskew angle, page ROI, dewarp curl) "
            "survives a rerun — the pages come back as you corrected them. "
            "Clear it only if you want the pipeline's own estimate back.\n\n"
            "Per-page step disables are a different thing and are NOT "
            "cleared: keep using their toggles in the scans views."))
        run_btn = box.addButton(self.tr("Reprocess all"),
                                QMessageBox.ButtonRole.AcceptRole)
        # DestructiveRole so the platform places it as such; the colour says
        # the rest. This one throws away work the user did BY HAND, which no
        # rerun can recover.
        wipe_btn = box.addButton(self.tr("Reprocess all and clear manual "
                                         "overrides"),
                                 QMessageBox.ButtonRole.DestructiveRole)
        wipe_btn.setStyleSheet(
            f"QPushButton {{ color: {COLOR_ERROR}; "
            f"border: 1px solid {COLOR_ERROR}; }}")
        cancel_btn = box.addButton(self.tr("Cancel"),
                                   QMessageBox.ButtonRole.RejectRole)
        # macOS sizes message-box buttons to a default width and clips these
        # labels; widen each to its own text.
        for _b in (run_btn, wipe_btn, cancel_btn):
            _b.setMinimumWidth(_b.sizeHint().width() + 28)
        box.setDefaultButton(cancel_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is cancel_btn or clicked is None:
            return
        if clicked is wipe_btn and not self._clear_manual_overrides():
            return
        try:
            self._force_reprocess_callback()
        except Exception as e:
            QMessageBox.critical(self, self.tr("Force rerun"),
                                 self.tr("Failed: {err}").format(err=e))
            return
        # Reseed progress bar + spinners — workers run in background.
        self.status_bar_widget.progress.reset()
        self.status_bar_widget.progress.set_imported(n)
        self._prepare_cards_for_rerun()
        self.toast(self.tr("Reprocessing {n} scan(s)…").format(n=n))
        # Reprocess wipe writes `is_stale = 1` to every ocr_run touched.
        # Broadcast now so badges + the OCR frame's pending count refresh
        # immediately, not only after the first branch_ready.
        self.ocr_state_changed.emit()

    def _clear_manual_overrides(self) -> bool:
        """Drop every per-page manual override in the project. Returns
        whether the rerun should go ahead.

        Only `manual_overrides` (M9): the per-page step DISABLES live in
        `step_overrides` and have their own toggles in the three scan views,
        so wiping them from a button labelled "manual overrides" would be a
        surprise the user cannot undo either."""
        try:
            with db_session(str(self.db_path)) as conn:
                conn.execute("DELETE FROM manual_overrides")
                conn.commit()
        except Exception as e:
            QMessageBox.critical(
                self, self.tr("Force rerun"),
                self.tr("Could not clear the manual overrides: {err}")
                .format(err=e))
            return False
        return True

    def _on_stop_pipeline_clicked(self) -> None:
        if self._stop_pipeline_callback is None:
            self.toast(self.tr("Stop not wired in this build."))
            return
        try:
            dropped = self._stop_pipeline_callback()
        except Exception as e:
            QMessageBox.critical(self, self.tr("Stop pipeline"),
                                 self.tr("Failed: {err}").format(err=e))
            return
        # Workers terminated their scan mid-flight — spinners would
        # otherwise spin forever. Clear them.
        for w in self.scan_widgets_by_scan.values():
            w.set_processing(False)
        self.status_bar_widget.progress.reset()
        try:
            n_drop = int(dropped or 0)
        except Exception:
            n_drop = 0
        self.toast(self.tr("Pipeline stopped. Dropped {n} queued item(s).").format(n=n_drop))
        self._update_ocr_frame_state()

    # ── OCR worker glue ─────────────────────────────────────────────────
    def _on_ocr_run_requested(self, engine: str, languages: list, mode: str,
                              complement: str = ""):
        if self._ocr_worker is not None and self._ocr_worker.isRunning():
            return
        batch = (engine == "mistral_cloud"
                 and getattr(self, "_ocr_tab", None) is not None
                 and self._ocr_tab.batch_enabled())
        self._ocr_worker = OcrWorker(
            db_path=str(self.db_path), engine_name=engine,
            languages=list(languages), mode=mode, complement=complement,
            batch=batch,
        )
        self._ocr_worker.log_line.connect(self._on_log_line)
        self._log_ocr_run(engine, list(languages), mode, batch, complement)
        self._ocr_worker.started_total.connect(self._on_ocr_started_total)
        if batch:
            # Batch: submit + leave pending; no per-page progress / finish.
            self._ocr_worker.batch_submitted.connect(self._on_batch_submitted)
            # Clear the OCR-running frame once the submit thread actually ends
            # (batch_submitted fires from inside run(), still "running").
            self._ocr_worker.finished.connect(self._on_batch_thread_finished)
        else:
            self._ocr_worker.progress_scan.connect(self._on_ocr_progress)
            self._ocr_worker.finished_ok.connect(self._on_ocr_finished)
        # Lock the OCR sidebar up front — we're committing to a run, so the
        # busy overlay must cover the whole assemble+upload window (esp. a
        # Mistral batch of hundreds of pages, which can take seconds) so Run
        # can't be re-clicked / the job double-submitted. Set it explicitly
        # BEFORE start() so there's no isRunning()-not-yet-true race; the
        # post-start refresh keeps it consistent, and the finish handlers drop
        # it via _update_ocr_frame_state().
        self.ocr_frame.set_ocr_running(True)
        self._ocr_worker.start()
        self._update_ocr_frame_state()

    # ── Mistral batch ──────────────────────────────────────────────────
    def _on_batch_submitted(self, n_jobs: int, error: str):
        self.status_bar_widget.progress.set_indeterminate(False)
        if error:
            self.toast(self.tr("Batch submit failed: {e}").format(e=error))
            self._on_log_line("error", f"OCR batch submit failed: {error}")
        else:
            self.toast(self.tr("Submitted {n} Mistral batch job(s). Pull "
                               "results later with 'Check result'.").format(
                                   n=n_jobs))
            # The job ids themselves are logged by the worker; this line is
            # the anchor a user looks for when they come back days later.
            self._on_log_line(
                "info", f"OCR batch: submitted {n_jobs} job(s). Press "
                        f"'Check result' to pull them in.")
        self._update_ocr_frame_state()
        self._refresh_batch_card()

    def _on_batch_thread_finished(self) -> None:
        # The submit thread ended → drop the OCR-running frame/overlay and
        # resync the card + badges (the runs are pending, not stale).
        self.status_bar_widget.progress.set_indeterminate(False)
        self._update_ocr_frame_state()
        self.ocr_state_changed.emit()
        self._refresh_alt_views_if_visible()
        self._refresh_batch_card()

    def _refresh_batch_card(self) -> None:
        try:
            if getattr(self, "_ocr_tab", None) is not None:
                self._ocr_tab.refresh_batch_state()
        except Exception:
            pass

    def _track_worker(self, w, *, attr: Optional[str] = None) -> None:
        """Keep a QThread worker referenced until it actually finishes, then let
        Qt delete it. Without this, dropping the last Python reference (e.g. a
        re-press reassigning the owning attribute) can GC the QThread mid-run →
        the fatal 'QThread: Destroyed while thread is still running' abort.

        Pass `attr` when an attribute owns the worker: it is cleared once the
        thread finishes. `deleteLater` frees the C++ object while the Python
        attribute keeps pointing at the husk, and `isRunning()` on that husk
        does NOT return False — it raises `RuntimeError: Internal C++ object
        already deleted`, straight out of whatever slot re-checked it. One
        'Check result' click therefore disabled that button for the rest of
        the session (#111). `_stop_voice` avoids it by nulling
        `self.voice_thread` before handing the thread over; `attr` is the
        general form of that."""
        workers = getattr(self, "_live_workers", None)
        if workers is None:
            workers = self._live_workers = []
        workers.append(w)

        def _done() -> None:
            try:
                workers.remove(w)
            except ValueError:
                pass
            if attr is not None and getattr(self, attr, None) is w:
                setattr(self, attr, None)
            w.deleteLater()

        w.finished.connect(_done)

    @staticmethod
    def _worker_alive(w) -> bool:
        """True only while `w` is a still-valid, still-running QThread.

        A freed wrapper raises on `isRunning()` instead of answering, so every
        `if worker is not None and worker.isRunning()` guard is a latent
        one-shot failure. Treat "already deleted" as "not running" — it is."""
        if w is None:
            return False
        try:
            return bool(w.isRunning())
        except RuntimeError:
            return False

    def _on_batch_check_requested(self) -> None:
        from aglaia.workers.MistralBatchWorker import MistralBatchWorker
        if self._worker_alive(getattr(self, "_batch_worker", None)):
            return
        self._batch_worker = MistralBatchWorker(
            action="check", db_path=str(self.db_path))
        self._track_worker(self._batch_worker, attr="_batch_worker")
        self._batch_worker.log_line.connect(self._on_log_line)
        self._batch_worker.check_done.connect(self._on_batch_check_done)
        self.toast(self.tr("Checking Mistral batch job(s)…"))
        self._batch_worker.start()

    def _on_batch_check_done(self, imported: int, pending: int, failed: int,
                             msg: str) -> None:
        self.toast(msg)
        self._on_log_line(
            "error" if failed else "info",
            f"OCR batch check: {imported} imported, {pending} pending, "
            f"{failed} failed. {msg}")
        if imported:
            self.ocr_state_changed.emit()
            self._refresh_alt_views_if_visible()
        self._refresh_batch_card()

    def _on_batch_cancel_requested(self) -> None:
        from aglaia.workers.MistralBatchWorker import MistralBatchWorker
        from aglaia.storage.db import db_session
        from aglaia.storage.repo import MistralBatchRepo
        jids: list[str] = []
        try:
            with db_session(str(self.db_path)) as conn:
                jids = [r["job_id"] for r in MistralBatchRepo(conn).pending()]
        except Exception:
            jids = []
        if not jids:
            self._refresh_batch_card()
            return
        for jid in jids:
            w = MistralBatchWorker(action="cancel", db_path=str(self.db_path),
                                   job_id=jid)
            w.cancel_done.connect(lambda *_: self._refresh_batch_card())
            self._track_worker(w)
            w.start()
        self.toast(self.tr("Cancelling {n} batch job(s)…").format(n=len(jids)))

    def open_mistral_jobs_tab(self) -> None:
        existing = getattr(self, "_mistral_jobs_tab", None)
        if existing is not None:
            try:
                self.tabs.setCurrentWidget(existing)
                existing.refresh()
                return
            except Exception:
                pass
        from aglaia.gui.MistralJobsTab import MistralJobsTab
        from aglaia.gui.theme import lucide as _lucide_tab
        tab = MistralJobsTab(str(self.db_path))
        tab.open_project_requested.connect(self._on_jobs_open_project)
        self._mistral_jobs_tab = tab
        idx = self.tabs.addTab(tab, _lucide_tab("cloud", size=14),
                               self.tr("Mistral jobs"))
        self.tabs.setCurrentIndex(idx)

    def _build_plugin_menu(self, mb, _act) -> None:
        """A *Plugins* menu, if any plugin contributes a window.

        Built once at startup from whatever is loaded then; a plugin installed
        afterwards appears at the next launch. Rebuilding a native menu bar
        live is possible and is not worth the failure modes for something that
        happens once."""
        WINDOW_REGISTRY: dict = {}
        try:
            from aglaia.plugin_api import WINDOW_REGISTRY
            from aglaia.workers import plugin_windows
            plugin_windows.load_all()
        except Exception as e:  # noqa: BLE001 — a plugin must not cost the menu
            print(f"[plugin-windows] not loaded: {type(e).__name__}: {e}")
        # Built unconditionally: it always carries "Manage plugins…", and a
        # menu that exists only once a plugin happens to contribute a window
        # is a menu the user cannot learn. Plugin windows appear above it.
        menu = mb.addMenu(self.tr("Plugins"))
        for slug, windows in sorted(WINDOW_REGISTRY.items()):
            sub = menu.addMenu(slug)
            for win in windows:
                sub.addAction(_act(
                    win.title, None,
                    lambda _=False, s=slug, w=win:
                        self._open_plugin_window(s, w)))
        if WINDOW_REGISTRY:
            menu.addSeparator()
        menu.addAction(_act(self.tr("Manage plugins…"), None,
                            lambda: self.open_plugins_tab()))

    def _open_plugin_window(self, slug: str, win) -> None:
        """Build and show one plugin window, keeping a reference.

        A plugin's factory is someone else's code, so a failure here reports
        itself rather than taking the menu — or the app — with it."""
        held = getattr(self, "_plugin_windows", None)
        if held is None:
            held = self._plugin_windows = {}
        key = f"{slug}:{win.key}"
        existing = held.get(key)
        if existing is not None:
            try:
                existing.show()
                existing.raise_()
                return
            except RuntimeError:
                held.pop(key, None)
        from aglaia.app_data.plugin_ctx import build_context
        try:
            ctx = build_context(
                slug,
                log=lambda m, s=slug: self._on_log_line("INFO",
                                                        f"[plugin:{s}] {m}"))
            widget = win.factory(ctx)
        except Exception as e:  # noqa: BLE001
            self._on_log_line(
                "error", f"[plugin:{slug}] {win.title} would not open: "
                         f"{type(e).__name__}: {e}")
            QMessageBox.warning(
                self, self.tr("{title} cannot be opened").format(
                    title=win.title),
                self.tr("This plugin window failed to start. See the Log tab "
                        "for the reason."))
            return
        held[key] = widget
        widget.setWindowTitle(f"{win.title} — {slug}")
        widget.resize(1000, 640)
        widget.show()

    def open_plugins_tab(self) -> None:
        """Browse the registry, install, configure, remove (#130)."""
        existing = getattr(self, "_plugins_tab", None)
        if existing is not None:
            try:
                self.tabs.setCurrentWidget(existing)
                existing.refresh()
                return
            except Exception:
                pass
        from aglaia.gui.PluginsTab import PluginsTab
        from aglaia.gui.theme import lucide as _lucide_tab
        tab = PluginsTab()
        self._plugins_tab = tab
        idx = self.tabs.addTab(tab, _lucide_tab("package", size=14),
                               self.tr("Plugins"))
        self.tabs.setCurrentIndex(idx)

    def _on_jobs_open_project(self, path: str) -> None:
        from PySide6.QtWidgets import QMessageBox, QApplication
        from pathlib import Path
        p = Path(str(path))
        if not p.exists():
            self.toast(self.tr("Project not found: {p}").format(p=p))
            return
        if QMessageBox.question(
                self, self.tr("Open project?"),
                self.tr("Close the current project and open\n{p}?").format(
                    p=p.name),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel
        ) != QMessageBox.StandardButton.Yes:
            return
        app = QApplication.instance()
        if app is not None:
            app.setProperty("aglaia_restart", "reopen")
            app.setProperty("aglaia_reopen_path", str(p))
        self.close()

    def _log_ocr_run(self, engine: str, languages: list, mode: str,
                     batch: bool, complement: str) -> None:
        """What this OCR run is about to do. The card shows it for as long as
        the run lasts; the log keeps it, which is what a user comparing two
        runs a week apart actually needs."""
        langs = "+".join(languages) if languages else "auto"
        extra = f", complement {complement}" if complement else ""
        self._on_log_line(
            "info", f"OCR: engine {engine}, languages {langs}, mode {mode}"
                    f"{', batch' if batch else ''}{extra}")

    def _on_ocr_started_total(self, total: int):
        # `total == 0` means "nothing to do" — don't repaint the bar as
        # `OCR · 0/0` in that case; leave the previous (pipeline / OCR)
        # final state visible and let the toast / log carry the message.
        if total <= 0:
            return
        bar = self.status_bar_widget.progress
        bar.set_label_prefix(self.tr("OCR"))
        bar.reset()
        bar.set_imported(total)
        # No per-page ticks until the first result lands — for a local VLM
        # this window is the model spinning up on first run; for Cloud it's
        # the whole-doc round-trip. "loading…" is more precise than "working"
        # and matches the worker's first-run log. The first tick flips it off.
        bar.set_indeterminate(True, self.tr("OCR · loading…"))
        self._on_log_line("info", f"OCR: {total} page(s) to read.")

    def _on_ocr_progress(self, scan_id: int):
        # OCR completes per (scan, branch). The progress tick is cheap (keep it
        # immediate); the heavy state fan-out (DB joins + badge repaint across
        # every scan) is coalesced via the debounce in `_on_ocr_state_changed`,
        # so a burst of page completions doesn't hitch the UI.
        self.status_bar_widget.progress.set_indeterminate(False)
        self.status_bar_widget.progress.mark_tick()
        self.ocr_state_changed.emit()

    def _on_ocr_finished(self, ok: bool, error_text: str):
        # Leave the label on "OCR" so the user sees "OCR · N/N · 100%"
        # after the pass settles. scan_imported / pipeline reprocess flip
        # it back to "Pipeline" when new work arrives.
        # Stop any activity animation (e.g. a failed cloud run that never
        # ticked).
        self.status_bar_widget.progress.set_indeterminate(False)
        # Single broadcast → badges + bottom-bar resync.
        self.ocr_state_changed.emit()
        self._refresh_alt_views_if_visible()
        if not ok and error_text:
            self._on_log_line("error", f"OCR finished with error: {error_text}")
        elif ok and error_text:
            # ok=True with text = an advisory (e.g. Cloud OCR truncation).
            # Surface it prominently so the user knows to re-run.
            self._on_log_line("warning", error_text)
        elif ok:
            self._on_log_line("info", "OCR: done.")

    def _refresh_ocr_ui(self) -> None:
        """Re-query OCR state per branch and push into scan widgets +
        export controls. Called on OCR finish and on app load."""
        try:
            with db_session(str(self.db_path)) as conn:
                state = OcrRepo(conn).branch_status_map()
        except Exception:
            return
        # Group by scan_id → pick the dominant state. Order: fresh > stale > none.
        snap_state: dict[int, str] = {}
        for (scan_id, _bp), info in state.items():
            cur = snap_state.get(scan_id)
            new = info["state"]
            if cur is None or _ocr_rank(new) > _ocr_rank(cur):
                snap_state[scan_id] = new
        for sid, w in self.scan_widgets_by_scan.items():
            s = snap_state.get(sid, "none")
            if hasattr(w, "set_ocr_state"):
                w.set_ocr_state(s)
            # Per-stem state lookup so the badge for layout A can read
            # "stale" while B reads "fresh" within the same scan.
            if hasattr(w, "set_ocr_state_per_stem"):
                raw_stem = getattr(w, "raw_filestem", "")
                per_stem: dict[str, str] = {}
                items = getattr(w, "items", {}) or {}
                for (msid, bp), info in state.items():
                    if int(msid) != int(sid):
                        continue
                    leaf = str(bp).split(".")[-1] if bp else ""
                    if leaf:
                        cand = f"{raw_stem}_{leaf}"
                        if cand in items:
                            per_stem[cand] = str(info.get("state", "none"))
                    else:
                        # Empty branch_path → apply to every non-root
                        # stem (single-layout scans land here).
                        for stem in items.keys():
                            if stem != raw_stem and stem not in per_stem:
                                per_stem[stem] = str(info.get("state", "none"))
                w.set_ocr_state_per_stem(per_stem)
        # Export controls — Markdown card + OCR layer toggle. Stale OCR
        # still counts: the text is correct relative to the OCR run, and
        # users would rather have a slightly-out-of-sync overlay than no
        # overlay at all. Only "missing" blocks.
        has_any = any(v in ("fresh", "stale") for v in snap_state.values())
        self._ocr_has_any = has_any
        self._refresh_ocr_layer_toggle()
        if hasattr(self, "_export_tab"):
            self._export_tab.set_markdown_available(has_any)

    def _refresh_ocr_layer_toggle(self) -> None:
        """Mirror OCR availability onto the PDF card's OCR-layer
        checkbox. Auto-checks on the enable transition: when OCR becomes
        available the layer is what the user almost always wants."""
        if not hasattr(self, "_export_tab"):
            return
        has_any = bool(getattr(self, "_ocr_has_any", False))
        self._export_tab.set_ocr_layer_available(has_any)
        # Populate the OCR-layer (engine) selector — latest-generated first.
        layers = []
        if has_any:
            try:
                from aglaia.storage.repo import OcrRepo
                with db_session(self.db_path) as conn:
                    layers = OcrRepo(conn).available_ocr_layers()
            except Exception:
                layers = []
        self._export_tab.set_ocr_layers(layers)

    def _clamp_to_screen(self):
        """Force the window back to maximised inside the current screen's
        available geometry. Called after show + on resize so a child
        layout asking for more space can't push the window off-screen."""
        scr = self.screen() if hasattr(self, "screen") else None
        if scr is None:
            from PySide6.QtGui import QGuiApplication
            scr = QGuiApplication.primaryScreen()
        if scr is None:
            return
        avail = scr.availableGeometry()
        self.setMaximumSize(avail.width(), avail.height())
        if self.width() > avail.width() or self.height() > avail.height():
            self.setGeometry(avail)

    def _on_card_dropped(self, scan_id: int, target_idx: int):
        """Card dragged + released over the grid. Compute a page_order
        value as the mean of the new neighbours' page_order, persist it,
        and move the widget in the FlowLayout to match."""
        widget = self.scan_widgets_by_scan.get(int(scan_id))
        if widget is None:
            return
        # Find the widget's current index, skip the no-op cases (drop on
        # itself or on either side of itself within the same slot).
        cur_idx = -1
        for i in range(self.scroll_layout.count()):
            if self.scroll_layout.itemAt(i).widget() is widget:
                cur_idx = i
                break
        if cur_idx == -1:
            return
        if target_idx in (cur_idx, cur_idx + 1):
            return

        # Translate flow-layout index → DB neighbours. After the move the
        # card will sit between `prev_w` and `next_w` in display order, so
        # take the mean of their page_order values for the new value. If
        # we're at one end, offset by ±1 (no underflow concern — float).
        order_for_idx = {}
        for i in range(self.scroll_layout.count()):
            w = self.scroll_layout.itemAt(i).widget()
            sid = getattr(w, "scan_id", None)
            if sid is not None:
                order_for_idx[i] = sid

        # Build the post-move sequence of scan_ids (skip the moving card,
        # then insert it at target_idx).
        ids = [order_for_idx[i] for i in range(self.scroll_layout.count())
               if i in order_for_idx]
        ids = [s for s in ids if s != int(scan_id)]
        insert_at = target_idx if target_idx <= cur_idx else target_idx - 1
        insert_at = max(0, min(insert_at, len(ids)))
        ids.insert(insert_at, int(scan_id))

        # Load current page_order for each surviving sibling — needed to
        # average between neighbours.
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                "SELECT id, page_order FROM scans WHERE deleted_at IS NULL"
            ).fetchall()
            order_by_id = {int(r["id"]): (float(r["page_order"])
                                          if r["page_order"] is not None
                                          else float(r["id"]))
                           for r in rows}
            prev_sid = ids[insert_at - 1] if insert_at > 0 else None
            next_sid = ids[insert_at + 1] if insert_at + 1 < len(ids) else None
            prev_o = order_by_id.get(prev_sid) if prev_sid is not None else None
            next_o = order_by_id.get(next_sid) if next_sid is not None else None
            if prev_o is not None and next_o is not None:
                new_order = (prev_o + next_o) / 2.0
            elif prev_o is not None:
                new_order = prev_o + 1.0
            elif next_o is not None:
                new_order = next_o - 1.0
            else:
                new_order = 1.0
            ScanRepo(conn).set_page_order(int(scan_id), new_order)

        # Move the widget in the FlowLayout.
        self.scroll_layout.removeWidget(widget)
        self.scroll_layout.insertWidget(insert_at, widget)
        self.scroll_content.updateGeometry()
        # Reorder is a scan-set mutation — table + gallery (which both
        # enumerate scans in sorted order) need to pick up the new
        # `page_order`. Cheap full rebuild = guaranteed in sync.
        self._broadcast_scan_set_changed()

    def _scans_in_display_order(self) -> dict:
        """`{scan_id: ScanItemWidget}` in the order the user sees.

        The grid's FlowLayout IS that order: it is seeded from
        `ScanRepo.list_scans` (``ORDER BY page_order``) and a drag-reorder
        moves the widget inside it. The alt views used to enumerate
        `scan_widgets_by_scan` sorted by **scan_id**, which matches only
        until the first reorder — after one, the list and the gallery showed
        an order the grid disagreed with, and the drop index the list handed
        `_on_card_dropped` indexed a different sequence than the layout that
        handler walks. Anything not in the layout (transient, mid-teardown)
        is appended by id so nothing is ever dropped."""
        out: dict = {}
        try:
            for i in range(self.scroll_layout.count()):
                w = self.scroll_layout.itemAt(i).widget()
                sid = getattr(w, "scan_id", None)
                if sid is not None and int(sid) in self.scan_widgets_by_scan:
                    out[int(sid)] = w
        except Exception:
            out = {}
        for sid in sorted(self.scan_widgets_by_scan):
            out.setdefault(int(sid), self.scan_widgets_by_scan[sid])
        return out

    def _ocr_branch_state_map(self) -> dict:
        """Per-branch OCR state for `ScansTableView` row badges. Single
        DB query; format matches `OcrRepo.branch_status_map`."""
        try:
            with db_session(str(self.db_path)) as conn:
                return OcrRepo(conn).branch_status_map()
        except Exception:
            return {}

    # ── ScansGalleryView providers ────────────────────────────────
    def _gallery_snaps(self) -> list[tuple[int, str]]:
        """Ordered (scan_id, raw_filestem) — vertical axis of the gallery."""
        return [(int(sid), str(getattr(w, "raw_filestem", f"scan-{sid}")))
                for sid, w in self._scans_in_display_order().items()]

    def _gallery_stages(self) -> list[str]:
        """Pipeline stage names — horizontal axis of the gallery.

        `raw` first, then every step in the active pipeline, then
        `replay` if any node in the DB carries that step name."""
        stages = ["raw"] + list(self.pipeline_steps or [])
        # Detect replay nodes (post-pipeline composite pass).
        try:
            with db_session(str(self.db_path)) as conn:
                row = conn.execute(
                    "SELECT 1 FROM nodes WHERE step_name = 'replay' LIMIT 1"
                ).fetchone()
                if row is not None and "replay" not in stages:
                    stages.append("replay")
        except Exception:
            pass
        return stages

    def _gallery_default_stage(self, scan_id: int) -> Optional[str]:
        """Return the scan's last user-chosen stage name (or None).

        Reads `branches.chosen_node_id → nodes.step_name`. With multiple
        branches (per-layout), all share the same chosen stage in
        practice — pick the first encountered."""
        try:
            with db_session(str(self.db_path)) as conn:
                row = conn.execute(
                    "SELECT n.step_name FROM branches b "
                    "JOIN nodes n ON n.id = b.chosen_node_id "
                    "WHERE b.scan_id = ? "
                    "ORDER BY b.branch_path ASC LIMIT 1",
                    (int(scan_id),),
                ).fetchone()
                if row and row["step_name"]:
                    return str(row["step_name"])
        except Exception:
            return None
        return None

    def _gallery_branch_trashed(self, scan_id: int,
                                  branch_label: str) -> bool:
        """True iff the matching branches row has `trashed_at IS NOT NULL`.

        Uses the same single-page fallback as the writer (see
        `_resolve_branch_ids`) so a hidden one-page scan reads back hidden."""
        try:
            with db_session(str(self.db_path)) as conn:
                ids = self._resolve_branch_ids(conn, int(scan_id),
                                                str(branch_label))
                if not ids:
                    return False
                placeholders = ",".join("?" * len(ids))
                row = conn.execute(
                    "SELECT 1 FROM branches "
                    f"WHERE id IN ({placeholders}) AND trashed_at IS NOT NULL "
                    "LIMIT 1",
                    ids,
                ).fetchone()
                return bool(row)
        except Exception:
            return False

    def _gallery_set_branch_trashed(self, scan_id: int,
                                      branch_label: str, trashed: bool) -> None:
        """Gallery eye toggle → central writer (persists + broadcasts)."""
        self.set_branch_visibility(int(scan_id), str(branch_label),
                                     bool(trashed))

    def _broadcast_scan_set_changed(self) -> None:
        """Scan set mutated (deleted, reordered, imported) → rebuild only the
        currently-visible alt view. Hidden views are rebuilt lazily by
        `set_view_mode` when the user switches to them, so they never drift.

        Previously this rebuilt BOTH the table and the gallery unconditionally
        on every mutation — a full re-query + thumbnail re-decode of every
        scan. On a 300+ scan project a single voice "delete" froze the UI
        (beach ball) for 3-4 s while it rebuilt views the user wasn't even
        looking at. The grid (default view) uses live widgets and needs no
        refresh here at all."""
        try:
            self._refresh_alt_views_if_visible()
        except Exception:
            pass

    def _toggle_left_panel(self, show: bool) -> None:
        """Hide/show the scans-tab left panel. When hidden, an absolute
        "open" button overlays the corner so the user can bring it back."""
        if not hasattr(self, "_left_panel"):
            return
        self._left_panel.setVisible(bool(show))
        if hasattr(self, "_left_panel_open_btn"):
            self._left_panel_open_btn.setVisible(not show)
            if not show:
                self._left_panel_open_btn.raise_()

    def _on_ocr_state_changed(self) -> None:
        """Single fan-out for any OCR-relevant DB change. DEBOUNCED: the refresh
        runs ``branch_status_map`` DB joins + repaints every scan widget's badge,
        which fired per OCR page made the UI sluggish (OCR runs in its own
        QThread, but this fan-out is main-thread). Coalesce a burst of
        completions into one refresh ~350 ms after the last event."""
        t = getattr(self, "_ocr_refresh_timer", None)
        if t is None:
            from PySide6.QtCore import QTimer
            t = QTimer(self)
            t.setSingleShot(True)
            t.timeout.connect(self._do_ocr_state_refresh)
            self._ocr_refresh_timer = t
        t.start(350)

    def _do_ocr_state_refresh(self) -> None:
        for fn in (self._refresh_ocr_ui, self._update_ocr_frame_state,
                   self._refresh_alt_views_if_visible):
            try:
                fn()
            except Exception:
                pass

    # ── broadcast subscribers ─────────────────────────────────────
    def _on_step_disabled_changed(self, scan_id: int, branch_path: str,
                                     step_idx: int, disabled: bool) -> None:
        """A step was toggled → repaint the active view's stage state now.

        Optimistic: the disabled marker shows immediately; the scan's
        rerun (triggered by the same writer) repopulates thumbnails as
        nodes land, and the grid's live image events refresh those."""
        if getattr(self, "_view_mode", "grid") == "list":
            try:
                self._scans_table.refresh()
            except Exception:
                pass
        elif getattr(self, "_view_mode", "grid") == "gallery":
            try:
                # The toggle reruns the scan → new node ids; drop the
                # gallery's stale (scan,stage)->node_id cache so the wrench
                # state + click target track the rebuilt tree.
                self._scans_gallery.reload(invalidate_nodes=True)
            except Exception:
                pass
        else:
            w = self.scan_widgets_by_scan.get(int(scan_id))
            if w is not None:
                try:
                    w.refresh_composite()
                except Exception:
                    pass

    def _on_branch_visibility_changed(self, scan_id: int, branch_label: str,
                                         hidden: bool) -> None:
        """DB trashed_at changed → resync all three views from DB."""
        # Grid: locate stem, set `trashed`, repaint.
        w = self.scan_widgets_by_scan.get(int(scan_id))
        if w is not None:
            raw_stem = getattr(w, "raw_filestem", "")
            items = getattr(w, "items", {}) or {}
            target_stem = None
            if branch_label:
                cand = f"{raw_stem}_{branch_label}"
                if cand in items:
                    target_stem = cand
                else:
                    for s in items.keys():
                        if s.split("_")[-1] == branch_label:
                            target_stem = s
                            break
            if target_stem is None:
                non_root = [s for s in items.keys() if s != raw_stem]
                target_stem = non_root[0] if non_root else raw_stem
            entry = items.get(target_stem)
            if entry is not None and entry.get("trashed", False) != hidden:
                entry["trashed"] = bool(hidden)
                try:
                    w.refresh_composite()
                except Exception:
                    pass
        # Table: full rebuild.
        if getattr(self, "_view_mode", "grid") == "list":
            try:
                self._scans_table.refresh()
            except Exception:
                pass
        # Gallery: `_present` if focused on this scan.
        if getattr(self, "_view_mode", "grid") == "gallery":
            try:
                if self._scans_gallery.focused_scan_id() == int(scan_id):
                    self._scans_gallery._present()
            except Exception:
                pass

    def _on_table_trash_requested(self, scan_id: int, stem: str,
                                     hidden: bool) -> None:
        """Table view eye toggle → central writer. The caller passes the
        desired new state so we don't need to re-query (the DB query
        misses single-page scans whose branches row uses ``branch_path =
        'A'`` instead of ``''``)."""
        w = self.scan_widgets_by_scan.get(int(scan_id))
        raw_stem = getattr(w, "raw_filestem", "") if w is not None else ""
        if stem and raw_stem and stem.startswith(raw_stem + "_"):
            suffix = stem[len(raw_stem) + 1:]
            branch_label = suffix.split("_")[-1] if "_" in suffix else suffix
        else:
            branch_label = ""
        self.set_branch_visibility(int(scan_id), str(branch_label),
                                     bool(hidden))

    # ── single source of truth: branch visibility ───────────────
    # (chosen_node_id is no longer user-writable — it tracks the rerun
    #  terminal; per-page output is shaped by `step_overrides`.)

    def set_branch_visibility(self, scan_id: int, branch_label: str,
                                 hidden: bool) -> None:
        """Authoritative writer for `branches.trashed_at`. Persists +
        broadcasts `branch_visibility_changed`."""
        try:
            with db_session(str(self.db_path)) as conn:
                set_clause = ("trashed_at = strftime('%Y-%m-%dT%H:%M:%fZ','now')"
                              if hidden else "trashed_at = NULL")
                ids = self._resolve_branch_ids(conn, int(scan_id),
                                                str(branch_label))
                if ids:
                    placeholders = ",".join("?" * len(ids))
                    conn.execute(
                        f"UPDATE branches SET {set_clause} WHERE id IN ({placeholders})",
                        ids,
                    )
                else:
                    # No branch row matched (scan, label) → the hide/show is
                    # silently lost and reappears on reload. Surface it so the
                    # offending label can be diagnosed instead of vanishing.
                    print(f"[visibility] WARN: no branch matched scan={scan_id} "
                          f"label={branch_label!r} — toggle NOT persisted",
                          file=sys.stderr)
                conn.commit()
        except Exception:
            return
        self.branch_visibility_changed.emit(int(scan_id), str(branch_label),
                                              bool(hidden))

    def _resolve_branch_ids(self, conn, scan_id: int,
                              branch_label: str) -> list[int]:
        """Branch-row ids matching (scan, page-label) for visibility/chosen.

        A layout step labels every page `A`, `B`, … — so even a scan with
        a *single* page has `branch_path = 'A'`, not `''`. The root-level
        toggle computes an empty label; without this fallback its
        `branch_path = ''` match finds nothing and the hide never
        persists. When the label is empty and there's no literal root
        row, target the scan's lone branch (only if exactly one exists)."""
        if branch_label:
            rows = conn.execute(
                "SELECT id FROM branches WHERE scan_id = ? "
                "  AND (branch_path = ? OR branch_path LIKE ?)",
                (int(scan_id), str(branch_label), f"%.{branch_label}"),
            ).fetchall()
            return [int(r["id"]) for r in rows]
        rows = conn.execute(
            "SELECT id FROM branches WHERE scan_id = ? "
            "  AND (branch_path = '' OR branch_path IS NULL)",
            (int(scan_id),),
        ).fetchall()
        if not rows:
            all_rows = conn.execute(
                "SELECT id FROM branches WHERE scan_id = ?", (int(scan_id),),
            ).fetchall()
            if len(all_rows) == 1:
                rows = all_rows
        return [int(r["id"]) for r in rows]

    # ── per-page processor disable ───────────────────────────────
    @staticmethod
    def _proc_toggleable(processor_name) -> bool:
        """True iff a processor may be per-page disabled — only linear
        COORDINATE / PIXEL_VALUE steps. ROI / branch-emitting (PageDetector)
        and untagged steps are locked: toggling them would restructure the
        branch tree."""
        try:
            from aglaia.processors.registry import get_processor
            from aglaia.processors.abstraction import ReplayTrait
            info = get_processor(processor_name)
            trait = getattr(info.processor_cls, "REPLAY_TRAIT", None) if info else None
            return trait in (ReplayTrait.COORDINATE, ReplayTrait.PIXEL_VALUE)
        except Exception:
            return False

    def node_toggleable(self, processor_name) -> bool:
        """Public alias for views deciding whether to show an active toggle."""
        return self._proc_toggleable(processor_name)

    def _node_override_key(self, conn, node_id: int):
        """(branch_path, step_idx, processor_name) for a node, or None.

        `branch_path` is the node's `branch_label` (or "" for pre-split
        trunk steps) — matches the worker's `current.branch_path` for the
        non-nested splits PageDetector produces. (Nested A.1 branches would
        need the full ancestry path; deferred — see issue #68.)"""
        row = conn.execute(
            "SELECT scan_id, branch_label, step_idx, processor_name "
            "FROM nodes WHERE id = ?", (int(node_id),),
        ).fetchone()
        if row is None:
            return None
        return (int(row["scan_id"]), str(row["branch_label"] or ""),
                int(row["step_idx"]), row["processor_name"])

    def step_disabled_for_node(self, node_id: int) -> bool:
        try:
            with db_session(str(self.db_path)) as conn:
                key = self._node_override_key(conn, int(node_id))
                if key is None:
                    return False
                scan_id, bp, sidx, _ = key
                return StepOverrideRepo(conn).is_disabled(scan_id, bp, sidx)
        except Exception:
            return False

    def disabled_steps_for_layout(self, scan_id: int, branch_path: str) -> set:
        """Disabled `step_idx`s visible on (scan, layout): trunk ("") +
        this branch. Used by the grid band + table strip to render state."""
        try:
            with db_session(str(self.db_path)) as conn:
                allset = StepOverrideRepo(conn).map_for_scan(int(scan_id))
            bp = str(branch_path or "")
            return {s for (b, s) in allset if b == "" or b == bp}
        except Exception:
            return set()

    def manual_fields_for_scan(self, scan_id: int) -> dict:
        """``{branch_path: [field, …]}`` for one scan — which pages the user
        tuned by hand, and what they touched (M9 #102).

        Memoised per scan like `cell_disable_states`: the three scan views ask
        for it on every repaint, and it is one SQLite round-trip each. The
        cache is dropped on `branch_ready` (fresh nodes) and on every edit.
        """
        cache = self.__dict__.setdefault("_manual_fields_cache", {})
        key = int(scan_id)
        if key in cache:
            return cache[key]
        out: dict = {}
        try:
            with db_session(str(self.db_path)) as conn:
                for bp, payload in ManualOverrideRepo(
                        conn).map_for_scan(key).items():
                    fields = [f for f in payload if f != "frame_wh"]
                    if fields:
                        out[bp] = fields
        except Exception:
            out = {}
        cache[key] = out
        return out

    def manual_fields_for_layout(self, scan_id: int, branch_path: str) -> list:
        """The fields visible on one layout: its own branch plus the pre-split
        trunk, which applies to every page of the scan."""
        m = self.manual_fields_for_scan(scan_id)
        bp = str(branch_path or "")
        seen: list = []
        for key in ("", bp):
            for f in m.get(key, ()):
                if f not in seen:
                    seen.append(f)
        return seen

    def invalidate_manual_fields(self, scan_id=None) -> None:
        cache = self.__dict__.get("_manual_fields_cache")
        if not cache:
            return
        if scan_id is None:
            cache.clear()
        else:
            cache.pop(int(scan_id), None)

    def set_step_disabled(self, scan_id: int, node_id: int, disabled: bool) -> None:
        """Authoritative writer for `step_overrides`. Persists the toggle,
        broadcasts for instant cell feedback, then reruns the scan from raw
        (the worker re-applies the override per branch; `chosen_node_id`
        lands on the new terminal automatically). No-op for locked steps."""
        bp = ""
        sidx = -1
        try:
            with db_session(str(self.db_path)) as conn:
                key = self._node_override_key(conn, int(node_id))
                if key is None:
                    return
                ks, bp, sidx, pname = key
                if not self._proc_toggleable(pname):
                    return
                StepOverrideRepo(conn).set(int(scan_id), bp, sidx, bool(disabled))
                conn.commit()
        except Exception:
            return
        # Drop the memoised disable map for this scan (see cell_disable_states).
        self.__dict__.get("_cell_disable_cache", {}).pop(int(scan_id), None)
        self.step_disabled_changed.emit(int(scan_id), bp, int(sidx), bool(disabled))
        # Rerun only the toggled page-branch (its sibling pages are unaffected),
        # from the toggled step on (#211). `bp` is the branch path;
        # reprocess_branch falls back to a whole-scan rerun when the scan isn't
        # split. If no branch callback is wired, fall back to the scan-level
        # reprocess.
        branch_cb = self._reprocess_branch_callback
        if branch_cb is not None:
            try:
                branch_cb(int(scan_id), bp, int(sidx))
                return
            except Exception:
                pass
        try:
            self._rerun_scans_from_raw({int(scan_id)})
        except Exception:
            pass

    def toggle_step_disabled(self, scan_id: int, node_id: int) -> None:
        """Flip a step's disabled state for its layout (view click handler)."""
        self.set_step_disabled(int(scan_id), int(node_id),
                                not self.step_disabled_for_node(int(node_id)))

    def cell_disable_states(self, scan_id: int) -> dict:
        """`{node_id: (toggleable, disabled)}` for every node of a scan —
        one query, so a view can render its whole stage strip without a
        per-cell DB round-trip.

        **Cached per scan.** This is the step-states provider every
        ScanItemWidget.refresh_composite calls; at boot that is one call per
        scan, and with journal_mode=DELETE each fresh ``open_db`` blocks on the
        active workers/reprocess writer (up to busy_timeout) — the dominant
        boot-time GUI stall in the traces. The disable map only changes when a
        step is toggled, so memoise it and invalidate the one scan in
        ``set_step_disabled``. Re-renders (OCR badge, zoom, visibility) then
        cost nothing instead of a contended DB open each."""
        sid = int(scan_id)
        cache = self.__dict__.setdefault("_cell_disable_cache", {})
        cached = cache.get(sid)
        if cached is not None:
            return cached
        out: dict[int, tuple[bool, bool]] = {}
        try:
            with db_session(str(self.db_path)) as conn:
                disabled = StepOverrideRepo(conn).map_for_scan(int(scan_id))
                rows = conn.execute(
                    "SELECT id, branch_label, step_idx, processor_name "
                    "FROM nodes WHERE scan_id = ?", (int(scan_id),),
                ).fetchall()
                for r in rows:
                    bp = str(r["branch_label"] or "")
                    out[int(r["id"])] = (
                        self._proc_toggleable(r["processor_name"]),
                        (bp, int(r["step_idx"])) in disabled,
                    )
        except Exception:
            return out  # don't cache a failed/partial read
        cache[sid] = out
        return out

    def _on_card_visibility_changed(self, scan_id: int, branch_label: str,
                                      hidden: bool) -> None:
        self.set_branch_visibility(scan_id, branch_label, hidden)

    def _sync_grid_current_idx_from_chosen(self, scan_id: int,
                                            branch_label: str,
                                            node_id: int) -> None:
        """Push the gallery's new chosen-node selection into the matching
        grid ScanItemWidget so its mini-thumb cursor (`current_idx` per
        stem) tracks the DB without a re-spawn."""
        w = self.scan_widgets_by_scan.get(int(scan_id))
        if w is None:
            return
        # Resolve the new chosen node's step_name → its index in
        # `global_history`. Need DB lookup for step_name.
        try:
            with db_session(str(self.db_path)) as conn:
                row = conn.execute(
                    "SELECT step_name FROM nodes WHERE id = ?", (int(node_id),)
                ).fetchone()
        except Exception:
            row = None
        if not row:
            return
        step_name = row["step_name"] or "raw"
        hist = getattr(w, "global_history", None) or []
        if step_name not in hist:
            return
        new_idx = hist.index(step_name)
        # Identify the stem from branch_label. branch_label might be the
        # leaf token "A"; stem in items uses `raw_filestem + "_A"`.
        raw_stem = getattr(w, "raw_filestem", "")
        items = getattr(w, "items", {}) or {}
        target_stem = None
        if branch_label:
            candidate = f"{raw_stem}_{branch_label}"
            if candidate in items:
                target_stem = candidate
            else:
                # Nested branch labels — find any stem ending in the leaf token.
                for s in items.keys():
                    if s.split("_")[-1] == branch_label:
                        target_stem = s
                        break
        if target_stem is None:
            # Single-layout case: walk the only non-root stem if any,
            # else fall through to the root.
            non_root = [s for s in items.keys() if s != raw_stem]
            target_stem = non_root[0] if non_root else raw_stem
        entry = items.get(target_stem)
        if entry is None:
            return
        entry["current_idx"] = new_idx
        # Repaint the card so the mini-thumb cursor + header read the
        # new selection straight away.
        try:
            w.refresh_composite()
            w.update_header()
        except Exception:
            pass

    def _gallery_stage_resolve(self, scan_id: int, stage: str
                                ) -> list[tuple[str, Optional[int], Optional[int]]]:
        """All layouts of `scan_id` at pipeline `stage`.

        Returns `[(layout_label, image_id, node_id), …]` — one entry
        per branch. `node_id` is the per-branch node id (the gallery's
        star button writes that as `chosen_node_id`)."""
        try:
            with db_session(str(self.db_path)) as conn:
                rows = conn.execute(
                    "SELECT id, branch_label, image_id "
                    "FROM nodes "
                    "WHERE scan_id = ? AND step_name = ? "
                    "ORDER BY branch_label IS NULL DESC, branch_label ASC, id ASC",
                    (int(scan_id), str(stage)),
                ).fetchall()
                if not rows:
                    if stage == "raw":
                        srow = conn.execute(
                            "SELECT root_node_id FROM scans WHERE id = ?",
                            (int(scan_id),),
                        ).fetchone()
                        if srow and srow["root_node_id"] is not None:
                            nrow = conn.execute(
                                "SELECT id, image_id FROM nodes WHERE id = ?",
                                (int(srow["root_node_id"]),),
                            ).fetchone()
                            if nrow and nrow["image_id"] is not None:
                                return [("", int(nrow["image_id"]),
                                         int(nrow["id"]))]
                    return []
                return [
                    (str(r["branch_label"] or ""),
                     int(r["image_id"]) if r["image_id"] is not None else None,
                     int(r["id"]))
                    for r in rows
                ]
        except Exception:
            return []

    def _install_thumb_size_slider(self):
        """Right corner of the tab row: view-mode toggle + zoom slider.
        Slider controls the card thumb max width (50–600px, step 50);
        toggle picks list / grid / gallery view of the scans tab.
        Corner widget hides on non-Scans tabs to avoid confusion."""
        from aglaia.gui.theme import lucide_pixmap
        host = QWidget()
        host.setFixedHeight(30)
        h = QHBoxLayout(host)
        h.setContentsMargins(8, 0, 8, 0)
        h.setSpacing(4)
        h.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        # View-mode button group.
        from aglaia.app_data import db as cfg
        try:
            with cfg.session() as conn:
                stored_mode = cfg.get(conn, cfg.KEY_VIEW_MODE, "grid")
        except Exception:
            stored_mode = "grid"
        if stored_mode not in ("list", "grid", "gallery"):
            stored_mode = "grid"
        self._view_mode = stored_mode
        self._view_btn_group = QButtonGroup(host)
        self._view_btn_group.setExclusive(True)
        from PySide6.QtCore import QSize as _QSize
        for mode, glyph, tip in (
            ("list", "list", self.tr("Compact table view")),
            ("grid", "layout-grid", self.tr("Card grid view")),
            ("gallery", "gallery-horizontal", self.tr("Full-size carousel")),
        ):
            btn = QToolButton()
            btn.setIcon(QPixmap(lucide_pixmap(glyph, color=COLOR_FONT_PLACEHOLDER, size=14)))
            btn.setIconSize(_QSize(14, 14))
            btn.setCheckable(True)
            # 26×26 leaves enough headroom for the 1-px border + 2-px
            # checked outline without clipping at the host's 30-px height.
            btn.setFixedSize(26, 26)
            btn.setToolTip(tip)
            btn.setStyleSheet(
                "QToolButton{background:transparent; border:1px solid transparent; "
                "border-radius:4px; padding:0px; margin:0px;}"
                f"QToolButton:hover{{background:{COLOR_BG_SURFACE_ALT};}}"
                f"QToolButton:checked{{background:{COLOR_PRIMARY_BG_SOFT}; border-color:{COLOR_PRIMARY};}}"
            )
            btn.setProperty("view_mode", mode)
            self._view_btn_group.addButton(btn)
            h.addWidget(btn, 0, Qt.AlignmentFlag.AlignVCenter)
            if mode == self._view_mode:
                btn.setChecked(True)
        self._view_btn_group.buttonClicked.connect(self._on_view_mode_clicked)
        # Initial view is applied lazily at the end of this method (once the
        # corner widgets exist) via `set_view_mode`, so a non-grid stored mode
        # builds its view and grid stays the only resident one otherwise.
        # Sync the View-menu radio (if the menu was built first).
        for _m, _a in getattr(self, "_view_mode_actions", {}).items():
            _a.setChecked(_m == self._view_mode)
        # Tiny gap before the zoom slider.
        sep = QLabel(" ")
        sep.setFixedWidth(8)
        h.addWidget(sep)
        icon_lbl = QLabel()
        # lucide_pixmap renders at 2× (32×32 here) for HiDPI sharpness;
        # tag the DPR so QLabel renders it at 16×16 logical pixels
        # instead of cropping to the top-left corner.
        _spx = lucide_pixmap("search", color=COLOR_FONT_PLACEHOLDER, size=16)
        _spx.setDevicePixelRatio(2.0)
        icon_lbl.setPixmap(_spx)
        icon_lbl.setFixedSize(16, 16)
        h.addWidget(icon_lbl, 0, Qt.AlignmentFlag.AlignVCenter)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setMinimum(50)
        slider.setMaximum(600)
        slider.setSingleStep(50)
        slider.setPageStep(50)
        slider.setTickInterval(50)
        slider.setTickPosition(QSlider.TickPosition.NoTicks)
        slider.setFixedWidth(160)
        slider.setValue(int(self._card_max_width_px))
        slider.valueChanged.connect(self._on_thumb_slider_changed)
        # Slider natively renders ~22 px tall; pin to 20 + AlignVCenter so
        # it lands on the same baseline as the 26-px view buttons.
        slider.setFixedHeight(20)
        h.addWidget(slider, 0, Qt.AlignmentFlag.AlignVCenter)
        self._thumb_slider = slider
        # "Flagged for review only" (#249): a step that doubts its output
        # flags the page; this narrows the grid to the cards carrying one.
        self._review_filter_on = False
        rbtn = QToolButton()
        rbtn.setIcon(QPixmap(lucide_pixmap("flag", color=COLOR_FONT_PLACEHOLDER, size=14)))
        rbtn.setIconSize(_QSize(14, 14))
        rbtn.setCheckable(True)
        rbtn.setFixedSize(26, 26)
        rbtn.setToolTip(self.tr("Show only the scans with a page flagged for review"))
        rbtn.setStyleSheet(
            "QToolButton{background:transparent; border:1px solid transparent; "
            "border-radius:4px; padding:0px; margin:0px;}"
            f"QToolButton:hover{{background:{COLOR_BG_SURFACE_ALT};}}"
            f"QToolButton:checked{{background:{COLOR_PRIMARY_BG_SOFT}; border-color:{COLOR_PRIMARY};}}"
        )
        rbtn.toggled.connect(self.set_review_filter)
        h.addWidget(rbtn, 0, Qt.AlignmentFlag.AlignVCenter)
        self._btn_review_filter = rbtn
        # Gallery-only "Show selected" toggle. Lives in the same slot as
        # the slider; visibility flips with the active view mode.
        self._icon_lbl_search = icon_lbl
        from PySide6.QtWidgets import QCheckBox as _QCb
        self._chk_show_selected = _QCb(self.tr("Show selected"))
        self._chk_show_selected.setToolTip(
            self.tr(
                "Per-page view: each cell shows the starred (chosen) stage. "
                "Stage navigation is hidden."
            )
        )
        self._chk_show_selected.setStyleSheet(
            f"QCheckBox{{color:{COLOR_FONT_MUTED}; padding:0 4px;}}"
        )
        self._chk_show_selected.setVisible(False)
        self._chk_show_selected.toggled.connect(
            lambda on: (self._scans_gallery is not None
                        and self._scans_gallery.set_show_selected(bool(on)))
        )
        h.addWidget(self._chk_show_selected, 0, Qt.AlignmentFlag.AlignVCenter)
        self.tabs.setCornerWidget(host, Qt.Corner.TopRightCorner)
        self._tab_corner_host = host
        # Hide the corner on non-Scans tabs — both slider + view-mode
        # group are scans-tab-only controls.
        self.tabs.currentChanged.connect(self._on_tab_changed_corner)
        self._on_tab_changed_corner(self.tabs.currentIndex())
        # Initial slider-vs-checkbox visibility based on persisted view mode.
        self._sync_corner_mode_widgets()
        # Now that every corner widget exists, build the initial view lazily.
        # Grid stays the only resident view; a stored list/gallery mode builds
        # exactly one alt view.
        self.set_view_mode(getattr(self, "_view_mode", "grid"))

    def set_review_filter(self, on: bool) -> None:
        """Grid view: show only the scan cards with a page flagged for
        review (#249). Each card re-applies it when its flags change."""
        self._review_filter_on = bool(on)
        for w in self.scan_widgets_by_scan.values():
            w.set_review_filter(self._review_filter_on)
        self.scroll_layout.invalidate()

    def _on_tab_changed_corner(self, idx: int) -> None:
        host = getattr(self, "_tab_corner_host", None)
        if host is None:
            return
        host.setVisible(idx == 0)

    def _sync_corner_mode_widgets(self) -> None:
        """Show slider vs. 'Show selected' checkbox based on current view.
        Gallery hides the slider + magnifier; grid/list keep slider.
        Called on every view-mode change and at startup."""
        mode = getattr(self, "_view_mode", "grid")
        is_gallery = (mode == "gallery")
        for w in (self._thumb_slider, self._icon_lbl_search):
            w.setVisible(not is_gallery)
        # "Show selected" mode retired with exit-stage nav — always hidden.
        self._chk_show_selected.setVisible(False)
        # The review filter (#249) narrows the card grid only.
        btn = getattr(self, "_btn_review_filter", None)
        if btn is not None:
            btn.setVisible(mode == "grid")

    def _on_view_mode_clicked(self, btn) -> None:
        self.set_view_mode(btn.property("view_mode"))

    def _ensure_table(self):
        """Lazily build the table view + wire it. Returns the live widget."""
        if self._scans_table is None:
            from aglaia.gui.ScansTableView import ScansTableView
            t = ScansTableView(
                get_snap_widgets=self._scans_in_display_order,
                thumb_loader=self.thumb_loader,
                ocr_state_provider=self._ocr_branch_state_map,
                cell_states_provider=self.cell_disable_states,
                manual_fields_provider=self.manual_fields_for_layout,
            )
            t.delete_requested.connect(self.delete_scan)
            t.debug_requested.connect(self._open_debug_viewer)
            t.trash_requested.connect(self._on_table_trash_requested)
            t.step_toggle_requested.connect(self.toggle_step_disabled)
            t.rerun_requested.connect(self._on_rerun_scan)
            # Drag-grip reorder reuses the grid card-drop handler.
            t.card_dropped.connect(self._on_card_dropped)
            # Seed the thumb-row height from the current zoom slider so a
            # freshly-built table matches the rest of the UI.
            try:
                snapped = int(self._card_max_width_px)
                t.set_thumb_height(16 + int(round((snapped - 50) / 550 * 80)))
            except Exception:
                pass
            self._scans_stack.addWidget(t)
            self._scans_table = t
        return self._scans_table

    def _ensure_gallery(self):
        """Lazily build the gallery view + wire it. Returns the live widget."""
        if self._scans_gallery is None:
            from aglaia.gui.ScansGalleryView import ScansGalleryView
            g = ScansGalleryView(
                scans_provider=self._gallery_snaps,
                stages_provider=self._gallery_stages,
                stage_resolver=self._gallery_stage_resolve,
                thumb_loader=self.thumb_loader,
                default_stage_provider=self._gallery_default_stage,
                cell_states_provider=self.cell_disable_states,
                step_toggle_writer=self.toggle_step_disabled,
                branch_trashed_provider=self._gallery_branch_trashed,
                manual_fields_provider=self.manual_fields_for_layout,
                branch_trashed_writer=self._gallery_set_branch_trashed,
            )
            g.debug_requested.connect(self._open_debug_viewer)
            self._scans_stack.addWidget(g)
            self._scans_gallery = g
        return self._scans_gallery

    def _destroy_alt_view(self, which: str) -> None:
        """Tear down the table/gallery widget to free its memory once the
        user navigates away. Grid is never destroyed."""
        if which == "list" and self._scans_table is not None:
            self._scans_stack.removeWidget(self._scans_table)
            self._scans_table.deleteLater()
            self._scans_table = None
        elif which == "gallery" and self._scans_gallery is not None:
            self._scans_stack.removeWidget(self._scans_gallery)
            self._scans_gallery.deleteLater()
            self._scans_gallery = None

    def set_view_mode(self, mode: str) -> None:
        """Switch the scans view (grid / list[=table] / gallery), keeping
        the toolbar toggles, the View menu, the stack and the persisted
        setting all in sync. Safe to call from any of them.

        Only the active alt view exists: switching builds the target lazily
        and destroys the view we're leaving (grid is the persistent base)."""
        if mode not in ("list", "grid", "gallery"):
            return
        self._view_mode = mode
        # Free whichever alt view we're NOT showing.
        if mode != "list":
            self._destroy_alt_view("list")
        if mode != "gallery":
            self._destroy_alt_view("gallery")
        # Build + show the target.
        if mode == "grid":
            self._scans_stack.setCurrentWidget(self._grid_widget)
        elif mode == "list":
            t = self._ensure_table()
            self._scans_stack.setCurrentWidget(t)
            t.refresh()
        elif mode == "gallery":
            g = self._ensure_gallery()
            self._scans_stack.setCurrentWidget(g)
            # Fresh build has no prior focus; land on the latest scan the
            # first time, otherwise honour the gallery's own fallback.
            already_visited = getattr(self, "_gallery_visited", False)
            g.reload(jump_to_latest=not already_visited)
            self._gallery_visited = True
        # Sync corner widgets (slider hides on gallery, "Show selected"
        # checkbox appears in its place).
        self._sync_corner_mode_widgets()
        # Sync the toolbar toggle buttons.
        grp = getattr(self, "_view_btn_group", None)
        if grp is not None:
            for b in grp.buttons():
                b.setChecked(b.property("view_mode") == mode)
        # Sync the View-menu radio items.
        for m, act in getattr(self, "_view_mode_actions", {}).items():
            act.setChecked(m == mode)
        # Persist.
        try:
            from aglaia.app_data import db as cfg
            with cfg.session() as conn:
                cfg.set(conn, cfg.KEY_VIEW_MODE, mode)
        except Exception:
            pass

    @staticmethod
    def _stored_card_width() -> int:
        from aglaia.app_data import db as cfg
        try:
            with cfg.session() as conn:
                return int(cfg.get(conn, cfg.KEY_CARD_WIDTH, 0) or 0)
        except Exception:
            return 0

    @staticmethod
    def _voice_at_startup() -> bool:
        from aglaia.app_data import db as cfg
        try:
            with cfg.session() as conn:
                return bool(cfg.get(conn, cfg.KEY_VOICE_AT_STARTUP, False))
        except Exception:
            return False

    def _store_card_width(self) -> None:
        from aglaia.app_data import db as cfg
        try:
            with cfg.session() as conn:
                cfg.set(conn, cfg.KEY_CARD_WIDTH, int(self._card_max_width_px))
        except Exception:
            pass

    def _on_thumb_slider_changed(self, raw: int):
        # Scan to nearest multiple of 50 within [50, 600]. setValue here
        # re-emits valueChanged once but is a no-op when already scanned.
        snapped = max(50, min(600, int(round(raw / 50.0)) * 50))
        if snapped != raw:
            self._thumb_slider.blockSignals(True)
            self._thumb_slider.setValue(snapped)
            self._thumb_slider.blockSignals(False)
        if snapped == self._card_max_width_px:
            return
        self._card_max_width_px = snapped
        self._store_card_width()
        # Max width changed — clear global zoom; cards will re-seed it via
        # `final_zoom_observed` on the next refresh_composite call.
        self._global_zoom = None
        for w in self.scan_widgets_by_scan.values():
            w.set_global_zoom(None)
            w.set_max_card_width(snapped)
        # Drive the table view's thumb-row height off the same slider —
        # 50 .. 600 → 16 .. 96 (clamped inside set_thumb_height).
        if self._scans_table is not None:
            table_h = 16 + int(round((snapped - 50) / 550 * 80))
            self._scans_table.set_thumb_height(table_h)

    def _on_card_final_zoom(self, _snap_id: int, fit_zoom: float):
        """A card observed a final-step thumb at natural fit_zoom. If it's
        the smallest seen so far (or first), promote it to global zoom and
        broadcast so other cards that are now above (1+tol)*global get
        clamped down."""
        if fit_zoom <= 0:
            return
        tol = self._zoom_tolerance
        prev = self._global_zoom
        if prev is None or fit_zoom < prev * (1.0 - tol):
            self._global_zoom = fit_zoom
            for w in self.scan_widgets_by_scan.values():
                w.set_global_zoom(fit_zoom)

    def _on_settings_clicked(self):
        """Open Settings as a singleton tab in the right-side strip.
        Saved values land in the per-user config DB on Apply; the tab
        closes itself on Apply or Cancel."""
        if self._settings_tab is not None:
            self.tabs.setCurrentWidget(self._settings_tab)
            return
        from aglaia.gui.SettingsTab import SettingsTab
        from aglaia.gui.theme import lucide as _lucide_tab
        tab = SettingsTab()
        tab.applied.connect(self._on_settings_applied)
        tab.cancel_requested.connect(self._close_settings_tab)
        tab.open_downloader_requested.connect(self._open_model_downloader)
        # The same editor as the pencil of the Capture tab.
        tab.edit_shortcuts_requested.connect(self._edit_shortcuts)
        idx = self.tabs.addTab(tab, _lucide_tab("settings", size=14), self.tr("Settings"))
        self.tabs.setTabToolTip(idx, self.tr("Settings"))
        self.tabs.setCurrentIndex(idx)
        self._settings_tab = tab

    def _open_model_downloader(self, autostart_keys: list[str] | None = None) -> None:
        """Open the Model Downloader dialog (singleton, modeless).

        ``autostart_keys`` (model spec keys) begin downloading immediately —
        used by the first-run install invite."""
        existing = getattr(self, "_downloader_dialog", None)
        if existing is not None and existing.isVisible():
            if autostart_keys:
                existing.autostart(autostart_keys)
            existing.raise_()
            existing.activateWindow()
            return
        from aglaia.gui.ModelDownloaderTab import ModelDownloaderDialog
        dlg = ModelDownloaderDialog(self, autostart_keys=autostart_keys)

        def _on_close(*_):
            setattr(self, "_downloader_dialog", None)
            # Refresh engine availability — the user may have just
            # finished downloading the engine they're trying to use.
            try:
                self._ocr_tab.refresh_engines()
            except Exception:
                pass

        dlg.finished.connect(_on_close)
        self._downloader_dialog = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _on_settings_applied(self) -> None:
        self._apply_settings_changes()
        self._close_settings_tab()
        self.toast(self.tr("Settings applied."))

    def _close_settings_tab(self) -> None:
        tab = self._settings_tab
        if tab is None:
            return
        idx = self.tabs.indexOf(tab)
        if idx >= 0:
            self.tabs.removeTab(idx)
        tab.deleteLater()
        self._settings_tab = None

    def _apply_settings_changes(self) -> None:
        """Pick up settings the running session can adopt without a
        restart — OCR defaults and the tip button flip live. Theme is
        intentionally NOT applied live: every inline f-string in the
        widget tree was baked against the import-time palette, so a
        runtime swap leaves half the UI in the wrong colours. Prompt
        the user to restart instead."""
        from aglaia.app_data import db as cfg
        with cfg.session() as conn:
            theme = str(cfg.get(conn, cfg.KEY_THEME, "system") or "system")
            ocr_defaults = cfg.get(conn, cfg.KEY_OCR_DEFAULTS, {}) or {}
            workers = cfg.get(conn, cfg.KEY_WORKERS, 0)
        # Compare against the theme this session was started with —
        # ``_session_theme`` is stashed at MainWindow construction.
        if theme != getattr(self, "_session_theme", theme):
            self._prompt_theme_restart()
        # Worker count is baked into the running chain at startup; a change only
        # takes effect on restart (not on reprocess).
        if workers != getattr(self, "_session_workers", workers):
            QMessageBox.information(
                self, self.tr("Worker processes"),
                self.tr("The new worker count will apply on next startup."))
        # Swap-risk warning when a MANUAL count won't fit in RAM (auto is already
        # RAM-capped). Dismissable via a 'don't warn again' checkbox.
        try:
            self._maybe_warn_workers_ram(int(workers or 0))
        except Exception:
            pass
        self._show_tip_button()
        if hasattr(self, "_export_tab"):
            self._export_tab.apply_pdf_defaults()
        if hasattr(self, "ocr_frame"):
            langs = list(ocr_defaults.get("languages") or [])
            engine = ocr_defaults.get("engine")
            if langs:
                self.ocr_frame.lang_input.set_tags(langs)
            if engine:
                self.ocr_frame.engine_group.set_current_key(engine)
        # NB: the sidebar "NN workers" label is NOT refreshed here — it reflects
        # the count the chain is actually RUNNING with, which doesn't change
        # until restart. Refreshing it to the new setting would be a lie.

    def _prompt_theme_restart(self) -> None:
        """Tell the user the new theme will fully apply on next startup."""
        QMessageBox.information(
            self, self.tr("Theme"),
            self.tr("Will apply on next startup."),
        )

    def _maybe_warn_workers_ram(self, workers: int) -> None:
        """Warn (dismissably) when a MANUAL worker count won't fit in RAM.
        Auto is already RAM-capped, so 0 (auto) never warns."""
        if workers <= 0:
            return
        from aglaia.app_data import db as cfg
        from aglaia.worker_count import ram_warning
        msg = ram_warning(workers)
        if not msg:
            return
        with cfg.session() as conn:
            if bool(cfg.get(conn, cfg.KEY_WORKERS_RAM_WARN_DISMISSED, False)):
                return
        from PySide6.QtWidgets import QCheckBox
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(self.tr("Worker processes"))
        box.setText(msg)
        cb = QCheckBox(self.tr("Don't warn again"))
        box.setCheckBox(cb)
        box.exec()
        if cb.isChecked():
            with cfg.session() as conn:
                cfg.set(conn, cfg.KEY_WORKERS_RAM_WARN_DISMISSED, True)

    def _open_log_tab(self):
        """Open or focus the closable Log tab. Seeded with the rolling
        buffer from ProcessMonitor so users see prior history."""
        if self._log_tab is not None:
            self.tabs.setCurrentWidget(self._log_tab)
            return
        from aglaia.gui.theme import lucide as _lucide_tab
        viewer = self._LogViewerWidget(self.monitor_thread.log_buffer)
        idx = self.tabs.addTab(viewer, _lucide_tab("logs", size=14), self.tr("Log"))
        self.tabs.setTabToolTip(idx, self.tr("Console log history"))
        self.tabs.setCurrentIndex(idx)
        self._log_tab = viewer

    def closeEvent(self, event):
        if self.webcam_thread is not None:
            self.webcam_thread.stop()
        self.monitor_thread.stop()
        if self.voice_thread is not None:
            try:
                self.voice_thread.stop()
                self.voice_thread.quit()
                self.voice_thread.wait(2000)
            except Exception:
                pass
        # Off-chain OCR worker is a QThread — stop it explicitly.
        ocr = getattr(self, "_ocr_worker", None)
        if ocr is not None:
            try:
                ocr.cancel()
                ocr.wait(3000)
            except Exception:
                pass
        # Model-downloader worker threads are unparented QThreads (so the
        # sweep below can't see them) — stop them at the source. This was the
        # reported quit-crash: closing the app mid-download.
        dlg = getattr(self, "_downloader_dialog", None)
        if dlg is not None:
            try:
                dlg.shutdown()
            except Exception:
                pass
        # Defensive sweep: any QThread still running at this point (pipeline
        # preview, debug overlay, model download, …) must be stopped before the
        # interpreter tears QApplication down, or Qt aborts the process with
        # "QThread: Destroyed while thread is still running" (SIGABRT on quit).
        from PySide6.QtCore import QThread
        for t in self.findChildren(QThread):
            try:
                if t.isRunning():
                    t.quit()
                    if not t.wait(3000):
                        t.terminate()
                        t.wait(1000)
            except Exception:
                pass
        try:
            self.thumb_loader.close()
        except Exception:
            pass

        # Clear ._temp directory
        temp_dir = self.args.workspace_dir / self.output_dir_name / "._temp"
        if temp_dir.exists():
            try:
                shutil.rmtree(temp_dir)
            except Exception as e:
                print(f"Failed to clear temp directory: {e}")

        event.accept()
