# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Per-node debug viewer for the Qt GUI.

Click a thumb in `ScanItemWidget`, get a closable tab inside the main
window that walks the node's chain (root → leaf) and renders every step
through the shared renderers (`aglaia/storage/debug_chain.py`). The strip on
the left shows step minis; the
main pane on the right shows the currently-selected step at its full
rendered size.

Public surface:

  * `DebugViewerWidget` — QWidget used inside the MainWindow tab strip.
  * `DebugViewerDialog` — thin QDialog wrapper kept for any caller that
    still wants a free-floating window (currently none in tree).
"""
from __future__ import annotations

import base64
import json
import threading
from typing import Optional

from PySide6.QtCore import (QCoreApplication, QPointF, QSize, Qt, QThread,
                            QTimer, Signal)
from PySide6.QtGui import (QColor, QFont, QIcon, QImage, QPainter, QPen, QPixmap,
                           QPolygonF)
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QListWidget, QListWidgetItem, QToolButton,
    QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy, QSlider, QSplitter,
    QStackedWidget, QVBoxLayout, QWidget,
)

from aglaia.gui.DebugEditCanvas import EditCanvas
from aglaia.gui.ZoomCanvas import ZoomToolbar
from aglaia.gui.step_names import block_name, stored_step_title
from aglaia.gui.colors import (
    active_palette_name,
    COLOR_BG_ZEBRA_EVEN,
    COLOR_BG_ZEBRA_ODD,
    COLOR_ERROR,
    COLOR_FONT_MUTED,
    COLOR_FONT_PRIMARY,
    COLOR_OUTLINE_BUTTON,
    COLOR_PRIMARY,
    COLOR_PRIMARY_BG_STRONG,
    COLOR_SUCCESS,
    COLOR_REVIEW,
    COLOR_WARNING,
)
from aglaia.meta_schema import MetaKind
from aglaia.storage.db import db_session, open_db
from aglaia.storage.debug_chain import _render_one, _walk_chain
from aglaia.storage.repo import ManualOverrideRepo
from aglaia.storage.debug_renderers import render_chain_overlays


class _OverlayJob(QThread):
    """Background worker that runs the per-processor renderers from
    ``debug_renderers`` and emits one list of ``{label, url}`` dicts
    when done. Heavy (trap + dewarp recompute spans on the raw ink) so
    we don't block the GUI thread."""

    done = Signal(list)
    failed = Signal(str)

    def __init__(self, db_path: str, leaf_node_id: int, parent=None):
        super().__init__(parent)
        self._db_path = db_path
        self._leaf = leaf_node_id

    def run(self) -> None:
        try:
            conn = open_db(self._db_path)
            try:
                with _PAGE_DEWARP_CFG:
                    images = render_chain_overlays(conn, self._leaf)
            finally:
                conn.close()
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")
            return
        self.done.emit(images)


#: page-dewarp keeps its tuning in ONE process-wide config object. The overlay
#: renderer swaps its own values in for its span pass; building a dewarp
#: problem (the live curl preview's tuner) stamps the step's. Run side by side
#: on two threads, either can read the other's values — a page then "has" one
#: span. Both hold this lock for the whole of their pass.
_PAGE_DEWARP_CFG = threading.Lock()

#: Live-preview jobs still running, held here rather than by their viewer: a
#: tab closed mid-solve must not destroy a running QThread (Qt aborts the
#: process on that). Each removes itself when it finishes.
_LIVE_JOBS: set = set()


def _hold(job: QThread) -> QThread:
    _LIVE_JOBS.add(job)
    job.finished.connect(lambda j=job: _LIVE_JOBS.discard(j))
    return job


class _CurlPrepJob(QThread):
    """Builds the page's `CurlTuner` off the GUI thread (#273): decode the
    dewarp's input node and assemble its spans and keypoints, once per page —
    the expensive half of a dewarp."""

    done = Signal(object, object)       # key, CurlTuner
    failed = Signal(object, str)        # key, reason

    def __init__(self, db_path: str, node_id: int, options, overrides: dict,
                 key):
        super().__init__()
        self._db_path, self._node_id = db_path, int(node_id)
        self._options, self._overrides, self._key = options, overrides, key

    def run(self) -> None:
        from aglaia.processors.curl_tuner import tuner_for_node
        try:
            conn = open_db(self._db_path)
            try:
                with _PAGE_DEWARP_CFG:
                        tuner = tuner_for_node(conn, self._node_id,
                                           options=self._options,
                                           overrides=self._overrides)
            finally:
                conn.close()
        except Exception as e:  # noqa: BLE001 — the preview degrades, the editor stays
            self.failed.emit(self._key, f"{type(e).__name__}: {e}")
            return
        self.done.emit(self._key, tuner)


class _CurlSolveJob(QThread):
    """One live frozen-curl solve + low-resolution output (#273), ~30-150 ms.
    Never more than one per viewer in flight: the viewer keeps only the
    LATEST slider position waiting, so a fast drag cannot queue solves."""

    done = Signal(object, object)       # key, payload
    failed = Signal(object, str)

    def __init__(self, tuner, curl: dict, key, max_side: int):
        super().__init__()
        self._tuner, self._curl, self._key = tuner, dict(curl), key
        self._max_side = int(max_side)

    def run(self) -> None:
        from aglaia.storage.debug_renderers import dewarp_grid_lattice
        try:
            fit = self._tuner.solve(self._curl)
            image = self._tuner.render(fit, self._max_side)
            lattice = dewarp_grid_lattice(fit.replay_params, 18, 28)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(self._key, f"{type(e).__name__}: {e}")
            return
        self.done.emit(self._key, {"fit": fit, "image": image,
                                   "lattice": lattice})


class _CurlCandidatesJob(QThread):
    """"Find a better fit" (#274): the tuner's frozen-curl multi-start, ~2-4 s,
    with a thumbnail of each candidate. Holds the viewer's solve slot — the
    tuner is not re-entrant — so live slider solves wait for it."""

    progress = Signal(object, int, int)  # key, done, total
    done = Signal(object, object)        # key, [{"fit", "image"}]
    failed = Signal(object, str)

    def __init__(self, tuner, key, thumb_side: int):
        super().__init__()
        self._tuner, self._key, self._side = tuner, key, int(thumb_side)

    def run(self) -> None:
        try:
            fits = self._tuner.candidates(
                4, progress=lambda i, n: self.progress.emit(self._key, i, n))
            out = [{"fit": f, "image": self._tuner.render(f, self._side)}
                   for f in fits]
        except Exception as e:  # noqa: BLE001
            self.failed.emit(self._key, f"{type(e).__name__}: {e}")
            return
        self.done.emit(self._key, out)


class _CurlSlider(QSlider):
    """A QSlider that can shade the part of its groove that does nothing
    (#281): past the solver's ±0.5 slope clip a curl slider moves and the
    page does not, which reads as a broken control unless it is shown."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._live: Optional[tuple[int, int]] = None

    def set_live_range(self, live: Optional[tuple[int, int]]) -> None:
        self._live = live
        self.update()

    def dead_ranges(self) -> list[tuple[int, int]]:
        """Slider-position intervals with no effect."""
        if self._live is None:
            return []
        lo, hi = self._live
        out = []
        if lo > self.minimum():
            out.append((self.minimum(), lo))
        if hi < self.maximum():
            out.append((hi, self.maximum()))
        return out

    def paintEvent(self, ev) -> None:  # noqa: N802
        super().paintEvent(ev)
        dead = self.dead_ranges()
        if not dead:
            return
        from PySide6.QtWidgets import QStyle, QStyleOptionSlider
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        groove = self.style().subControlRect(
            QStyle.ComplexControl.CC_Slider, opt,
            QStyle.SubControl.SC_SliderGroove, self)
        span = max(1, self.maximum() - self.minimum())
        p = QPainter(self)
        col = QColor(COLOR_WARNING)
        col.setAlpha(110)
        for a, b in dead:
            x0 = groove.left() + (a - self.minimum()) * groove.width() / span
            x1 = groove.left() + (b - self.minimum()) * groove.width() / span
            p.fillRect(int(x0), groove.top() - 2, max(1, int(x1 - x0)),
                       groove.height() + 4, col)
        p.end()


def _gray_or_rgb_qimage(arr) -> QImage:
    import numpy as np
    a = np.ascontiguousarray(arr)
    if a.ndim == 2:
        img = QImage(a.data, a.shape[1], a.shape[0], a.strides[0],
                     QImage.Format.Format_Grayscale8)
    else:
        img = QImage(a.data, a.shape[1], a.shape[0], a.strides[0],
                     QImage.Format.Format_RGB888)
    return img.copy()       # own the pixels: `a` dies with this frame


def _draw_overlay(pix: QPixmap, processor: str, meta: dict) -> QPixmap:
    """Paint per-processor debug overlays on a copy of ``pix``.

    Currently supported:

    * ROI polygon (``meta['roi']``) — red outline. Every processor that
      tracks the image's content rect stores this.
    * ``skew`` — tilt indicator + angle caption, on the step that PROVIDES it.
    * the processor class's ``summary(meta)`` — caption coloured by status,
      its fixed vocabulary translated (`_tr_summary`).
    * Status badge from ``meta['status']`` (Status enum int) — green /
      amber / red dot upper-left.

    Returns the original pixmap if nothing applies."""
    if pix is None or pix.isNull():
        return pix
    out = QPixmap(pix)
    p = QPainter(out)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    w, h = out.width(), out.height()
    thick = max(2, int(min(w, h) / 320))

    roi = meta.get("roi")
    if isinstance(roi, list) and len(roi) >= 3:
        try:
            pts = [QPointF(float(x), float(y)) for (x, y) in roi]
            poly = QPolygonF(pts)
            pen = QPen(QColor(COLOR_ERROR))
            pen.setWidth(thick)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolygon(poly)
        except Exception:
            pass

    cls = _processor_cls(processor)
    skew = meta.get("skew")
    # The step that PROVIDES the skew draws it — not every later step whose
    # meta still carries the value.
    provides = cls.declared_meta("provides") if cls is not None else frozenset()
    if "skew" in provides and isinstance(skew, (int, float)):
        import math
        # Tilt axis through image centre at the detected angle.
        cx, cy = w / 2, h / 2
        rad = math.radians(float(skew))
        half = max(w, h) * 0.4
        dx = half * math.cos(rad)
        dy = half * math.sin(rad)
        pen = QPen(QColor(COLOR_PRIMARY))
        pen.setWidth(thick)
        pen.setStyle(Qt.PenStyle.DashLine)
        p.setPen(pen)
        p.drawLine(QPointF(cx - dx, cy - dy), QPointF(cx + dx, cy + dy))
        # Caption upper-right.
        pad = max(8, int(min(w, h) / 120))
        _draw_caption(p, w - pad, pad,
                       QCoreApplication.translate(
                           "DebugViewer", "skew = {value:+.2f}°"
                       ).format(value=skew),
                       COLOR_PRIMARY, anchor_right=True,
                       image_size=(w, h))

    # The step's own one-liner (#142) — fallback reason, forced OOB, …
    summary = ""
    if cls is not None:
        try:
            summary = cls.summary(meta)
        except Exception:  # noqa: BLE001 — a caption must not break the view
            summary = ""
    if summary:
        pad = max(8, int(min(w, h) / 120))
        gap = max(28, int(min(w, h) / 30))
        _draw_caption(p, pad, h - gap, _tr_summary(summary),
                      _status_color(meta, default=COLOR_FONT_PRIMARY),
                      image_size=(w, h))

    status = meta.get("status")
    if isinstance(status, int):
        p.setBrush(QColor(_status_color(meta)))
        p.setPen(Qt.PenStyle.NoPen)
        dot = max(14, int(min(w, h) / 80))
        pad = max(8, int(min(w, h) / 120))
        p.drawEllipse(pad, pad, dot, dot)

    p.end()
    return out


def _status_color(meta: dict, default: str = COLOR_FONT_MUTED) -> str:
    """The colour of a step's ``meta['status']`` (the `Status` enum):
    green / amber / red, yellowish green for a flagged page; ``default`` when there is none."""
    from aglaia.Status import Status
    status = meta.get("status")
    if not isinstance(status, int):
        return default
    return {int(Status.SUCCESS): COLOR_SUCCESS,
            int(Status.WARNING): COLOR_WARNING,
            int(Status.REVIEW): COLOR_REVIEW,
            int(Status.ERROR): COLOR_ERROR}.get(int(status), default)


def _tr_summary(text: str) -> str:
    """A class `summary()` translated for the canvas. The summary is plain
    English — it is also the log line — so its fixed vocabulary is looked up
    here, part by part (`" · "`-joined); anything else is shown as is.

    Each call spells out `QCoreApplication.translate("DebugViewer", "…")`:
    lupdate only records a context for that literal form — through a local
    wrapper (or an alias named `tr`) the entries land in an empty context and
    never match at runtime."""
    out = []
    for part in text.split(" · "):
        head, sep, rest = part.partition(": ")
        if sep and head == "fallback":
            out.append(QCoreApplication.translate("DebugViewer", "fallback: {reason}").format(reason=rest))
        elif sep and head == "keystone failed":
            out.append(QCoreApplication.translate("DebugViewer", "keystone failed: {reason}").format(reason=rest))
        elif part == "keystone failed":
            out.append(QCoreApplication.translate("DebugViewer", "keystone failed"))
        elif part == "failed":
            out.append(QCoreApplication.translate("DebugViewer", "failed"))
        elif part == "OOB forced":
            out.append(QCoreApplication.translate("DebugViewer", "OOB forced"))
        else:
            out.append(part)
    return " · ".join(out)


def _draw_caption(p: QPainter, x: float, y: float, text: str,
                   color: str, anchor_right: bool = False,
                   image_size: Optional[tuple[int, int]] = None) -> None:
    """Translucent black pill + coloured text. Used by every overlay
    that adds a corner label so callers don't repeat font / box code.
    Font scales with image dimensions so the caption stays readable on
    multi-megapixel scans (fixed 13 px is invisible at source res)."""
    if image_size is not None:
        iw, ih = image_size
        px = max(16, int(min(iw, ih) / 55))
    else:
        px = 13
    font = QFont()
    font.setPixelSize(px)
    font.setBold(True)
    p.setFont(font)
    fm = p.fontMetrics()
    pad_x = max(6, px // 2)
    pad_y = max(3, px // 4)
    tw = fm.horizontalAdvance(text) + pad_x * 2
    th = fm.height() + pad_y * 2
    if anchor_right:
        x = x - tw
    p.setBrush(QColor(0, 0, 0, 180))
    p.setPen(Qt.PenStyle.NoPen)
    radius = max(4, px // 3)
    p.drawRoundedRect(int(x), int(y), tw, th, radius, radius)
    p.setPen(QColor(color))
    p.drawText(int(x + pad_x), int(y + th - pad_y - fm.descent()), text)


#: Row background per KIND OF STEP, not per row index (M9 #98) nor per name.
#
# The strip used to zebra on the row INDEX, which carries no information: two
# adjacent look-alike stages got two different shades and two unrelated stages
# got the same one. Keyed by the processor's `REPLAY_TRAIT`, the strip reads as
# BANDS — warps (COORDINATE), crops/splits (ROI), pixel ops (PIXEL_VALUE) — so
# a plugin step gets its band from its declaration, with no table to extend
# (#142). Consecutive rows of one band alternate light/dark (see `_band_for`),
# so DPIfixer → SkewFinder read as one band with a seam.
_BAND_HUES: dict[str, tuple[str, str]] = {
    "coordinate":  ("#26313a", "#202a33"),
    "roi":         ("#3a2f26", "#312820"),
    "pixel_value": ("#2a2a2e", "#232327"),
}
_BAND_LIGHT: dict[str, tuple[str, str]] = {
    "coordinate":  ("#e2ecf5", "#d5e2ee"),
    "roi":         ("#f5eae0", "#eddfd2"),
    "pixel_value": ("#eeeef1", "#e4e4e9"),
}


def _processor_cls(processor: str):
    """The registered class for a stored `processor_name`, or None (raw
    root, replay node, a plugin no longer installed)."""
    if not processor:
        return None
    try:
        from aglaia.processors.registry import get_processor
        info = get_processor(processor)
    except Exception:  # noqa: BLE001
        return None
    return info.processor_cls if info else None


def _trait_of(processor: str) -> str | None:
    trait = getattr(_processor_cls(processor), "REPLAY_TRAIT", None)
    return getattr(trait, "value", None)


def _band_for(trait: str | None, run: int) -> str:
    """Row background for a step of `trait`, `run` counting the rows of that
    same trait just above it. A step with no trait falls back to the zebra."""
    table = _BAND_HUES if active_palette_name() == "dark" else _BAND_LIGHT
    pair = table.get(trait or "")
    if pair is None:
        return COLOR_BG_ZEBRA_EVEN if run % 2 == 0 else COLOR_BG_ZEBRA_ODD
    return pair[run % 2]


#: POLYGON fields whose vertex count is fixed: a keystone is a projective map
#: from exactly four points, so its quad takes no inserted vertex.
_FIXED_VERTEX_FIELDS = frozenset({"quad"})

#: The one POLYGONS field stored SCAN-wide rather than on the branch: the
#: layout set decides how many branches exist, so it belongs to none of them.
_TRUNK_FIELD = "layouts"


def _editable(processor: str, edits=None) -> dict:
    """The stage's `EDITABLE` declaration (field → MetaKind), from its class.
    `edits`: the fields of this ROW, for a step shown as several."""
    ed = getattr(_processor_cls(processor), "EDITABLE", None) or {}
    return {f: k for f, k in ed.items() if edits is None or f in edits}


def _stage_editable(processor: str, geom: dict, edits=None) -> dict:
    """`EDITABLE`, plus `erase` when the stage's pane offers it: a plugin
    renderer that hands `debug_pane(erase=…)` owns the erase set even if its
    class predates `EDITABLE`."""
    ed = _editable(processor, edits)
    if (geom or {}).get("erase") is not None:
        ed.setdefault("erase", MetaKind.POLYGONS)
    return ed


def _owned_fields(processor: str, geom: dict, edits=None) -> tuple:
    """The override fields this stage owns — what "Clear override" drops: its
    editable fields, plus the frame each spatial one was drawn on."""
    fields: list[str] = []
    for f, kind in _stage_editable(processor, geom, edits).items():
        fields.append(f)
        if kind is MetaKind.POLYGON:
            fields.append("frame_wh")
        elif kind is MetaKind.POLYGONS:
            fields.append(f"{f}_frame_wh")
    return tuple(dict.fromkeys(fields))


def _editor_plan(processor: str, geom: dict, edits=None) -> dict:
    """What the handle layer edits on this stage, from its class.

    ``field``: the override field the handles write (None: no shape);
    ``kind``: POLYGON (vertex handles) or POLYGONS (one polygon per region,
    trash/add badges); ``insert``: whether a vertex may be added;
    ``rotation``: whether the stage edits an angle (`skew_deg`). A field gets
    handles only when the stage's pane put its geometry under that name."""
    geom = geom or {}
    ed = _stage_editable(processor, geom, edits)
    for f, kind in ed.items():
        if kind is MetaKind.POLYGONS and f != _TRUNK_FIELD and geom.get(f) is not None:
            return {"field": f, "kind": kind, "insert": True, "rotation": False}
    if ed.get(_TRUNK_FIELD) is MetaKind.POLYGONS and geom.get(_TRUNK_FIELD):
        return {"field": _TRUNK_FIELD, "kind": MetaKind.POLYGONS,
                "insert": True, "rotation": False}
    poly = next((f for f, kind in ed.items() if kind is MetaKind.POLYGON), None)
    return {"field": poly, "kind": MetaKind.POLYGON if poly else None,
            "insert": poly not in _FIXED_VERTEX_FIELDS,
            "rotation": "skew_deg" in ed}


class DebugViewerWidget(QWidget):
    """Strip of thumbs | zoomable page image | controls. Lives inside a tab;
    the enclosing `QTabWidget` owns close + lifecycle.

    The controls sit BESIDE the image, never under it: pages are taller than
    wide, so height is what limits how large one is shown.

    Re-renders the full chain at construction time (~250 ms typical).
    Re-fits the current pixmap on resize so the picture always fills the
    available pane without manual scrollbar dancing.
    """

    #: Auto-process, remembered for the SESSION rather than persisted: it is
    #: a working mode, not a preference, and a user who turned it off to
    #: batch a page's edits does not want that decision to outlive the app.
    _AUTO_PROCESS_DEFAULT = True
    _auto_process_session: Optional[bool] = None
    #: Column widths and "Large image", remembered for the session: each page
    #: opens its own tab, and the layout should not reset with every one.
    _split_session: Optional[list] = None
    _large_session: bool = False
    STRIP_W = 220
    PANEL_W = 320

    def __init__(self, db_path: str, leaf_node_id: int,
                 title_hint: str = "", parent=None, *, reprocess_cb=None,
                 step_options_cb=None):
        super().__init__(parent)
        self.db_path = db_path
        self.leaf_node_id = leaf_node_id
        #: ``cb(step_name) -> options | None`` — a step's option object as
        #: the running chain holds it (calibration injected). The live curl
        #: preview builds its dewarper from it; without one it rebuilds the
        #: step from the project's stored pipeline.
        self._step_options_cb = step_options_cb
        self._row_nodes: list[tuple] = []
        # Live curl preview (#273): the tuner for the selected page, the key
        # it was built for, the latest slider position not yet solved, and
        # the job in flight (at most one of each kind).
        self._tuner = None
        self._tuner_key = None
        self._tuner_failed: Optional[str] = None
        self._prep_job: Optional[QThread] = None
        self._solve_job: Optional[QThread] = None
        self._live_pending: Optional[dict] = None
        self._want_candidates = False
        self._live_timer = QTimer(self)
        self._live_timer.setSingleShot(True)
        self._live_timer.timeout.connect(self._submit_live)
        #: ``cb(scan_id, branch_path)`` — reruns one page-branch from its
        #: split point. Without it the editor still stores overrides; only
        #: the rerun is unavailable.
        self._reprocess_cb = reprocess_cb
        self._row_keys: list[tuple] = []
        # Node `step_idx` per strip row: where a branch rerun starts (#211).
        self._row_steps: list[int | None] = []
        self._overlay_geom: list[dict] = []
        self._pending_edit: dict = {}
        self._current_geom: dict = {}
        self._poly_field = "roi"
        self._poly_kind = None
        self._busy = False
        self._binding_override: Optional[str] = None
        self._pending_slider: dict = {}
        self._slider_timer = QTimer(self)
        self._slider_timer.setSingleShot(True)
        self._slider_timer.timeout.connect(self._commit_slider)
        # Must exist before `_load()`: seeding the strip selects a row, which
        # paints through `_on_row_changed`.
        self._overlay_bytes: list[Optional[bytes]] = []
        self.title_hint = title_hint or self.tr("node {n}").format(n=leaf_node_id)

        root = QHBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        self._split = QSplitter(Qt.Orientation.Horizontal)
        self._split.setChildrenCollapsible(False)
        root.addWidget(self._split)

        self.strip = QListWidget()
        self.strip.setMinimumWidth(120)
        self.strip.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # Title-above-thumb rows are drawn via custom item widgets, so
        # the built-in icon slot is unused. Drop spacing/margins so the
        # zebra-banded rows sit flush.
        self.strip.setSpacing(0)
        self.strip.setStyleSheet(
            f"QListWidget {{ border: 1px solid {COLOR_OUTLINE_BUTTON}; }}"
            "QListWidget::item { padding: 0px; border: none; }"
            f"QListWidget::item:selected {{ background-color: {COLOR_PRIMARY_BG_STRONG}; }}"
        )
        self.strip.currentRowChanged.connect(self._on_row_changed)
        self._split.addWidget(self.strip)

        # Middle pane: reusable ZoomCanvas (fit + PiP-on-hover), plus a
        # small zoom toolbar above it. Replaces the old QScrollArea +
        # QLabel pair that re-fit on resize manually.
        right = QWidget()
        right_v = QVBoxLayout(right)
        right_v.setContentsMargins(0, 0, 0, 0)
        right_v.setSpacing(4)
        self.canvas = EditCanvas(placeholder=self.tr("Select a step"))
        self.canvas.edited.connect(self._on_canvas_edited)
        self.canvas.edit_finished.connect(self._on_canvas_edit_finished)
        self.canvas.layout_action.connect(self._on_layout_action)
        self.canvas.pin_dragged.connect(self._on_pin_dragged)
        self.canvas.traced.connect(self._on_traced)
        self.canvas.trace_deleted.connect(self._on_trace_deleted)
        # What the live drag is showing, not yet written. See
        # `_on_canvas_edit_finished`.
        self._pending_canvas: dict = {}
        bar = QHBoxLayout()
        bar.setContentsMargins(2, 0, 2, 0)
        self.zoom_bar = ZoomToolbar(self.canvas, default=2.0)
        bar.addWidget(self.zoom_bar)
        bar.addStretch(1)
        # This view exists to show the debug data. Overlays are the point,
        # not an option, so there is no toggle: they replace the bare image
        # as soon as the background renderer is done (M9 #97).
        self._overlay_note = QLabel(self.tr("Rendering overlays…"))
        self._overlay_note.setStyleSheet(
            f"color: {COLOR_FONT_MUTED}; font-size: 11px;")
        bar.addWidget(self._overlay_note)
        self.large_btn = QPushButton(self.tr("Large image"))
        self.large_btn.setCheckable(True)
        self.large_btn.setToolTip(self.tr(
            "Hide the step list and the controls to give the image all the "
            "room."))
        self.large_btn.toggled.connect(self._on_large_toggled)
        bar.addWidget(self.large_btn)
        right_v.addLayout(bar)
        right_v.addWidget(self.canvas, 1)
        self._split.addWidget(right)
        # Third column: the controls, and the step's data under them.
        self._panel = QSplitter(Qt.Orientation.Vertical)
        self._panel.setChildrenCollapsible(False)
        self._panel.setMinimumWidth(240)
        self._panel.addWidget(self._build_editor())
        # Meta panel — shows the node's ``meta_json``
        # dict pretty-printed. Lets the user inspect the diagnostic
        # data the overlay is rendering from (angle, status, ROI, …)
        # without re-hitting the DB.
        self.meta_view = QPlainTextEdit()
        self.meta_view.setReadOnly(True)
        self.meta_view.setMinimumHeight(60)
        self.meta_view.setStyleSheet(
            f"QPlainTextEdit {{"
            f"  background: transparent;"
            f"  color: {COLOR_FONT_MUTED};"
            f"  border-top: 1px solid {COLOR_OUTLINE_BUTTON};"
            f"  font-size: 11px;"
            f"}}"
        )
        mono = QFont("Menlo")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        mono.setPixelSize(11)
        self.meta_view.setFont(mono)
        self._panel.addWidget(self.meta_view)
        self._panel.setStretchFactor(0, 3)
        self._panel.setStretchFactor(1, 1)
        self._split.addWidget(self._panel)
        # A wider window widens the image, not the side columns.
        for i, stretch in enumerate((0, 1, 0)):
            self._split.setStretchFactor(i, stretch)
        self._split.setSizes(self._split_session
                             or [self.STRIP_W, 900, self.PANEL_W])
        self._split.splitterMoved.connect(self._on_split_moved)
        self.large_btn.setChecked(self._large_session)

        # Row widgets parallel `self.strip.item(i)`; tracked so the
        # selection-frame paint can target the active row directly
        # (setItemWidget masks the built-in `item:selected` highlight,
        # so the visible "selected" cue has to live on the row widget).
        # Must be initialised BEFORE `_load()` because `_build_strip_row`
        # appends to them per row.
        self._row_widgets: list[QWidget] = []
        self._row_zebra: list[str] = []
        self._load()
        # Kick off the overlay renderer after the bare images are up.
        # Slot fires on the GUI thread; pixmaps swap as soon as the
        # toggle is flipped.
        self._overlay_job = _OverlayJob(self.db_path, self.leaf_node_id, self)
        self._overlay_job.done.connect(self._on_overlay_ready)
        self._overlay_job.failed.connect(self._on_overlay_failed)
        self._overlay_job.start()

    def _on_split_moved(self, *_a) -> None:
        type(self)._split_session = self._split.sizes()

    def _on_large_toggled(self, on: bool) -> None:
        type(self)._large_session = bool(on)
        self.strip.setVisible(not on)
        self._panel.setVisible(not on)

    def _show_editor_page(self, index: int) -> None:
        """Switch the control page, and size the stack to THAT page: a
        QStackedWidget is otherwise as tall as its tallest one."""
        ignored, preferred = QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        for i in range(self._editor_stack.count()):
            w = self._editor_stack.widget(i)
            w.setSizePolicy(preferred, preferred if i == index else ignored)
        self._editor_stack.setCurrentIndex(index)
        self._editor_stack.updateGeometry()

    #: Slider ranges, chosen for MANUAL tuning rather than for the fit's own
    #: freedom, and measured against the corpus rather than guessed.
    #:
    #: `arch` and `tilt` are NOT the fitted parameters. The solver fits α and
    #: β, the sheet's slopes at its two fixed points (model x = 0, the left
    #: edge, and x = 1; z is pinned to 0 at both). Neither moves one visible
    #: thing on its own, which is why they are unusable by hand. The rotation
    #: of the pair is:
    #:
    #:     arch = (α − β)/2      tilt = (α + β)/2
    #:     α = arch + tilt       β = tilt − arch
    #:
    #: and z(0.5) = (α − β)/8 = arch/4: arch alone bends the sheet between
    #: its fixed points, tilt alone slides that bend left or right. They
    #: decouple. The second fixed point is NOT the right edge: the model page
    #: is 1.1-1.9 units wide, so x = 1 sits at 52-88 % of the width and the
    #: rest is extrapolated (bounded by #252). The arch tooltip says where it
    #: falls on the selected page.
    #:
    #: Arch and tilt run to the solver's own slope bound (`CURL_CLIP`): joint
    #: fits do sit on it, and a slider that stops short throws such a page at
    #: the first touch. γ reaches past the fit's own
    #: grid (±0.10), where the best hand-found points sat. The curl sliders
    #: are non-linear (`_CURVE`): fine near 0, where most pages live, coarse
    #: at the ends.
    _RANGES = {
        "skew_deg": (-15.0, 15.0, 0.05),
        "arch": (-0.5, 0.5, 0.001),
        "tilt": (-0.5, 0.5, 0.001),
        "gamma": (-0.15, 0.15, 0.001),
    }
    #: Non-linear curl sliders: value = hi·(a·t + (1 − a)·t³), t ∈ [−1, 1]
    #: the knob position. `a` is the linear share — the slope at 0 relative
    #: to a linear slider of the same range (0.3: ~3x finer near 0, ~2.4x
    #: coarser at the ends). Ranges are symmetric, so 0 sits mid-slider.
    _CURVE = {"arch": 0.3, "tilt": 0.3, "gamma": 0.3}
    _curve_tables: dict = {}

    @classmethod
    def _slider_max(cls, key: str) -> int:
        lo, hi, step = cls._RANGES[key]
        return int(round((hi - lo) / step))

    @classmethod
    def _value_of(cls, key: str, raw: int) -> float:
        """The value at slider position `raw`."""
        lo, hi, step = cls._RANGES[key]
        a = cls._CURVE.get(key)
        if a is None:
            return lo + raw * step
        t = 2.0 * raw / cls._slider_max(key) - 1.0
        return hi * (a * t + (1.0 - a) * t ** 3)

    @classmethod
    def _raw_of(cls, key: str, value: float) -> int:
        """The slider position nearest `value`, clamped to the range."""
        lo, _hi, step = cls._RANGES[key]
        n = cls._slider_max(key)
        if key not in cls._CURVE:
            return max(0, min(n, int(round((float(value) - lo) / step))))
        import numpy as np
        table = cls._curve_tables.get(key)
        if table is None:
            table = np.array([cls._value_of(key, r) for r in range(n + 1)])
            cls._curve_tables[key] = table
        i = int(np.clip(np.searchsorted(table, float(value)), 1, n))
        return i if abs(table[i] - value) < abs(table[i - 1] - value) else i - 1

    def _dead_zone(self, key: str, other: Optional[float]):
        """The live interval of `key` given the other of arch/tilt, or None
        when all of its range is live. α = arch + tilt and β = tilt − arch
        are clipped at ±`CURL_CLIP` by the solver, so past |arch| + |tilt| =
        0.5 the slider moves and the page does not."""
        from aglaia.processors.sheet_models import CURL_CLIP
        if key not in ("arch", "tilt") or other is None:
            return None
        lo, hi, _ = self._RANGES[key]
        room = max(0.0, CURL_CLIP - abs(float(other)))
        if room >= max(-lo, hi):
            return None
        return (-room, room)

    def _sync_dead_zones(self) -> None:
        """Shade each curl slider's dead zone, and flag a value inside it."""
        vals = {k: (self._value_of(k, self._sliders[k].value())
                    if self._sliders[k].isEnabled() else None)
                for k in ("arch", "tilt")}
        for key, other in (("arch", "tilt"), ("tilt", "arch")):
            sl = self._sliders[key]
            live = self._dead_zone(key, vals[other])
            sl.set_live_range(None if live is None else
                              (self._raw_of(key, live[0]),
                               self._raw_of(key, live[1])))
            dead = (live is not None and vals[key] is not None
                    and not live[0] <= vals[key] <= live[1])
            lbl = self._slider_labels[key]
            lbl.setStyleSheet(
                f"color: {COLOR_WARNING if dead else COLOR_FONT_PRIMARY}; "
                "font-size: 11px;")
            lbl.setToolTip(self.tr(
                "Past the solver's slope limit (|arch| + |tilt| ≤ 0.5): this "
                "part of the slider changes nothing.") if dead else "")

    def _soft_clip(self) -> bool:
        """Whether the selected row's fit bounds its slopes smoothly (#259)."""
        rp = self._row_meta(self.strip.currentRow()).get("replay_params")
        return bool((rp or {}).get("soft_clip"))

    # The sliders speak in the sheet's EFFECTIVE slopes. With the soft clip a
    # curl holds the raw α, β, which run to any size once a slope nears the
    # bound (−273 for an effective −0.5): shown as they are, the sliders start
    # from nonsense and the first touch throws the page.
    @staticmethod
    def _to_curl(arch: float, tilt: float, gamma: float,
                 soft: bool = False) -> dict:
        from aglaia.processors.sheet_models import raw_curl_slopes
        a, b = tilt + arch, tilt - arch
        if soft:
            a, b = raw_curl_slopes(a, b)
        return {"alpha": a, "beta": b, "gamma": gamma}

    @staticmethod
    def _from_curl(curl: dict, soft: bool = False) -> dict:
        from aglaia.processors.sheet_models import curl_slopes
        a = float(curl.get("alpha", 0.0) or 0.0)
        b = float(curl.get("beta", 0.0) or 0.0)
        if soft:
            a, b = curl_slopes(a, b, soft_clip=True)
        return {"arch": (a - b) / 2.0, "tilt": (a + b) / 2.0,
                "gamma": float(curl.get("gamma", 0.0) or 0.0)}

    def _build_editor(self) -> QWidget:
        """Per-stage manual controls, plus the run mode.

        A stack rather than a growing column: only one stage is selected, and
        showing three sets of dead sliders would suggest they all apply."""
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(2, 4, 2, 2)
        v.setSpacing(4)

        self._editor_stack = QStackedWidget()
        #: Controls by override FIELD, not by processor: a stage shows the
        #: page of the first field its class declares `EDITABLE`. "" is the
        #: blank page, "_shapes" the generic hint for any polygon field.
        self._field_pages: dict[str, int] = {}

        blank = QLabel(self.tr("This step has no manual parameters."))
        blank.setStyleSheet(f"color: {COLOR_FONT_MUTED}; font-size: 11px;")
        blank.setWordWrap(True)
        blank.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._field_pages[""] = self._editor_stack.addWidget(blank)

        shapes = QLabel(self.tr("Drag the handles on the image to correct "
                                "what this step found."))
        shapes.setStyleSheet(f"color: {COLOR_FONT_MUTED}; font-size: 11px;")
        shapes.setWordWrap(True)
        shapes.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._field_pages["_shapes"] = self._editor_stack.addWidget(shapes)

        self._sliders: dict[str, QSlider] = {}
        self._slider_labels: dict[str, QLabel] = {}

        skew_page, _ = self._slider_page([("skew_deg", self.tr("Angle"))],
                                         self.tr("Drag the handle on the "
                                                 "image, or use the slider."))
        self._field_pages["skew_deg"] = self._editor_stack.addWidget(skew_page)

        roi_page = QWidget()
        rv = QVBoxLayout(roi_page)
        rv.setContentsMargins(0, 0, 0, 0)
        hint = QLabel(self.tr("Drag a vertex to reshape the page ROI. "
                              "Double-click an edge to add one."))
        hint.setStyleSheet(f"color: {COLOR_FONT_MUTED}; font-size: 11px;")
        hint.setWordWrap(True)
        rv.addWidget(hint)
        self._field_pages["roi"] = self._editor_stack.addWidget(roi_page)

        quad_page = QWidget()
        qv = QVBoxLayout(quad_page)
        qv.setContentsMargins(0, 0, 0, 0)
        qhint = QLabel(self.tr("Drag a corner of the column quad. Four "
                               "corners, no more — a keystone is a "
                               "projective map from exactly four points."))
        qhint.setStyleSheet(f"color: {COLOR_FONT_MUTED}; font-size: 11px;")
        qhint.setWordWrap(True)
        qv.addWidget(qhint)
        self._field_pages["quad"] = self._editor_stack.addWidget(quad_page)

        curl_page, curl_layout = self._slider_page(
            [("arch", self.tr("Arch")), ("tilt", self.tr("Tilt")),
             ("gamma", self.tr("Spine γ"))],
            self.tr("Arch bends the page, tilt slides the bend. "
                    "The magenta grid and the output on the right show the "
                    "real result: the pose is re-fitted live around the "
                    "curl, as the rerun does."))
        # What the live preview is doing (#273): preparing, the result's
        # size, or why it is off (the page then falls back to the sheet-only
        # grid, drawn with the last fit's pose).
        self._live_note = QLabel("")
        self._live_note.setStyleSheet(
            f"color: {COLOR_FONT_MUTED}; font-size: 11px;")
        self._live_note.setWordWrap(True)
        curl_layout.addWidget(self._live_note)
        # "Find a better fit" (#274): the automatic fit can sit in a basin
        # far worse than a point the sliders reach, which nobody finds by
        # hand. A search over the sliders' own space, shown as outputs to
        # pick from — a human picks, the cost cannot see a stretched page.
        find_row = QVBoxLayout()
        find_row.setContentsMargins(0, 6, 0, 0)
        find_row.setSpacing(2)
        self.find_btn = QPushButton(self.tr("Find a better fit"))
        self.find_btn.setToolTip(self.tr(
            "Try a grid of curls, re-fitting the pose around each, and show "
            "the best few results. Click one to use it."))
        self.find_btn.clicked.connect(self._find_candidates)
        find_row.addWidget(self.find_btn)
        self._find_note = QLabel("")
        self._find_note.setStyleSheet(
            f"color: {COLOR_FONT_MUTED}; font-size: 11px;")
        self._find_note.setWordWrap(True)
        find_row.addWidget(self._find_note)
        curl_layout.addLayout(find_row)
        self._gallery = QWidget()
        self._gallery_grid = QGridLayout(self._gallery)
        self._gallery_grid.setContentsMargins(0, 0, 0, 0)
        self._gallery.setVisible(False)
        curl_layout.addWidget(self._gallery)
        # Which edge is bound (#272). γ is a lift AT the binding, so a page
        # whose binding side nothing upstream resolved — every single-page
        # capture — has nowhere to put it: the slider moved and the output
        # never did. The γ slider is disabled there with the reason, and this
        # sets the side for the page.
        bind_row = QHBoxLayout()
        bind_row.setContentsMargins(0, 0, 0, 0)
        bind_name = QLabel(self.tr("Binding"))
        bind_name.setFixedWidth(64)
        bind_name.setStyleSheet(f"color: {COLOR_FONT_MUTED}; font-size: 11px;")
        bind_row.addWidget(bind_name)
        self.binding_combo = QComboBox()
        self.binding_combo.addItem(self.tr("auto"), None)
        self.binding_combo.addItem(self.tr("left edge"), "left")
        self.binding_combo.addItem(self.tr("right edge"), "right")
        self.binding_combo.setToolTip(self.tr(
            "The page edge at the book's spine. auto takes it from the page "
            "layout of a two-page spread; a single page has none, and the "
            "spine γ needs one."))
        self.binding_combo.currentIndexChanged.connect(self._on_binding_changed)
        bind_row.addWidget(self.binding_combo)
        self._binding_note = QLabel("")
        self._binding_note.setStyleSheet(
            f"color: {COLOR_FONT_MUTED}; font-size: 11px;")
        bind_row.addWidget(self._binding_note, 1)
        curl_layout.addLayout(bind_row)
        # Traced evidence (#279, #280): a text line or a vertical edge the
        # fit should use, drawn by hand.
        trace_row = QVBoxLayout()
        trace_row.setContentsMargins(0, 6, 0, 6)
        trace_row.setSpacing(4)
        self._trace_btns: dict[str, QPushButton] = {}
        for kind, label, tip in (
                ("text", self.tr("Trace a text line"), self.tr(
                    "Drag along a line of text on the source — one the "
                    "detector missed, or one that comes out bent. The fit "
                    "then uses it, weighted above a detected line.")),
                ("vertical", self.tr("Trace an edge"), self.tr(
                    "Drag along a straight vertical edge of the page — a "
                    "text margin, a column rule, the paper's edge. The lines "
                    "ending on it are held to one vertical line of the page: "
                    "the only control that corrects a leaning margin "
                    "(pitch, shear)."))):
            b = QPushButton(label)
            b.setCheckable(True)
            b.setToolTip(tip)
            b.toggled.connect(lambda on, k=kind: self._on_trace_toggled(k, on))
            trace_row.addWidget(b)
            self._trace_btns[kind] = b
        curl_layout.addLayout(trace_row)
        # "Force dewarp" belongs beside the sliders: a user forcing the fit
        # usually then sets the curl by hand (M9 #101).
        self.force_chk = QCheckBox(self.tr("Force dewarp"))
        self.force_chk.setToolTip(self.tr(
            "Fit and remap this page whatever the guards say. They are right "
            "by default and sometimes wrong — a sparse page whose few spans "
            "are good, a wide fit read as runaway. The result may be worse; "
            "the node records that you asked for it."))
        self.force_chk.toggled.connect(self._on_force_toggled)
        curl_layout.addWidget(self.force_chk)
        # The residual mesh (#276/#277): what the sheet leaves bent, fitted
        # away. Ticked = applied; the automatic gate decides until the user
        # does. Pins: drag a bent line on the output onto where it belongs.
        res_row = QHBoxLayout()
        res_row.setContentsMargins(0, 0, 0, 0)
        self.residual_chk = QCheckBox(self.tr("Straighten remaining bends"))
        self.residual_chk.setToolTip(self.tr(
            "A smooth vertical correction after the fit, for what the sheet "
            "cannot follow (a lifted corner, the curl at the gutter tip). "
            "Automatic: applied only where it also straightens lines it was "
            "not fitted to. Drag a point of a bent line on the output onto "
            "where it belongs to pin it."))
        self.residual_chk.toggled.connect(self._on_residual_toggled)
        curl_layout.addWidget(self.residual_chk)
        self.clear_pins_btn = QPushButton(self.tr("Clear pins"))
        self.clear_pins_btn.clicked.connect(self._clear_pins)
        res_row.addWidget(self.clear_pins_btn)
        self._residual_note = QLabel("")
        self._residual_note.setStyleSheet(
            f"color: {COLOR_FONT_MUTED}; font-size: 11px;")
        res_row.addWidget(self._residual_note, 1)
        curl_layout.addLayout(res_row)
        self._field_pages["curl"] = self._editor_stack.addWidget(curl_page)
        # Scrolls when the panel is short; the run controls stay in view.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        host = QWidget()
        host_v = QVBoxLayout(host)
        host_v.setContentsMargins(0, 0, 6, 0)
        host_v.addWidget(self._editor_stack)
        host_v.addStretch(1)
        scroll.setWidget(host)
        v.addWidget(scroll, 1)

        self._manual_note = QLabel("")
        self._manual_note.setStyleSheet(
            f"color: {COLOR_WARNING}; font-size: 11px;")
        self._manual_note.setWordWrap(True)
        v.addWidget(self._manual_note)
        run = QHBoxLayout()
        run.setContentsMargins(0, 0, 0, 0)
        self.auto_chk = QCheckBox(self.tr("Auto-process"))
        self.auto_chk.setChecked(self._auto_process_session
                                 if self._auto_process_session is not None
                                 else self._AUTO_PROCESS_DEFAULT)
        self.auto_chk.setToolTip(self.tr(
            "Rerun this page as soon as a parameter changes. Turn it off to "
            "make several edits and run once."))
        self.auto_chk.toggled.connect(self._on_auto_toggled)
        v.addWidget(self.auto_chk)
        self.reprocess_btn = QPushButton(self.tr("Reprocess"))
        self.reprocess_btn.clicked.connect(lambda: self._reprocess(force=True))
        run.addWidget(self.reprocess_btn)
        self._clear_btn = QPushButton(self.tr("Clear override"))
        self._clear_btn.clicked.connect(self._clear_override)
        run.addWidget(self._clear_btn)
        v.addLayout(run)
        self._sync_run_controls()
        return box

    def _slider_page(self, fields, hint_text: str):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(2)
        hint = QLabel(hint_text)
        hint.setStyleSheet(f"color: {COLOR_FONT_MUTED}; font-size: 11px;")
        hint.setWordWrap(True)
        v.addWidget(hint)
        for key, label in fields:
            # Name and value ABOVE the slider: in a side panel the slider
            # needs the whole width to stay precise.
            row = QHBoxLayout()
            row.setContentsMargins(0, 6, 0, 0)
            name = QLabel(label)
            name.setStyleSheet(f"color: {COLOR_FONT_MUTED}; font-size: 11px;")
            row.addWidget(name)
            row.addStretch(1)
            sl = _CurlSlider(Qt.Orientation.Horizontal)
            sl.setMinimum(0)
            sl.setMaximum(self._slider_max(key))
            # Two signals, two jobs. `valueChanged` only moves the LIVE
            # preview: writing and rerunning per step made the background
            # image change under the grid on every pixel of the drag, which
            # is unusable — you cannot compare a preview against a picture
            # that is itself moving. The commit happens once, on release.
            sl.valueChanged.connect(
                lambda raw, k=key: self._on_slider(k, raw))
            sl.sliderReleased.connect(self._commit_slider)
            val = QLabel("—")
            val.setStyleSheet(f"color: {COLOR_FONT_PRIMARY}; font-size: 11px;")
            row.addWidget(val)
            self._sliders[key] = sl
            self._slider_labels[key] = val
            v.addLayout(row)
            v.addWidget(sl)
        return page, v

    def _load(self):
        conn = open_db(self.db_path)
        try:
            chain = _walk_chain(conn, self.leaf_node_id)
            images: list[dict] = []
            keys: list[tuple] = []
            steps: list[int | None] = []
            nodes: list[tuple] = []
            for node in chain:
                if node.get("processor_name") is None:
                    continue
                rendered = _render_one(conn, node)
                title = stored_step_title(node.get("step_name") or "") \
                    or block_name(node.get("processor_name"))
                for im in rendered:
                    # "<stored name> | <what the pane shows>"
                    _, bar, pane = str(im.get("label") or "").partition(" | ")
                    if bar:
                        im["label"] = f"{title} | {pane}"
                images.extend(rendered)
                # (node id, its parent, its step name): what the live curl
                # preview rebuilds the step from (#273).
                nodes.extend([(node.get("id"), node.get("parent_id"),
                               node.get("step_name"))] * len(rendered))
                # `branch_path` is the node's `branch_label` (or "" for the
                # pre-split trunk) — the same rule `step_overrides` uses.
                keys.extend([(node.get("scan_id"),
                              str(node.get("branch_label") or ""),
                              node.get("processor_name") or "")] * len(rendered))
                sidx = node.get("step_idx")
                steps.extend([None if sidx is None else int(sidx)] * len(rendered))
            self._row_keys = keys
            self._row_steps = steps
            self._row_nodes = nodes
            self._row_edits = [im.get("edits") for im in images]
        finally:
            conn.close()

        prev_trait: str | None = None
        run = 0
        for i, im in enumerate(images):
            label = im.get("label") or self.tr("step {n}").format(n=i)
            meta = im.get("meta") or {}
            processor = im.get("processor") or ""
            # Memory: a full-res RGBA QPixmap is ~45 MB per step; a dozen
            # steps held that way costs 500+ MB. Keep only the COMPRESSED
            # PNG bytes per row and decode lazily on selection — the
            # thumbnail decode below is transient.
            url = im.get("url", "")
            raw: Optional[bytes] = None
            if url.startswith("data:image/"):
                try:
                    raw = base64.b64decode(url.split(",", 1)[1])
                except Exception:
                    raw = None
            base_pix = None
            if raw is not None:
                img = QImage.fromData(raw)
                if not img.isNull():
                    base_pix = QPixmap.fromImage(img)
            thumb = (base_pix.scaledToWidth(
                self.THUMB_BOX * 2, Qt.TransformationMode.SmoothTransformation)
                if base_pix is not None else None)
            del base_pix  # full-res copy not retained
            # `run` counts consecutive rows of one trait, so adjacent warps
            # (DPIfixer → SkewFinder) stay distinguishable inside their band.
            trait = _trait_of(processor)
            run = run + 1 if (trait == prev_trait and i > 0) else 0
            prev_trait = trait
            row_w = self._build_strip_row(label, thumb, trait, run)
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, raw)
            item.setData(Qt.ItemDataRole.UserRole + 1, meta)
            item.setData(Qt.ItemDataRole.UserRole + 2, processor)
            # Height only: the row follows the strip's width.
            item.setSizeHint(QSize(0, row_w.sizeHint().height()))
            self.strip.addItem(item)
            self.strip.setItemWidget(item, row_w)
            self._row_widgets.append(row_w)

        if images:
            self.strip.setCurrentRow(len(images) - 1)

    #: Thumb box in the strip. Small on purpose: a ten-step chain at the old
    #: 200-px portrait thumb needed ~3700 px of strip, so the whole view was a
    #: scroll with no landmarks. At this size the default
    #: chain fits a normal window without scrolling at all (M9 #98).
    THUMB_BOX = 56

    def _build_strip_row(self, label: str, pix: Optional[QPixmap],
                         trait: str | None, run: int) -> QWidget:
        """Per-step row: thumbnail left, step label right, on a background
        that identifies the KIND of step (see `_band_for`)."""
        w = QWidget()
        w.setObjectName("debugRow")
        h = QHBoxLayout(w)
        h.setContentsMargins(6, 4, 6, 4)
        h.setSpacing(8)
        thumb_lbl = QLabel()
        thumb_lbl.setFixedSize(self.THUMB_BOX, self.THUMB_BOX)
        if pix is not None:
            thumb_lbl.setPixmap(pix.scaled(
                self.THUMB_BOX, self.THUMB_BOX,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))
        thumb_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        h.addWidget(thumb_lbl)
        title = QLabel(label)
        title.setStyleSheet(
            f"color: {COLOR_FONT_PRIMARY}; font-weight: bold; font-size: 11px;")
        title.setWordWrap(True)
        h.addWidget(title, 1)
        # The band lives on the row container so it stays visible under the
        # (transparent) child labels.
        w.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        bg = _band_for(trait, run)
        self._row_zebra.append(bg)
        w.setStyleSheet(
            f"QWidget#debugRow {{ background-color: {bg}; "
            f"border: 2px solid transparent; border-radius: 4px; }}"
        )
        return w

    def _on_row_changed(self, row: int):
        if row < 0 or row >= self.strip.count():
            return
        # Repaint row borders: selected row gets primary frame, others
        # transparent (preserves zebra fill). Must rewrite full QSS each
        # call because setStyleSheet replaces, not merges.
        for i, rw in enumerate(self._row_widgets):
            bg = self._row_zebra[i] if i < len(self._row_zebra) else COLOR_BG_ZEBRA_EVEN
            border = COLOR_PRIMARY if i == row else "transparent"
            rw.setStyleSheet(
                f"QWidget#debugRow {{ background-color: {bg}; "
                f"border: 2px solid {border}; border-radius: 4px; }}"
            )
        item = self.strip.item(row)
        meta_d = item.data(Qt.ItemDataRole.UserRole + 1)
        meta_d = meta_d if isinstance(meta_d, dict) else {}
        # Overlays are the point of this view, so the per-processor composite
        # wins as soon as it exists. The bare image + the light Qt overlay is
        # what is shown while the background render is still running.
        pix = None
        if (0 <= row < len(self._overlay_bytes)
                and self._overlay_bytes[row]):
            pix = self._decode(self._overlay_bytes[row])
        if pix is None:
            raw = item.data(Qt.ItemDataRole.UserRole)
            pix = self._decode(raw)
            if pix is not None and meta_d:
                processor = item.data(Qt.ItemDataRole.UserRole + 2) or ""
                pix = _draw_overlay(pix, processor, meta_d)
        if isinstance(pix, QPixmap):
            self.canvas.set_image(pix)
        self._configure_editor(row)
        meta = item.data(Qt.ItemDataRole.UserRole + 1)
        if isinstance(meta, dict) and meta:
            self.meta_view.setPlainText(
                json.dumps(meta, indent=2, ensure_ascii=False, default=str)
            )
        else:
            self.meta_view.setPlainText("")

    @staticmethod
    def _decode(raw) -> Optional[QPixmap]:
        if not raw:
            return None
        img = QImage.fromData(bytes(raw))
        if img.isNull():
            return None
        return QPixmap.fromImage(img)

    def _adopt_stale_overlays(self, stale_bytes: list, stale_geom: list,
                              stale_procs: list) -> None:
        """Re-hang the previous render's composites on the new rows.

        Only where the row still belongs to the SAME processor: a rerun that
        changed the chain's shape (a step disabled, a branch split differently)
        would otherwise pair a row with another step's picture, which is worse
        than the bare image. Those rows keep the old fallback until the fresh
        render lands and replaces the lot."""
        n = self.strip.count()
        if not stale_bytes or n == 0:
            return
        procs = [k[2] for k in self._row_keys]
        keep = [(i < len(stale_procs) and i < len(procs)
                 and stale_procs[i] == procs[i]) for i in range(n)]
        self._overlay_bytes = [
            stale_bytes[i] if (keep[i] and i < len(stale_bytes)) else None
            for i in range(n)]
        self._overlay_geom = [
            stale_geom[i] if (keep[i] and i < len(stale_geom)) else {}
            for i in range(n)]

    def _on_overlay_ready(self, images: list) -> None:
        """Background renderer finished. Keep only the COMPRESSED bytes
        per row (decode happens lazily on selection) and enable the
        toggle. Order must match the bare strip (renderer skips the same
        root node and walks the chain in identical order)."""
        blobs: list[Optional[bytes]] = []
        for im in images:
            url = im.get("url", "")
            raw = None
            if url.startswith("data:image/"):
                try:
                    raw = base64.b64decode(url.split(",", 1)[1])
                except Exception:
                    raw = None
            blobs.append(raw)
        geoms = [(im.get("geom") or {}) for im in images]
        # Pad/truncate to match the bare strip count.
        target = self.strip.count()
        while len(blobs) < target:
            blobs.append(None)
        while len(geoms) < target:
            geoms.append({})
        self._overlay_bytes = blobs[:target]
        self._overlay_geom = geoms[:target]
        self._overlay_note.setText("")
        # Redraw the selected row now that the overlay exists.
        self._on_row_changed(self.strip.currentRow())

    def _on_overlay_failed(self, err: str) -> None:
        self._overlay_note.setText(
            self.tr("Overlay render failed: {err}").format(err=err))
        self._overlay_note.setStyleSheet(
            f"color: {COLOR_ERROR}; font-size: 11px;")

    # ── refresh after a rerun ─────────────────────────────────────
    def scan_key(self) -> Optional[tuple]:
        """``(scan_id, branch_path)`` this viewer is showing, from its LEAF
        row — the deepest node of the chain, whose branch is the page."""
        for key in reversed(self._row_keys):
            if key[0] is not None:
                return (int(key[0]), key[1])
        return None

    def reload_for(self, scan_id: int, branch_path: str,
                   node_id: Optional[int] = None) -> bool:
        """Rebuild the view after that page-branch was reprocessed.

        A rerun WIPES the branch's subtree and writes fresh nodes, so this
        viewer's `leaf_node_id` is a dead row: without this the tab keeps
        showing the pre-edit chain and the editor looks broken (M9 #97).
        Returns whether it applied.
        """
        key = self.scan_key()
        if key is None or key[0] != int(scan_id):
            return False
        mine, theirs = str(key[1] or ""), str(branch_path or "")
        if mine and theirs and mine != theirs:
            # Another branch of the same scan — normally not ours. Unless our
            # own branch is GONE, in which case this rerun is what removed it
            # and the events for it will never come (#121). Re-target instead
            # of sitting on `_set_busy(True)` forever.
            if self._resolve_leaf(int(scan_id), mine) is not None:
                return False
            node_id = None          # the caller's leaf belongs to `theirs`
        leaf = node_id or self._resolve_leaf(int(scan_id), mine)
        if leaf is None:
            # The branch this tab was showing no longer exists — the layout
            # set was edited and its layout deleted, or the page count
            # changed under it (#118). Re-target the scan's first surviving
            # branch rather than returning: bailing here left `_set_busy(True)`
            # standing, so the editor sat disabled on "Reprocessing…" for the
            # rest of the session over a page that had finished (#121).
            leaf = self._resolve_leaf(int(scan_id), "")
            if leaf is None:
                self._set_busy(False)
                self._overlay_note.setText(
                    self.tr("That page no longer exists — close this tab."))
                return False
        self.leaf_node_id = int(leaf)
        row = self.strip.currentRow()
        self._rebuild(keep_row=row)
        self._set_busy(False)
        return True

    def _resolve_leaf(self, scan_id: int, branch_path: str) -> Optional[int]:
        """Deepest node of that branch — the chain's new terminal."""
        try:
            with db_session(self.db_path) as conn:
                sql = ("SELECT id FROM nodes WHERE scan_id = ? "
                       + ("AND branch_label = ? " if branch_path else "")
                       + "ORDER BY step_idx DESC, id DESC LIMIT 1")
                args = ((scan_id, branch_path) if branch_path else (scan_id,))
                row = conn.execute(sql, args).fetchone()
                return int(row["id"]) if row else None
        except Exception:
            return None

    def _rebuild(self, *, keep_row: int = -1) -> None:
        """Re-read the chain and restart the overlay render, in place."""
        job = getattr(self, "_overlay_job", None)
        if job is not None and job.isRunning():
            # Its `done` would otherwise land on the NEW strip with the OLD
            # chain's images and mis-pair every row with its geometry.
            try:
                job.done.disconnect()
                job.failed.disconnect()
            except Exception:
                pass
        # Carry the last composites over the rebuild. The re-render is a
        # background job, and with no overlay `_on_row_changed` falls back to
        # the bare stage image + the light Qt overlay — so a slider commit
        # replaced the dewarp's source | output picture with a single frame
        # and a red sheet contour, for the whole rerun, exactly while the
        # user was comparing the live grid preview against it (#106). The
        # previous composite is still a truthful picture of the same page.
        stale_bytes = list(self._overlay_bytes)
        stale_geom = list(self._overlay_geom)
        stale_procs = [k[2] for k in self._row_keys]
        # One repaint, not three. `_load` seeds the selection on the LAST row
        # and the restore moves it back; unblocked, the user sees the view
        # jump to the end of the chain and back on every rerun.
        self.strip.blockSignals(True)
        try:
            self.strip.clear()
            self._row_widgets.clear()
            self._row_zebra.clear()
            self._overlay_bytes = []
            self._overlay_geom = []
            self._load()
            self._adopt_stale_overlays(stale_bytes, stale_geom, stale_procs)
            if 0 <= keep_row < self.strip.count():
                self.strip.setCurrentRow(keep_row)
        finally:
            self.strip.blockSignals(False)
        self._overlay_note.setText(self.tr("Rendering overlays…"))
        self._on_row_changed(self.strip.currentRow())
        self._overlay_job = _OverlayJob(self.db_path, self.leaf_node_id, self)
        self._overlay_job.done.connect(self._on_overlay_ready)
        self._overlay_job.failed.connect(self._on_overlay_failed)
        self._overlay_job.start()

    # ── manual tuning (M9 #97) ────────────────────────────────────
    def _mark_pending(self, scan_id: int, branch_path: str,
                      row: int | None = None) -> None:
        """Record an edit waiting for a rerun.

        Edits pile up until the rerun (auto-process off), so the rerun must
        start at the EARLIEST edited step of the branch: keep the minimum
        `step_idx` over the pending edits (#211). An edit with no known step,
        or one on another branch, resumes from the split point."""
        steps = getattr(self, "_row_steps", None) or []
        step = (steps[row]
                if row is not None and 0 <= row < len(steps) else None)
        prev = getattr(self, "_pending_edit", None) or {}
        if prev and (prev.get("scan_id"), prev.get("branch_path")) != (
                int(scan_id), str(branch_path)):
            step = None
        elif prev:
            old = prev.get("step_idx")
            step = None if old is None or step is None else min(old, step)
        self._pending_edit = {"scan_id": int(scan_id),
                              "branch_path": str(branch_path), "step_idx": step}

    def _row_key(self, row: int):
        """``(scan_id, branch_path, processor)`` for a strip row, or None."""
        if 0 <= row < len(self._row_keys):
            key = self._row_keys[row]
            if key[0] is not None:
                return key
        return None

    def _trunk_stored(self, row: int) -> dict:
        """The SCAN-level payload (`branch_path == ""`), where the layout set
        lives — it decides how many branches there are, so it belongs to none
        of them."""
        key = self._row_key(row)
        if key is None:
            return {}
        try:
            with db_session(self.db_path) as conn:
                return ManualOverrideRepo(conn).get(int(key[0]), "")
        except Exception:
            return {}

    def _store_layouts(self, row: int, polys, frame_wh) -> None:
        """Write the layout set and rerun the WHOLE scan.

        Not the branch: changing the set changes which branches exist, so
        resuming from the split point would rerun children that are about to
        be renumbered — or deleted."""
        key = self._row_key(row)
        if key is None:
            return
        fields = {"layouts": [[[float(x), float(y)] for x, y in poly]
                              for poly in polys]}
        if frame_wh:
            fields["layouts_frame_wh"] = [int(frame_wh[0]), int(frame_wh[1])]
        try:
            with db_session(self.db_path) as conn:
                ManualOverrideRepo(conn).set(int(key[0]), "", fields)
                conn.commit()
        except Exception:
            return
        self._manual_note.setText(
            self.tr("manual: {fields}").format(fields="layouts"))
        self._pending_edit = {"scan_id": int(key[0]), "branch_path": ""}
        self._sync_run_controls()
        self._reprocess_if_auto()

    def _on_layout_action(self, action: str, index) -> None:
        """Add or delete a layout from the badges on the canvas."""
        row = self.strip.currentRow()
        polys = self.canvas.layouts()
        geom = (self._overlay_geom[row]
                if 0 <= row < len(self._overlay_geom) else {}) or {}
        frame = geom.get("frame_wh")
        if action == "delete":
            if index is None or not (0 <= int(index) < len(polys)):
                return
            if len(polys) <= 1:
                return                  # never leave the page with no layout
            polys.pop(int(index))
        elif action == "add":
            polys.append(self._new_layout_poly(polys, frame))
        else:
            return
        self.canvas.set_layouts(
            polys, labels=[chr(ord("A") + i) for i in range(len(polys))],
            origin=geom.get("origin") or (0, 0), frame_wh=frame,
            scale=float(geom.get("scale", 1.0) or 1.0))
        self._store_layouts(row, polys, frame)

    @staticmethod
    def _new_layout_poly(existing, frame_wh):
        """A rectangle to start from, placed where it can be seen and grabbed.

        Offset from the ones already there so a second Add doesn't hide under
        the first, and kept well inside the frame so every vertex is on
        screen."""
        w, h = (int(frame_wh[0]), int(frame_wh[1])) if frame_wh else (1000, 1000)
        step = len(existing) * int(min(w, h) * 0.05)
        x1 = min(int(w * 0.15) + step, int(w * 0.6))
        y1 = min(int(h * 0.15) + step, int(h * 0.6))
        x2 = min(x1 + int(w * 0.3), w - 1)
        y2 = min(y1 + int(h * 0.3), h - 1)
        return [[float(x1), float(y1)], [float(x2), float(y1)],
                [float(x2), float(y2)], [float(x1), float(y2)]]

    def _edits(self, row: int):
        """The fields this row edits, or None for all its step declares."""
        rows = getattr(self, "_row_edits", None) or []
        return rows[row] if 0 <= row < len(rows) else None

    def _row_editable(self, row: int) -> dict:
        key = self._row_key(row)
        return _editable(key[2] if key else "", self._edits(row))

    def _edit_mode(self, row: int):
        """The camera frame a curl or a trace made on this row belongs to
        (`PageDewarper.EDIT_MODE`)."""
        return ("joint" if self._row_meta(row).get("rectify_mode") == "joint"
                else None)

    def _stored(self, row: int) -> dict:
        """The page's stored edits, without the curl and traces made in the
        other camera frame: a rerun drops them on this row too."""
        out = dict(self._stored_all(row))
        if "curl" not in self._row_editable(row):
            return out
        mode = self._edit_mode(row)
        if (out.get("curl") or {}).get("mode") != mode:
            out.pop("curl", None)
        if out.get("lines"):
            out["lines"] = [ln for ln in out["lines"] if ln.get("mode") == mode]
            if not out["lines"]:
                del out["lines"]
        return out

    def _stored_all(self, row: int) -> dict:
        key = self._row_key(row)
        if key is None:
            return {}
        try:
            with db_session(self.db_path) as conn:
                return ManualOverrideRepo(conn).get(int(key[0]), key[1])
        except Exception:
            return {}

    def _configure_editor(self, row: int) -> None:
        """Point the handle layer and the sliders at this row's stage.

        Everything here comes from the stage's CLASS — its `EDITABLE` fields
        and the geometry its `render_debug` put under those names — so a
        plugin stage gets handles and "Clear override" like a built-in."""
        key = self._row_key(row)
        processor = key[2] if key else ""
        geom = (self._overlay_geom[row]
                if 0 <= row < len(self._overlay_geom) else {}) or {}
        stored = self._stored(row)
        editable = self._row_editable(row)
        plan = _editor_plan(processor, geom, self._edits(row))
        field, kind = plan["field"], plan["kind"]
        page = next((self._field_pages[f] for f in editable
                     if f in self._field_pages), None)
        if page is None:
            page = self._field_pages["_shapes" if field else ""]
        self._show_editor_page(page)
        self._current_geom = geom
        self._poly_kind = kind

        origin = geom.get("origin") or (0, 0)
        frame = geom.get("frame_wh")
        scale = float(geom.get("scale", 1.0) or 1.0)
        skew = stored.get("skew_deg")
        if skew is None:
            skew = geom.get("skew_deg")
        if kind is MetaKind.POLYGONS and field == _TRUNK_FIELD:
            # The whole layout SET, in PARENT coordinates (#118). Stored on
            # the trunk, because it decides how many branches exist.
            trunk = self._trunk_stored(row)
            polys = trunk.get(field) or geom.get(field)
            if (trunk.get(field)
                    and trunk.get(f"{field}_frame_wh") and frame
                    and list(trunk[f"{field}_frame_wh"]) != list(frame)):
                # Drawn on another frame — the processor drops it too, so
                # show what the detector actually produced.
                polys = geom.get(field)
            self.canvas.set_layouts(
                polys, labels=geom.get("layout_labels") or [],
                origin=origin, frame_wh=frame, scale=scale)
            self._poly_field = field
            self._sync_editor_tail(row, stored, skew, geom)
            return
        if kind is MetaKind.POLYGONS:
            # A set of regions on this page (`erase`, or a plugin's own field):
            # the same editor as the layout set — several polygons in one
            # frame, a trash badge each, an add badge — because it is the same
            # gesture. Only the row whose pane OFFERS the set takes this path:
            # `_stored` is the whole branch's payload, and gating on it made
            # every stage of the branch edit erase polygons on its own frame.
            #
            # A stored [] is not "nothing stored": it is the user having
            # deleted every region, and it must win over what the processor
            # found or a set removed by hand comes back on the next run.
            polys = (stored.get(field) if stored.get(field) is not None
                     else geom.get(field)) or []
            if (stored.get(field) is not None
                    and stored.get(f"{field}_frame_wh") and frame
                    and list(stored[f"{field}_frame_wh"]) != list(frame)):
                polys = geom.get(field) or []
            self.canvas.set_layouts(
                polys, labels=geom.get(f"{field}_labels") or [],
                origin=origin, frame_wh=frame, scale=scale)
            self._poly_field = field
            self._sync_editor_tail(row, stored, skew, geom)
            return
        poly = (stored.get(field) or geom.get(field)) if field else None
        self.canvas.set_editable(
            polygon=poly,
            rotation_deg=skew if plan["rotation"] else None,
            origin=origin, frame_wh=frame, scale=scale,
            allow_insert=plan["insert"])
        self._poly_field = field or "roi"
        self._sync_editor_tail(row, stored, skew, geom)

    def _sync_editor_tail(self, row: int, stored: dict, skew, geom: dict) -> None:
        """Everything below the handle layer: preview, force box, sliders,
        the hand-edited note. Shared by the single-shape path and the layout
        set, which differ only in what they hand the canvas."""
        # A preview — and an uncommitted drag — belong to the row they were
        # made on.
        self.canvas.set_preview(None)
        self.canvas.set_preview_image(None)
        self._live_timer.stop()
        self._live_pending = None
        self._live_fit_rp = None
        self._want_candidates = False
        self._set_gallery([])
        self.find_btn.setEnabled(self._solve_job is None
                                 or not isinstance(self._solve_job,
                                                   _CurlCandidatesJob))
        self._find_note.setText("")
        self._slider_timer.stop()
        self._pending_slider = {}
        self._pending_canvas = {}
        self.force_chk.blockSignals(True)
        self.force_chk.setChecked(bool(stored.get("force")))
        self.force_chk.blockSignals(False)

        curl = stored.get("curl") or (geom.get("curl") or {})
        values = {"skew_deg": skew}
        values.update(self._from_curl(curl, self._soft_clip()) if curl
                      else {"arch": None, "tilt": None, "gamma": None})
        for k, sl in self._sliders.items():
            v = values.get(k)
            sl.blockSignals(True)
            sl.setEnabled(v is not None)
            sl.setValue(0 if v is None else self._raw_of(k, float(v)))
            sl.blockSignals(False)
            self._slider_labels[k].setText(
                "—" if v is None else self._fmt(k, float(v)))
        self._sync_binding(row, stored)
        self._sync_residual(row, stored, geom)
        self._sync_traces(row, stored)
        self._sync_spine_handles()
        self._sync_dead_zones()
        self._sync_arch_tooltip(row)
        self._ensure_tuner(row)
        mine = self._stage_stored(row)
        self._manual_note.setText(
            self.tr("manual: {fields}").format(fields=", ".join(mine))
            if mine else "")
        self._sync_run_controls()

    def _row_meta(self, row: int) -> dict:
        item = self.strip.item(row) if row >= 0 else None
        meta = item.data(Qt.ItemDataRole.UserRole + 1) if item else None
        return meta if isinstance(meta, dict) else {}

    def _sync_binding(self, row: int, stored: dict) -> None:
        """The binding selector and whether γ can act on this page (#272)."""
        side = stored.get("binding_side")
        self._binding_override = side
        self.binding_combo.blockSignals(True)
        self.binding_combo.setCurrentIndex(
            max(0, self.binding_combo.findData(side)))
        self.binding_combo.blockSignals(False)
        meta = self._row_meta(row)
        axis = self._spine_axis_of(meta, side)
        if side:
            self._binding_note.setText("")
        elif axis is not None:
            self._binding_note.setText(
                self.tr("found: left edge") if axis["x0"] == 0.0
                else self.tr("found: right edge"))
        else:
            self._binding_note.setText(self.tr("not found"))
        sl = self._sliders["gamma"]
        has_fit = bool((meta.get("replay_params") or {}).get("params"))
        # A spine placed with the handle (#278) says where the binding is.
        placed = self._spine_axis_of(meta, side, stored.get("curl"))
        if has_fit and placed is None:
            sl.setEnabled(False)
            self._slider_labels["gamma"].setText("—")
            sl.setToolTip(self.tr(
                "The spine γ lifts the sheet at the binding, and this page's "
                "binding side is unknown (a single page). Set Binding below "
                "to use it."))
        else:
            # γ is known exactly when the curl is: arch says which.
            on = self._sliders["arch"].isEnabled()
            sl.setEnabled(on)
            sl.setToolTip("")
            if on:
                self._slider_labels["gamma"].setText(
                    self._fmt("gamma", self._value_of("gamma", sl.value())))

    # ── residual mesh: toggle + pins (#277) ───────────────────────
    def _sync_residual(self, row: int, stored: dict, geom: dict) -> None:
        """The toggle, the note and the pin area for this row. Ticked when
        the user turned the mesh on, or — no override — when the automatic
        gate applied it (`dewarp_residual`)."""
        meta = self._row_meta(row)
        rp = meta.get("replay_params") or {}
        able = (bool(rp.get("params"))
                and "residual" in self._row_editable(row))
        mine = stored.get("residual") if able else None
        mine = mine if isinstance(mine, dict) else {}
        rec = meta.get("dewarp_residual") or {}
        on = (bool(mine["on"]) if mine.get("on") is not None
              else bool(rec.get("applied")))
        self.residual_chk.blockSignals(True)
        self.residual_chk.setEnabled(able)
        self.residual_chk.setChecked(on and able)
        self.residual_chk.blockSignals(False)
        pins = mine.get("pins") or []
        self.clear_pins_btn.setEnabled(bool(pins))
        if not able:
            note = ""
        elif mine.get("on") is None:
            ho = rec.get("heldout_mm")
            note = (self.tr("auto: {b:.2f} → {a:.2f} mm").format(
                b=ho[0], a=ho[1]) if ho else self.tr("auto"))
        else:
            note = self.tr("{n} pin(s)").format(n=len(pins)) if pins else ""
        self._residual_note.setText(note)
        rect = (geom or {}).get("output_rect")
        # Pins are drawn where they were dropped: at their target row.
        self.canvas.set_pin_area(
            rect if able and rect else None,
            [[p[0], p[2]] for p in pins])

    def _stored_residual(self) -> dict:
        cur = self._stored(self.strip.currentRow()).get("residual")
        return dict(cur) if isinstance(cur, dict) else {}

    def _on_residual_toggled(self, on: bool) -> None:
        self._store({"residual": {**self._stored_residual(), "on": bool(on)}})

    def _clear_pins(self) -> None:
        cur = self._stored_residual()
        cur.pop("pins", None)
        cur.pop("out_wh", None)
        self._store({"residual": cur or None})

    def _on_pin_dragged(self, u: float, v_from: float, v_to: float) -> None:
        """A drag on the output: the content under (u, v_from) belongs on
        row v_to. Stored in the frame of the mesh-free output, which the
        mesh does not resize — so a pin survives the refit it causes."""
        from aglaia.processors.residual_mesh import mesh_free_row, output_axes
        row = self.strip.currentRow()
        rp = self._row_meta(row).get("replay_params") or {}
        if not rp.get("params"):
            return
        try:
            page_x, page_y = output_axes(rp)
            base = mesh_free_row(rp, u, v_from)
        except Exception:  # noqa: BLE001 — a stamp the helper cannot read
            return
        cur = self._stored_residual()
        out_wh = [len(page_x), len(page_y)]
        pins = (list(cur.get("pins") or [])
                if list(cur.get("out_wh") or []) == out_wh else [])
        pins.append([round(float(u), 1), round(base, 2),
                     round(float(v_to), 2)])
        self._store({"residual": {**cur, "on": True, "pins": pins,
                                  "out_wh": out_wh}})
        self._sync_residual(row, self._stored(row), self._current_geom or {})

    def _on_binding_changed(self, _index: int) -> None:
        side = self.binding_combo.currentData()
        self._store({"binding_side": side or None})
        row = self.strip.currentRow()
        self._sync_binding(row, self._stored(row))

    @staticmethod
    def _fmt(key: str, value: float) -> str:
        # No "% mid-page rise" beside arch any more: z(0.5) = arch/4 is the
        # rise at model x = 0.5, which is mid-page only on a page one model
        # unit wide — 26 % of the width on the widest pages (#281).
        if key == "skew_deg":
            return f"{value:+.2f}°"
        return f"{value:+.3f}"

    def _sync_arch_tooltip(self, row: int) -> None:
        """Say where arch actually acts on THIS page: the cubic's fixed
        points are model x = 0 and 1, the page is `model_dims[0]` wide."""
        dims = (self._row_meta(row).get("replay_params") or {}).get("model_dims")
        sl = self._sliders["arch"]
        if not dims or not float(dims[0]) > 0:
            sl.setToolTip(self.tr("Bends the sheet; tilt slides the bend."))
            return
        node = min(100.0, 100.0 / float(dims[0]))
        sl.setToolTip(self.tr(
            "Bends the sheet between its two fixed points: the left edge and "
            "{node:.0f} % of the page width. Its rise at {mid:.0f} % of the "
            "width is arch/4 (in page heights); past {node:.0f} % the shape "
            "is continued, not fitted. Tilt slides the bend.").format(
                node=node, mid=node / 2.0))

    def _on_slider(self, key: str, raw: int) -> None:
        value = self._value_of(key, raw)
        self._slider_labels[key].setText(self._fmt(key, value))
        if key == "skew_deg":
            self.canvas.set_rotation_deg(value)
            self._pending_slider = {"skew_deg": float(value)}
        else:
            row = self.strip.currentRow()
            base = (self._stored(row).get("curl")
                    or (self._current_geom.get("curl") or {}))
            soft = self._soft_clip()
            derived = self._from_curl(base, soft)
            derived[key] = float(value)
            curl = self._to_curl(derived["arch"], derived["tilt"],
                                 derived["gamma"], soft)
            self._keep_curl_extras(base, curl)
            if self._live_coming():
                # The real result is on its way: the old-pose grid would only
                # flash a wrong answer first (#273).
                self._live_pending = curl
                self._live_timer.start(self.LIVE_PREVIEW_MS)
            else:
                self._preview_curl(curl)
            self._pending_slider = {"curl": curl}
            self._sync_dead_zones()
        sl = self._sliders.get(key)
        if sl is not None and sl.isSliderDown():
            return          # committed on release, see `_commit_slider`
        # Keyboard / wheel: no release to wait for, so settle briefly instead
        # of writing on every arrow key.
        self._slider_timer.start(self.SLIDER_COMMIT_MS)

    #: How long a non-drag slider change (arrow key, wheel) settles before it
    #: is written and rerun. Long enough to absorb a held arrow key, short
    #: enough not to feel stuck.
    SLIDER_COMMIT_MS = 350

    @staticmethod
    def _keep_curl_extras(base: dict, curl: dict) -> dict:
        """Carry what the sliders do not set from `base` into `curl`: which
        cubic (#259) and the spine handle's `x0` / `s` (#278)."""
        for k in ("cubic_w", "x0", "s", "mode"):
            if base.get(k) is not None:
                curl[k] = base[k]
        return curl

    def _commit_slider(self) -> None:
        """Write what the slider is showing, and rerun if asked to."""
        self._slider_timer.stop()
        fields, self._pending_slider = self._pending_slider, {}
        if fields:
            self._store(fields)

    # ── live curl preview (#273) ──────────────────────────────────
    #: Debounce of the live solve. A drag emits a value per pixel; at most one
    #: solve runs and only the latest position waits, so this only trims the
    #: work of a fast drag — the preview still follows within a solve.
    LIVE_PREVIEW_MS = 40
    #: Longer side of the live output, px: enough to see a bent line.
    LIVE_MAX_SIDE = 900

    def _live_key(self, row: int):
        """What a tuner is built from: the dewarp's input node, its step and
        the page's overrides other than the curl (`force` and `binding_side`
        change the problem). The dewarp node itself is NOT in it: a curl
        commit reruns the step and leaves its input — and the tuner — as is."""
        if "curl" not in self._row_editable(row):
            return None
        nodes = getattr(self, "_row_nodes", None) or []
        if not 0 <= row < len(nodes):
            return None
        nid, parent, step = nodes[row]
        meta = self._row_meta(row)
        if nid is None or parent is None or not (
                meta.get("replay_params") or {}).get("params"):
            return None
        rest = {k: v for k, v in self._stored(row).items() if k != "curl"}
        return (int(parent), str(step or ""),
                json.dumps(rest, sort_keys=True, default=str), int(nid),
                meta.get("rectify_mode"))

    def _ensure_tuner(self, row: int) -> None:
        key = self._live_key(row)
        if key is None:
            self._tuner, self._tuner_key, self._tuner_failed = None, None, None
            self._live_note.setText("")
            return
        if self._tuner_key is not None and (
                key[:3] + key[4:] == self._tuner_key[:3] + self._tuner_key[4:]):
            return                      # built, building, or known to fail
        self._tuner, self._tuner_key, self._tuner_failed = None, key, None
        options = None
        if self._step_options_cb is not None:
            try:
                options = self._step_options_cb(key[1])
            except Exception:
                options = None
        overrides = json.loads(key[2])
        prep = _hold(_CurlPrepJob(self.db_path, key[3], options, overrides,
                                  key))
        prep.done.connect(self._on_tuner_ready)
        prep.failed.connect(self._on_tuner_failed)
        self._prep_job = prep
        self._live_note.setText(self.tr("Preparing the live preview…"))
        prep.start()

    def _live_coming(self) -> bool:
        """A tuner exists or is being built for the selected page."""
        return self._tuner_key is not None and self._tuner_failed is None

    def _on_tuner_ready(self, key, tuner) -> None:
        if key != self._tuner_key:
            return
        self._tuner = tuner
        self._live_note.setText("")
        if self._live_pending is not None:
            self._submit_live()

    def _on_tuner_failed(self, key, reason: str) -> None:
        if key != self._tuner_key:
            return
        self._tuner_failed = reason
        self._live_note.setText(self.tr(
            "Live preview unavailable ({reason}); the grid shows the sheet "
            "with the last fit's pose.").format(reason=reason))
        if self._live_pending is not None:
            self._preview_curl(self._live_pending)
            self._live_pending = None

    def _submit_live(self) -> None:
        if (self._tuner is None or self._live_pending is None
                or self._solve_job is not None):
            return          # the ready / done handlers pick the pending up
        curl, self._live_pending = self._live_pending, None
        job = _hold(_CurlSolveJob(self._tuner, curl, self._tuner_key,
                                  self.LIVE_MAX_SIDE))
        job.done.connect(self._on_live_done)
        job.failed.connect(self._on_live_failed)
        self._solve_job = job
        job.start()

    def _on_live_done(self, key, payload: dict) -> None:
        self._solve_job = None
        if getattr(self, "_want_candidates", False) and key == self._tuner_key:
            self._start_candidates()
        if key == self._tuner_key:
            lattice = payload["lattice"]
            lines = [[(float(x), float(y)) for x, y in r] for r in lattice]
            lines += [[(float(x), float(y)) for x, y in c]
                      for c in lattice.transpose(1, 0, 2)]
            self.canvas.set_preview(lines)
            rect = (self._current_geom or {}).get("output_rect")
            if rect:
                self.canvas.set_preview_image(
                    _gray_or_rgb_qimage(payload["image"]), rect)
            fit = payload["fit"]
            self._live_fit_rp = fit.replay_params
            self._sync_spine_handles(fit.replay_params, fit.curl)
            note = self.tr("live result: {w} × {h} px").format(
                w=fit.out_wh[0], h=fit.out_wh[1])
            if fit.oob_fail:
                note += " · " + self.tr(
                    "out of bounds: the rerun will fall back unless Force "
                    "dewarp is on")
            self._live_note.setText(note)
        if self._live_pending is not None:
            self._submit_live()

    def _on_live_failed(self, key, reason: str) -> None:
        self._solve_job = None
        if getattr(self, "_want_candidates", False) and key == self._tuner_key:
            self._start_candidates()
        if key == self._tuner_key:
            self._live_note.setText(self.tr("Live preview failed: {reason}")
                                    .format(reason=reason))
        if self._live_pending is not None:
            self._submit_live()

    # ── "Find a better fit" (#274) ────────────────────────────────
    #: Longer side of a candidate thumbnail, px.
    CANDIDATE_THUMB = 240

    def _find_candidates(self) -> None:
        if self._tuner is None:
            self._find_note.setText(
                self._tuner_failed and self.tr("No live fit on this page.")
                or self.tr("Preparing — try again in a moment."))
            return
        self._set_gallery([])
        self.find_btn.setEnabled(False)
        self._find_note.setText(self.tr("Searching…"))
        if self._solve_job is not None:
            self._want_candidates = True      # after the live solve in flight
            return
        self._start_candidates()

    def _start_candidates(self) -> None:
        self._want_candidates = False
        job = _hold(_CurlCandidatesJob(self._tuner, self._tuner_key,
                                       self.CANDIDATE_THUMB))
        job.progress.connect(self._on_candidates_progress)
        job.done.connect(self._on_candidates_done)
        job.failed.connect(self._on_candidates_failed)
        self._solve_job = job
        job.start()

    def _on_candidates_progress(self, key, done: int, total: int) -> None:
        if key == self._tuner_key:
            self._find_note.setText(self.tr("Searching… {done}/{total}")
                                    .format(done=done, total=total))

    def _on_candidates_done(self, key, items: list) -> None:
        self._solve_job = None
        self.find_btn.setEnabled(True)
        if key == self._tuner_key:
            self._set_gallery(items)
            row = self.strip.currentRow()
            cur = self._row_meta(row).get("dewarp_cost")
            better = [it for it in items
                      if cur and it["fit"].cost < 0.9 * float(cur)]
            self._find_note.setText(
                "" if not items else
                self.tr("Click a result to use it.") if better else
                self.tr("Nothing clearly better than the current fit."))
            if not items:
                self._find_note.setText(self.tr("No usable fit found."))
        if self._live_pending is not None:
            self._submit_live()

    def _on_candidates_failed(self, key, reason: str) -> None:
        self._solve_job = None
        self.find_btn.setEnabled(True)
        if key == self._tuner_key:
            self._find_note.setText(self.tr("Search failed: {reason}")
                                    .format(reason=reason))
        if self._live_pending is not None:
            self._submit_live()

    def _set_gallery(self, items: list) -> None:
        """One button per candidate: its output, and its cost against the
        current fit's (the row's `dewarp_cost`)."""
        while self._gallery_grid.count():
            w = self._gallery_grid.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        cur = self._row_meta(self.strip.currentRow()).get("dewarp_cost") \
            if items else None
        for i, it in enumerate(items):
            fit = it["fit"]
            pix = QPixmap.fromImage(_gray_or_rgb_qimage(it["image"]))
            b = QToolButton()
            b.setIcon(QIcon(pix))
            b.setIconSize(QSize(pix.width(), pix.height()).scaled(
                QSize(120, 160), Qt.AspectRatioMode.KeepAspectRatio))
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            d = self._from_curl(fit.curl, self._soft_clip())
            b.setText(self.tr("cost ×{r:.2f}").format(r=fit.cost / float(cur))
                      if cur else self.tr("fit {n}").format(n=i + 1))
            b.setToolTip(self.tr(
                "arch {arch:+.3f} · tilt {tilt:+.3f} · γ {gamma:+.3f}").format(
                    **d))
            b.clicked.connect(lambda _=False, c=dict(fit.curl):
                              self._use_candidate(c))
            self._gallery_grid.addWidget(b, i // 2, i % 2)
        self._gallery.setVisible(bool(items))

    def _use_candidate(self, curl: dict) -> None:
        """Set the sliders to a candidate, show it live, and store it — as a
        plain `manual_overrides.curl`, so nothing new is stored."""
        soft = self._soft_clip()
        values = self._from_curl(curl, soft)
        for k in ("arch", "tilt", "gamma"):
            sl = self._sliders[k]
            sl.blockSignals(True)
            sl.setValue(self._raw_of(k, values[k]))
            sl.blockSignals(False)
            self._slider_labels[k].setText(self._fmt(k, values[k]))
        self._sync_dead_zones()
        curl = self._to_curl(values["arch"], values["tilt"], values["gamma"],
                             soft)
        self._live_pending = curl
        self._submit_live()
        self._store({"curl": curl})

    def _preview_curl(self, curl: dict) -> None:
        """Draw the sheet the curl sliders describe, without reprocessing.

        The grid comes from the SAME builder the remap uses
        (`debug_renderers.dewarp_grid_lattice`), with the row's stamp and the
        edited curl substituted — so what the user sees is the surface, not an
        approximation of it. The POSE is the last fit's: a rerun re-optimises
        it around the frozen shape, so the final page shifts a little. That is
        stated in the hint above the sliders."""
        row = self.strip.currentRow()
        item = self.strip.item(row)
        meta = item.data(Qt.ItemDataRole.UserRole + 1) if item else None
        rp = dict((meta or {}).get("replay_params") or {})
        if not rp.get("params"):
            return
        params = list(rp["params"])
        if len(params) < 8:
            return
        params[6] = float(curl.get("alpha", 0.0) or 0.0)
        params[7] = float(curl.get("beta", 0.0) or 0.0)
        rp["params"] = params
        gamma = float(curl.get("gamma", 0.0) or 0.0)
        axis = (self._spine_axis_of(meta or {},
                                    getattr(self, "_binding_override", None),
                                    curl)
                if gamma else None)
        rp["spine"] = (dict(axis, gamma=gamma) if axis is not None else None)
        try:
            from aglaia.storage.debug_renderers import dewarp_grid_lattice
            lattice = dewarp_grid_lattice(rp, 18, 28)
        except Exception:
            return
        lines = [[(float(x), float(y)) for x, y in row_pts]
                 for row_pts in lattice]
        lines += [[(float(x), float(y)) for x, y in col_pts]
                  for col_pts in lattice.transpose(1, 0, 2)]
        self.canvas.set_preview(lines)

    @classmethod
    def _spine_axis_of(cls, meta: dict, side: Optional[str] = None,
                       curl: Optional[dict] = None) -> Optional[dict]:
        """`_node_spine_axis`, with the spine handle's `x0` / `s` of `curl`
        (#278) applied as `PageDewarper._spine_axis` applies them: units of
        the model page width, clamped alike; a placed `x0` needs no binding
        side."""
        import numpy as np

        from aglaia.processors.PageDewarper import DewarpOption, PageDewarper
        axis = cls._node_spine_axis(meta, side)
        dims = (meta.get("replay_params") or {}).get("model_dims")
        if not isinstance(curl, dict) or not dims:
            return axis
        w_m = float(dims[0])
        x0 = PageDewarper._curl_frac(curl, "x0")
        s = PageDewarper._curl_frac(curl, "s")
        if x0 is not None:
            axis = {"s_x": (axis or {}).get(
                        "s_x", float(DewarpOption.spine_gamma_scale) * w_m),
                    "x0": float(np.clip(x0, *PageDewarper._SPINE_X0_RANGE))
                    * w_m}
        if s is not None and axis is not None:
            axis = dict(axis, s_x=float(np.clip(
                s, *PageDewarper._SPINE_S_RANGE)) * w_m)
        return axis

    @staticmethod
    def _node_spine_axis(meta: dict, side: Optional[str] = None) -> Optional[dict]:
        """`{s_x, x0}` of the spine term a γ applies to on this dewarp node,
        or None when the binding side is unresolved — the rerun then ignores
        γ as well (#272), so the preview must not show it either.

        The fitted spine, when the fit chose one. Otherwise the axis the step
        stamped (`dewarp_spine_axis`): the plain cubic winning left the stamp
        with `spine = None`, and the γ slider moved nothing (#271). A node
        older than that stamp derives it as `PageDewarper._spine_axis` does,
        from `page_side` and the default decay length. `side` is the binding
        side the user set for the page, which wins over all three."""
        from aglaia.processors.PageDewarper import DewarpOption
        rp = meta.get("replay_params") or {}
        dims = rp.get("model_dims")
        spine = rp.get("spine") or meta.get("dewarp_spine_axis")
        s_x = float(spine["s_x"]) if spine else None
        if side in ("left", "right"):
            # A binding side the user just set, not yet rerun: the node's own
            # axis may be absent (unresolved) or on the other edge.
            if not dims:
                return None
        elif spine:
            return {"s_x": float(spine["s_x"]), "x0": float(spine["x0"])}
        elif "dewarp_spine_axis" in meta:
            return None
        else:
            side = {"left": "right", "right": "left"}.get(
                str(meta.get("page_side") or "").lower())
            if side is None or not dims:
                return None
        w_m = float(dims[0])
        return {"s_x": float(s_x) if s_x is not None
                else float(DewarpOption.spine_gamma_scale) * w_m,
                "x0": w_m if side == "right" else 0.0}

    # ── traced evidence (#279) ────────────────────────────────────
    def _sync_traces(self, row: int, stored: dict) -> None:
        on = "lines" in self._row_editable(row)
        for b in self._trace_btns.values():
            b.blockSignals(True)
            b.setChecked(False)
            b.blockSignals(False)
            b.setEnabled(on)
        self.canvas.set_trace_mode(None)
        self.canvas.set_traces(stored.get("lines") if on else None)

    def _on_trace_toggled(self, kind: str, on: bool) -> None:
        for k, b in self._trace_btns.items():
            if k != kind and b.isChecked():
                b.blockSignals(True)
                b.setChecked(False)
                b.blockSignals(False)
        self.canvas.set_trace_mode(kind if on else None)

    def _on_traced(self, kind: str, pts) -> None:
        """A line drawn: add it to the page's `lines`, with the frame it was
        drawn on, and rerun as any edit does."""
        for b in self._trace_btns.values():
            b.blockSignals(True)
            b.setChecked(False)
            b.blockSignals(False)
        row = self.strip.currentRow()
        frame = (self._current_geom or {}).get("frame_wh")
        line = {"kind": kind,
                "pts": [[round(float(x), 1), round(float(y), 1)]
                        for x, y in pts]}
        if frame:
            line["frame_wh"] = [int(frame[0]), int(frame[1])]
        if self._edit_mode(row):
            line["mode"] = self._edit_mode(row)
        lines = list(self._stored(row).get("lines") or []) + [line]
        self._store_lines(row, lines)

    def _store_lines(self, row: int, lines: list) -> None:
        """Write the page's `lines`. A stored curl is re-solved live once the
        tuner has been rebuilt on the new evidence; an automatic fit shows
        the change on the rerun."""
        self.canvas.set_traces(lines)
        self._store({"lines": lines or None})
        curl = self._stored(row).get("curl")
        if curl and self._live_coming():
            self._live_pending = dict(curl)
            self._submit_live()

    def _on_trace_deleted(self, i: int) -> None:
        row = self.strip.currentRow()
        lines = list(self._stored(row).get("lines") or [])
        if 0 <= i < len(lines):
            del lines[i]
        self._store_lines(row, lines)

    # ── the spine handle (#278) ───────────────────────────────────
    def _current_curl(self) -> dict:
        """The curl being edited: an uncommitted drag's, else the stored one,
        else the fit's."""
        pending = (getattr(self, "_pending_slider", None) or {}).get("curl") \
            or (getattr(self, "_pending_canvas", None) or {}).get("curl")
        if pending:
            return dict(pending)
        row = self.strip.currentRow()
        return dict(self._stored(row).get("curl")
                    or ((getattr(self, "_current_geom", None) or {})
                        .get("curl") or {}))

    def _sync_spine_handles(self, rp: Optional[dict] = None,
                            curl: Optional[dict] = None) -> None:
        """Two line handles on the source (#278): the page line through the
        fold (`x0`) and the one a decay length `s` inside it. Drawn with `rp`
        (a live fit's stamp) or the row's own. None when γ has nowhere to go
        — the γ slider says why."""
        row = self.strip.currentRow()
        meta = self._row_meta(row)
        rp = rp or meta.get("replay_params") or {}
        if curl is None:
            curl = self._current_curl()
        axis = (self._spine_axis_of(meta, getattr(self, "_binding_override",
                                                  None), curl)
                if "curl" in self._row_editable(row)
                and rp.get("params") and rp.get("page_dims") else None)
        if axis is None:
            self._handle_rp = None
            self.canvas.set_handles(None)
            return
        import numpy as np

        from aglaia.storage.debug_renderers import dewarp_project_page
        w_m = float((meta.get("replay_params") or rp)["model_dims"][0])
        ph = float(rp["page_dims"][1])
        inward = 1.0 if axis["x0"] <= 0.5 * w_m else -1.0
        ys = np.linspace(0.0, ph, 24)
        handles = []
        for name, x in (("x0", axis["x0"]),
                        ("s", axis["x0"] + inward * axis["s_x"])):
            pts = dewarp_project_page(rp, np.column_stack(
                [np.full_like(ys, x), ys]))
            handles.append({"name": name, "line": pts.tolist(),
                            "knob": pts[len(ys) // 2].tolist()})
        self._handle_rp = dict(rp)
        self._handle_axis = dict(axis, w_m=w_m, inward=inward,
                                 y=float(ys[len(ys) // 2]))
        self.canvas.set_handles(handles)

    def _on_handle_dragged(self, name: str, pt) -> None:
        """A knob step: the cursor → model page-x on the handle's page row,
        → the curl's `x0` or `s`; the live result follows as for a slider."""
        rp, ax = getattr(self, "_handle_rp", None), getattr(
            self, "_handle_axis", None)
        if not rp or not ax:
            return
        import numpy as np

        from aglaia.storage.debug_renderers import dewarp_project_page
        w_m = ax["w_m"]
        xs = np.linspace(-0.3 * w_m, 1.3 * w_m, 801)
        pix = dewarp_project_page(rp, np.column_stack(
            [xs, np.full_like(xs, ax["y"])]))
        x = float(xs[int(np.argmin(np.hypot(pix[:, 0] - pt[0],
                                            pix[:, 1] - pt[1])))])
        curl = self._current_curl()
        if name == "x0":
            curl["x0"] = round(x / w_m, 4)
        else:
            curl["s"] = round(abs(x - ax["x0"]) / w_m, 4)
        for k in ("alpha", "beta", "gamma"):
            curl.setdefault(k, 0.0)
        self._pending_canvas = {"curl": curl}
        if self._live_coming():
            self._live_pending = curl
            self._live_timer.start(self.LIVE_PREVIEW_MS)
        else:
            self._preview_curl(curl)
        sl = self._sliders["gamma"]
        if not sl.isEnabled() and self._sliders["arch"].isEnabled():
            sl.setEnabled(True)         # a placed spine gives γ its binding
            sl.setToolTip("")

    def _on_canvas_edited(self, kind: str, value) -> None:
        """A drag STEP. Update what the panel shows, stash the value, and —
        while the mouse is still down — write nothing.

        This used to persist and rerun here. `edited` fires per mouse-move,
        so one drag across the canvas launched a chain rerun per move event;
        they piled up until memory ran out and the app died (#116). The
        commit is `_on_canvas_edit_finished`, exactly as the sliders beside
        it commit on `sliderReleased`."""
        if kind == "skew_deg":
            sl = self._sliders["skew_deg"]
            sl.blockSignals(True)
            sl.setEnabled(True)
            sl.setValue(self._raw_of("skew_deg", float(value)))
            sl.blockSignals(False)
            self._slider_labels["skew_deg"].setText(
                self._fmt("skew_deg", float(value)))
            self._pending_canvas = {"skew_deg": float(value)}
        elif kind == "layouts":
            # The canvas draws one multi-polygon editor; which SET it is
            # editing is the viewer's business, not the canvas's.
            self._pending_canvas = {
                getattr(self, "_poly_field", "layouts"): value}
        elif kind == "handle":
            self._on_handle_dragged(value["name"], value["pt"])
        elif kind == "roi":
            # The canvas knows a polygon, not which field it is: the layout
            # ROI and the keystone quad are the same shape.
            self._pending_canvas = {
                getattr(self, "_poly_field", "roi"): value}
        else:
            return
        if not self.canvas.is_editing():
            # No drag to wait for (a double-click insert): commit now.
            self._on_canvas_edit_finished()

    def _on_canvas_edit_finished(self) -> None:
        """The drag ended — persist once, and let auto-process rerun once."""
        fields, self._pending_canvas = self._pending_canvas, {}
        if not fields:
            return
        row = self.strip.currentRow()
        geom = (self._overlay_geom[row]
                if 0 <= row < len(self._overlay_geom) else {}) or {}
        field = getattr(self, "_poly_field", None)
        if getattr(self, "_poly_kind", None) is MetaKind.POLYGONS and field in fields:
            if field == _TRUNK_FIELD:
                self._store_layouts(row, fields[field], geom.get("frame_wh"))
            else:
                self._store_polys(row, field, fields[field], geom.get("frame_wh"))
            return
        self._store(fields)
        if "curl" in fields:            # a spine handle let go (#278)
            self._sync_spine_handles(getattr(self, "_live_fit_rp", None),
                                     fields["curl"])

    def _store_polys(self, row: int, field: str, polys, frame_wh) -> None:
        """Write a set of regions (`erase`, or a plugin's POLYGONS field) and
        rerun this BRANCH.

        Unlike the layout set, such a region does not decide how many
        branches exist — it is a property of the page it is drawn on — so the
        cheaper rerun is the correct one.

        An empty list is stored, not skipped. "The user deleted every region"
        and "the user has not touched this" are different states, and
        collapsing them brings a hand-deleted mask back on the next run."""
        key = self._row_key(row)
        if key is None:
            return
        fields = {field: [[[float(x), float(y)] for x, y in poly]
                          for poly in (polys or [])]}
        if frame_wh:
            fields[f"{field}_frame_wh"] = [int(frame_wh[0]), int(frame_wh[1])]
        try:
            with db_session(self.db_path) as conn:
                ManualOverrideRepo(conn).set(int(key[0]), key[1] or "", fields)
                conn.commit()
        except Exception:
            return
        self._manual_note.setText(
            self.tr("manual: {fields}").format(fields=field))
        self._mark_pending(int(key[0]), key[1] or "", row)
        self._reprocess_if_auto()

    def _store(self, fields: dict) -> None:
        """Persist an edit for the selected row, then rerun if asked to.

        Every spatial edit carries the frame it was made on — a polygon
        applied to a frame of another size would be silently shifted, and the
        consumer drops it rather than guessing (see `repo.validate_frame`)."""
        row = self.strip.currentRow()
        key = self._row_key(row)
        if key is None:
            return
        frame = (self._current_geom or {}).get("frame_wh")
        mode = self._edit_mode(row)
        if fields.get("curl"):
            curl = {k: v for k, v in fields["curl"].items() if k != "mode"}
            fields = dict(fields, curl={**curl, "mode": mode} if mode else curl)
        if "lines" in fields:
            # The traces of the other camera frame are not on screen: keep them.
            other = [ln for ln in self._stored_all(row).get("lines") or []
                     if ln.get("mode") != mode]
            fields = dict(fields, lines=(other + (fields["lines"] or [])) or None)
        spatial = [f for f, k in self._row_editable(row).items()
                   if k is MetaKind.POLYGON]
        if frame and any(f in fields for f in spatial):
            fields = dict(fields, frame_wh=list(frame))
        try:
            with db_session(self.db_path) as conn:
                ManualOverrideRepo(conn).set(int(key[0]), key[1], fields)
                conn.commit()
        except Exception:
            return
        mine = self._stage_stored(row)
        self._manual_note.setText(
            self.tr("manual: {fields}").format(fields=", ".join(mine))
            if mine else "")
        self._mark_pending(int(key[0]), key[1], row)
        self._sync_run_controls()
        # `force` / `binding_side` change the problem the tuner was built on.
        self._ensure_tuner(row)
        self._reprocess_if_auto()

    def _reprocess_if_auto(self) -> None:
        if self.auto_chk.isChecked():
            self._reprocess()

    #: What each stage owns in the payload comes from its class: `EDITABLE`
    #: plus each spatial field's frame (`_owned_fields`). The payload is per
    #: BRANCH — one row for the whole page — so "Clear override" under the
    #: dewarp sliders must drop the curl and leave a deskew correction alone.

    def _stage_stored(self, row: int) -> dict:
        """The part of the stored payload THIS stage owns.

        The layout set is the exception: it lives on the trunk, not on this
        branch, so it has to be read from there or "Clear override" would
        stay dark over a set the user had drawn."""
        key = self._row_key(row)
        geom = (self._overlay_geom[row]
                if 0 <= row < len(self._overlay_geom) else {}) or {}
        fields = _owned_fields(key[2] if key else "", geom, self._edits(row))
        stored = dict(self._stored(row))
        if _TRUNK_FIELD in fields and self._trunk_stored(row).get(_TRUNK_FIELD):
            stored[_TRUNK_FIELD] = True
        return {k: v for k, v in stored.items()
                if k in fields and k != "frame_wh"}

    def _clear_override(self) -> None:
        row = self.strip.currentRow()
        key = self._row_key(row)
        if key is None:
            return
        _g = (self._overlay_geom[row]
              if 0 <= row < len(self._overlay_geom) else {}) or {}
        fields = _owned_fields(key[2], _g, self._edits(row))
        if not fields:
            return
        # The layout set is scan-level; clearing it restores DETECTION, so it
        # reruns the whole scan rather than one branch.
        trunk = (_TRUNK_FIELD, f"{_TRUNK_FIELD}_frame_wh")
        had_layouts = bool(self._trunk_stored(row).get(_TRUNK_FIELD))
        try:
            with db_session(self.db_path) as conn:
                repo = ManualOverrideRepo(conn)
                repo.set(int(key[0]), key[1],
                         {f: None for f in fields if f not in trunk})
                if _TRUNK_FIELD in fields:
                    repo.set(int(key[0]), "", {f: None for f in trunk})
                conn.commit()
        except Exception:
            return
        self._mark_pending(int(key[0]), "" if had_layouts else key[1], row)
        self._configure_editor(row)
        self._reprocess_if_auto()

    def _on_force_toggled(self, on: bool) -> None:
        self._store({"force": True if on else None})

    def _on_auto_toggled(self, on: bool) -> None:
        # Session-wide, so opening another page keeps the mode.
        type(self)._auto_process_session = bool(on)
        self._sync_run_controls()

    def _sync_run_controls(self) -> None:
        if self._busy:
            return
        auto = self.auto_chk.isChecked()
        # Dimmed while auto-process is on: there is nothing for it to do.
        self.reprocess_btn.setEnabled(bool(self._pending_edit) and not auto)
        self._clear_btn.setEnabled(
            bool(self._stage_stored(self.strip.currentRow())))

    def _reprocess(self, *, force: bool = False) -> None:
        pending = self._pending_edit
        if not pending:
            return
        if self._reprocess_cb is None:
            self._overlay_note.setText(
                self.tr("Saved. Reprocess from the scans view."))
            return
        self._set_busy(True)
        try:
            self._reprocess_cb(pending["scan_id"], pending["branch_path"],
                               pending.get("step_idx"))
        except Exception as e:
            self._set_busy(False)
            self._overlay_note.setText(
                self.tr("Reprocess failed: {err}").format(err=e))
            return
        self._pending_edit = {}
        self._sync_run_controls()

    def _set_busy(self, on: bool) -> None:
        """Show the page is being reprocessed and freeze the controls.

        The rerun is a background worker, and its result arrives as a whole
        new chain (`reload_for`). Without this the sliders stay live over a
        view that is about to be replaced, so a second drag would race the
        rebuild and land on rows that no longer exist."""
        self._busy = bool(on)
        self._overlay_note.setText(
            self.tr("Reprocessing…") if on else "")
        self._editor_stack.setEnabled(not on)
        if on:
            self.reprocess_btn.setEnabled(False)
            self._clear_btn.setEnabled(False)
        else:
            self._sync_run_controls()


class DebugViewerDialog(QDialog):
    """Free-floating window wrapper around DebugViewerWidget. Kept for
    callers that still want a modeless dialog instead of a tab — the
    MainWindow now embeds DebugViewerWidget directly in its tab strip."""

    def __init__(self, db_path: str, leaf_node_id: int,
                 title_hint: str = "", parent=None):
        super().__init__(parent)
        hint = title_hint or self.tr("node {n}").format(n=leaf_node_id)
        self.setWindowTitle(self.tr("Inspect · {hint}").format(hint=hint))
        self.setModal(False)
        self.resize(1400, 900)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.viewer = DebugViewerWidget(db_path, leaf_node_id, title_hint, self)
        layout.addWidget(self.viewer)
