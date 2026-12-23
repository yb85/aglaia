# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The editable handle layer of the debug view (M9 #97).

`ZoomCanvas` shows a picture. The per-processor renderers burn their rich
diagnostics — span masks, baselines, the fitted grid — into that picture,
which is right for reading and useless for grabbing. `EditCanvas` adds a
VECTOR layer on top, fed by the `geom` those renderers now return beside the
raster (#96), and hands drags back as edited values.

Two shapes are enough for the three tunable stages:

* a **polygon** whose vertices drag — the layout ROI, and the keystone
  column quad (which refuses insertion: four points, no more);
* a **rotation handle** — a bar through the image centre whose free end
  drags, for the deskew angle.

Both are drawn in SOURCE-image coordinates and mapped through the canvas's own
fit rect, so they stay registered with the picture at any window size. The
dewarp's curl coefficients are sliders; its spine has two **line handles**
(#278) — a page line with a knob that drags sideways, one for where the fold
is and one for how wide it is — and its evidence can be **traced** (#279): in
trace mode a drag draws a polyline, handed back whole on release; each traced
line carries a trash badge.
"""
from __future__ import annotations

import math
from typing import Optional

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from aglaia.gui.ZoomCanvas import ZoomCanvas

#: Grab radius around a vertex, in view pixels. Generous: the vertices of a
#: text-tight hull sit close together, and a miss that pans the PiP instead of
#: moving the point reads as the handle being broken.
GRAB_PX = 12

_POLY_LINE = QColor(60, 220, 60)
_POLY_VERTEX = QColor(255, 255, 255)
_POLY_ACTIVE = QColor(255, 190, 60)
_ROT_LINE = QColor(255, 190, 60)
#: The spine handle (#278): the fold line and its width line.
_HANDLE_LINE = QColor(255, 220, 40)
#: Traced evidence (#279), by kind.
_TRACE_LINES = {"text": QColor(40, 170, 255), "vertical": QColor(255, 120, 30)}
#: The live dewarp preview. Deliberately NOT the renderer's green: that grid
#: is what was fitted, this one is what the sliders are asking for.
_PREVIEW_LINE = QColor(255, 90, 200)
#: Per-layout outline colours, cycled — they have to be told apart, and the
#: composite underneath already tints each crop from its own list.
_LAYOUT_LINES = (QColor(60, 220, 60), QColor(80, 190, 255),
                 QColor(255, 190, 60), QColor(240, 120, 220))
#: Pins of the residual mesh (#277), drawn on the output picture.
_PIN_LINE = QColor(255, 120, 40)
_BADGE_BG = QColor(20, 20, 24, 150)
_BADGE_FG = QColor(255, 255, 255, 230)
#: Radius of the barycentre trash badge and the top-right add badge, in view
#: pixels. Big enough to hit without magnifying, small enough not to cover
#: the text it sits on.
BADGE_R = 15


class EditCanvas(ZoomCanvas):
    """A `ZoomCanvas` that can also hand back an edited overlay.

    `edited` fires on every drag step, not only on release, so the handle
    follows the cursor. It is NOT a commit signal: persisting and rerunning
    per step meant hundreds of chain reruns stacked up inside one drag, which
    exhausted memory and killed the app (#116). `edit_finished` is the commit
    — emitted once on release, and immediately for an atomic edit like a
    double-click vertex insert.
    """

    #: ``(kind, value)`` — ``("roi", [[x, y], …])`` or ``("skew_deg", float)``.
    #: Fires on every drag STEP so the handle tracks the cursor.
    edited = Signal(str, object)
    #: The drag ended. This is the one to persist and rerun on: `edited`
    #: alone had the host writing SQLite and launching a chain rerun per
    #: mouse-move event, hundreds deep into a single drag, until memory ran
    #: out and the app died (#116).
    edit_finished = Signal()
    #: Layout SET changed by a badge press — ``("delete", index)`` or
    #: ``("add", None)``. Separate from `edited` because the host answers it
    #: by rewriting the whole set, not by moving a point (#118).
    layout_action = Signal(str, object)
    #: A drag on the dewarp OUTPUT picture (#277): (u, v_from, v_to) in
    #: output pixels — the point grabbed at row v_from belongs on row v_to.
    pin_dragged = Signal(float, float, float)
    #: A traced line (#279): ``(kind, [[x, y], …])`` in stage coords, once,
    #: on release. Trace mode ends with it.
    traced = Signal(str, object)
    #: The trash badge of traced line ``i`` was pressed.
    trace_deleted = Signal(int)

    #: Handles can sit just outside the picture (a spine line, a quad corner):
    #: they need somewhere to be seen and grabbed.
    FIT_MARGIN = 20

    def __init__(self, parent: Optional[QWidget] = None, **kw):
        super().__init__(parent, **kw)
        self._poly: Optional[list[list[float]]] = None
        self._rot_deg: Optional[float] = None
        # Where the stage frame sits inside the displayed composite (the
        # renderer's `geom["origin"]`): the label bar above it, the crop
        # offset of a child drawn on its parent.
        self._origin: tuple[float, float] = (0.0, 0.0)
        self._frame_wh: Optional[tuple[int, int]] = None
        # What the renderer shrank the composite by on its way to a data URL.
        # `origin` and the geometry are in FULL-resolution composite pixels;
        # the picture on screen is not. Miss this and the error grows with the
        # coordinate — the handles walk away down and right.
        self._scale: float = 1.0
        # A keystone is a projective map from FOUR points; a fifth would have
        # no meaning, so its polygon refuses insertion (M9 #100).
        self._allow_insert = True
        # Read-only polylines in stage coordinates, drawn through the same
        # mapping as the handles — the dewarp's live grid preview.
        self._preview: list = []
        # The live RESULT of a curl edit (#273): a low-resolution output laid
        # over the composite's output picture, `(QImage, [x, y, w, h])` in
        # full-resolution composite pixels — or None.
        self._preview_image = None
        self._drag_vertex: Optional[int] = None
        self._drag_rot = False
        # Line handles (#278): `{"name", "line": [[x, y], …], "knob": [x, y]}`
        # in stage coords. A knob drags; the host answers with new lines.
        self._handles: list = []
        self._drag_handle: Optional[int] = None
        # Traced lines (#279): `{"kind", "pts"}` in stage coords, drawn with a
        # trash badge each; `_trace_kind` set = the next drag draws one.
        self._traces: list = []
        self._trace_kind: Optional[str] = None
        self._stroke: Optional[list] = None
        # Layout-set mode (#118): several polygons at once, each with a
        # delete badge, plus one add badge. `_poly` stays the single-shape
        # path (the keystone quad, and PageDetector rows on a node with no
        # parent to draw on).
        self._layouts: list = []
        self._layout_labels: list = []
        self._drag_layout: Optional[int] = None
        # Drag-to-pin on the dewarp output (#277): the output picture's
        # rectangle in the composite ([x, y, w, h], full-resolution composite
        # px — its pixels ARE output pixels), the stored pins' targets
        # [[u, v], …] to draw, and the drag in progress (u, v_from, v_now).
        self._pin_rect: Optional[list] = None
        self._pins: list = []
        self._pin_drag: Optional[list] = None

    # ── public API ────────────────────────────────────────────────
    def set_editable(self, *, polygon=None, rotation_deg=None,
                     origin=(0, 0), frame_wh=None, scale=1.0,
                     allow_insert=True) -> None:
        """Install (or clear, with both ``None``) the editable overlay."""
        self._allow_insert = bool(allow_insert)
        self._origin = (float(origin[0]), float(origin[1]))
        self._scale = float(scale) or 1.0
        self._frame_wh = (tuple(int(v) for v in frame_wh)
                          if frame_wh else None)
        self._poly = ([[float(x), float(y)] for x, y in polygon]
                      if polygon else None)
        self._rot_deg = (float(rotation_deg) if rotation_deg is not None
                         else None)
        self._layouts = []
        self._layout_labels = []
        self._drag_layout = None
        self._drag_vertex = None
        self._drag_rot = False
        self._handles, self._drag_handle = [], None
        self.update()

    def polygon(self) -> Optional[list[list[float]]]:
        return None if self._poly is None else [list(p) for p in self._poly]

    def rotation_deg(self) -> Optional[float]:
        return self._rot_deg

    def set_rotation_deg(self, deg: float) -> None:
        """Move the handle without emitting — for a slider driving the same
        value, which would otherwise echo back and fight the user."""
        self._rot_deg = float(deg)
        self.update()

    def set_layouts(self, polygons, *, labels=None, origin=(0, 0),
                    frame_wh=None, scale=1.0) -> None:
        """Install the editable layout SET — several polygons in one frame.

        The single-polygon path clamps a dragged vertex into the frame it was
        given, and for a PageDetector row that frame was ONE child's crop: the
        orange box in the debug view. So a vertex could not be moved to where
        the page actually is, only to where the detector had already decided
        it was. Here the frame is the PARENT, every layout is reachable, and
        the set itself can grow and shrink (#118)."""
        self._origin = (float(origin[0]), float(origin[1]))
        self._scale = float(scale) or 1.0
        self._frame_wh = (tuple(int(v) for v in frame_wh)
                          if frame_wh else None)
        self._layouts = [[[float(x), float(y)] for x, y in poly]
                         for poly in (polygons or [])]
        self._layout_labels = [str(v) for v in (labels or [])]
        self._poly = None
        self._rot_deg = None
        self._drag_vertex = None
        self._drag_layout = None
        self._drag_rot = False
        self._handles, self._drag_handle = [], None
        self.update()

    def layouts(self) -> list:
        return [[list(pt) for pt in poly] for poly in self._layouts]

    def _add_badge_centre(self) -> Optional[QPointF]:
        """Top-right corner of the PICTURE, inset by a badge radius."""
        fit = self._fit_rect()
        if fit.isEmpty() or not self._layouts and self._frame_wh is None:
            return None
        return QPointF(fit.right() - BADGE_R - 6, fit.top() + BADGE_R + 6)

    @staticmethod
    def _barycentre(poly) -> tuple[float, float]:
        n = len(poly) or 1
        return (sum(p[0] for p in poly) / n, sum(p[1] for p in poly) / n)

    def _trash_badge_centre(self, i: int) -> Optional[QPointF]:
        if not (0 <= i < len(self._layouts)):
            return None
        cx, cy = self._barycentre(self._layouts[i])
        return self._to_view(cx, cy)

    def _nearest_vertex(self, pos, polys) -> Optional[tuple]:
        """`(polygon index, vertex index)` of the handle NEAREST the click.

        Nearest, not first-within-range. The old rule walked the polygons in
        order and took the first vertex inside the grab radius, which is only
        the right answer when handles are further apart than that radius. On a
        traced stamp outline they are not — a circle of twenty vertices at
        working zoom has neighbours well inside it — so a click reliably
        grabbed whichever came earlier in the list, appearing as a constant
        few-millimetre offset up and to the left.

        Euclidean, not `manhattanLength`, so the grab area is the circle the
        handle looks like rather than a diamond that is a third smaller on the
        diagonals.
        """
        target = QPointF(pos)
        limit = float(GRAB_PX * 2) ** 2
        best = None
        best_d = limit
        for li, poly in enumerate(polys or []):
            for i, (x, y) in enumerate(poly):
                d = self._to_view(x, y) - target
                d2 = d.x() * d.x() + d.y() * d.y()
                if d2 <= best_d:
                    best_d = d2
                    best = (li, i)
        return best

    def _badge_hit(self, pos) -> Optional[tuple]:
        """``("add", None)`` / ``("delete", i)`` under `pos`, else None."""
        target = QPointF(pos)
        add = self._add_badge_centre()
        if add is not None and (add - target).manhattanLength() <= BADGE_R * 2:
            return ("add", None)
        # A single layout keeps no trash badge: deleting the last one would
        # leave the page with nothing to process.
        if len(self._layouts) > 1:
            for i in range(len(self._layouts)):
                c = self._trash_badge_centre(i)
                if c is not None and (c - target).manhattanLength() <= BADGE_R * 2:
                    return ("delete", i)
        return None

    def set_handles(self, handles) -> None:
        """Install the line handles (stage coords), or clear with None.

        Each is a page line drawn as a polyline and a knob on it. Dragging a
        knob emits ``edited("handle", {"name", "pt": [x, y]})`` per step — the
        cursor in stage coords — and `edit_finished` on release; the host
        turns the point into its own value and redraws the lines. During a
        drag the knob follows the cursor along x."""
        if self._drag_handle is not None:
            return                  # never yank a handle out of a drag
        self._handles = [{"name": str(h["name"]),
                          "line": [[float(x), float(y)] for x, y in h["line"]],
                          "knob": [float(h["knob"][0]), float(h["knob"][1])]}
                         for h in (handles or [])]
        self.update()

    def handles(self) -> list:
        return [dict(h) for h in self._handles]

    def set_traces(self, traces) -> None:
        """Install the traced lines (stage coords) to draw, or clear."""
        self._traces = [{"kind": str(t.get("kind")),
                         "pts": [[float(x), float(y)] for x, y in t["pts"]]}
                        for t in (traces or [])]
        self.update()

    def set_trace_mode(self, kind: Optional[str]) -> None:
        """`kind` = the next drag traces a line of that kind; None = off."""
        self._trace_kind = kind or None
        self._stroke = None
        self.setCursor(Qt.CursorShape.CrossCursor if kind
                       else Qt.CursorShape.ArrowCursor)

    def _trace_badge_hit(self, pos) -> Optional[int]:
        target = QPointF(pos)
        for i, t in enumerate(self._traces):
            mid = t["pts"][len(t["pts"]) // 2]
            if (self._to_view(*mid) - target).manhattanLength() <= BADGE_R * 2:
                return i
        return None

    def set_preview(self, lines) -> None:
        """Install read-only polylines (stage coords), or clear with None.

        The dewarp's curl is three numbers on sliders, so the only way to
        know what a slider did was to reprocess and look. This draws
        the sheet the sliders describe, live, before anything is rerun."""
        self._preview = [list(pl) for pl in (lines or [])]
        self.update()

    def set_preview_image(self, image, rect=None) -> None:
        """Lay `image` (a QImage) over the composite rectangle `rect` =
        ``[x, y, w, h]`` (full-resolution composite pixels, like `origin`),
        or clear with None. Drawn aspect-fitted on the composite's
        background, so a result wider than the old one still reads whole."""
        self._preview_image = (None if image is None or rect is None
                               else (image, [float(v) for v in rect]))
        self.update()

    def set_pin_area(self, rect=None, pins=None) -> None:
        """Accept pin drags over the output picture `rect` = ``[x, y, w,
        h]`` (composite px), drawing `pins` = ``[[u, v], …]`` (output px) —
        or turn it off with None."""
        self._pin_rect = [float(v) for v in rect] if rect else None
        self._pins = [[float(u), float(v)] for u, v in (pins or [])]
        self._pin_drag = None
        self.update()

    def _view_to_output(self, pos) -> Optional[tuple[float, float]]:
        """A view position → output px, or None off the output picture (or
        while a live preview covers it: that picture is not the output)."""
        if (self._pin_rect is None or self._pix is None
                or self._preview_image is not None):
            return None
        fit = self._fit_rect()
        if fit.isEmpty():
            return None
        sc = self._scale or 1.0
        cx = (pos.x() - fit.x()) * self._pix.width() / fit.width() / sc
        cy = (pos.y() - fit.y()) * self._pix.height() / fit.height() / sc
        x, y, w, h = self._pin_rect
        if not (x <= cx < x + w and y <= cy < y + h):
            return None
        return cx - x, cy - y

    def _output_to_view(self, u: float, v: float) -> QPointF:
        x, y, _w, _h = self._pin_rect
        return self._composite_to_view(x + u, y + v)

    def _composite_to_view(self, x: float, y: float) -> QPointF:
        fit = self._fit_rect()
        return QPointF(fit.x() + x * self._scale * fit.width() / self._pix.width(),
                       fit.y() + y * self._scale * fit.height() / self._pix.height())

    def _paint_preview_image(self, p: QPainter) -> None:
        image, (x, y, w, h) = self._preview_image
        tl = self._composite_to_view(x, y)
        br = self._composite_to_view(x + w, y + h)
        box = QRectF(tl, br)
        p.fillRect(box, QColor(245, 245, 245))
        iw, ih = max(1, image.width()), max(1, image.height())
        k = min(box.width() / iw, box.height() / ih)
        p.drawImage(QRectF(box.x(), box.y(), iw * k, ih * k), image)
        p.setPen(QPen(_PREVIEW_LINE, 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(box)

    def is_editing(self) -> bool:
        return (self._drag_vertex is not None or self._drag_rot
                or self._pin_drag is not None
                or self._drag_handle is not None)

    def _frame(self) -> tuple[int, int]:
        """Size of the STAGE frame the geometry lives in. Falls back to the
        displayed pixmap when a renderer sent no `frame_wh`."""
        if self._frame_wh:
            return self._frame_wh
        if self._pix is not None:
            return self._pix.width(), self._pix.height()
        return (1, 1)

    # ── coordinate mapping ────────────────────────────────────────
    def _to_view(self, x: float, y: float) -> QPointF:
        fit = self._fit_rect()
        if self._pix is None or fit.isEmpty():
            return QPointF(0, 0)
        cx = (x + self._origin[0]) * self._scale
        cy = (y + self._origin[1]) * self._scale
        return QPointF(fit.x() + cx * fit.width() / self._pix.width(),
                       fit.y() + cy * fit.height() / self._pix.height())

    def _to_src(self, pos: QPoint) -> Optional[tuple[float, float]]:
        fit = self._fit_rect()
        if self._pix is None or fit.isEmpty():
            return None
        sc = self._scale or 1.0
        return ((pos.x() - fit.x()) * self._pix.width() / fit.width() / sc
                - self._origin[0],
                (pos.y() - fit.y()) * self._pix.height() / fit.height() / sc
                - self._origin[1])

    def _rot_end(self) -> Optional[QPointF]:
        """Free end of the rotation bar, in view coordinates.

        The bar runs through the image centre at the current angle, its arm
        two thirds of the half-width — long enough that a degree of rotation
        is a visible arc, short enough to stay inside a portrait page."""
        if self._pix is None or self._rot_deg is None:
            return None
        fw, fh = self._frame()
        cx, cy = fw / 2.0, fh / 2.0
        arm = fw / 3.0
        a = math.radians(self._rot_deg)
        return self._to_view(cx + arm * math.cos(a), cy + arm * math.sin(a))

    # ── events ────────────────────────────────────────────────────
    def mousePressEvent(self, ev: QMouseEvent) -> None:  # noqa: N802
        pos = ev.position().toPoint() if hasattr(ev, "position") else ev.pos()
        if ev.button() == Qt.MouseButton.LeftButton and self._pix is not None:
            hit = self._trace_badge_hit(pos) if self._traces else None
            if hit is not None:
                self.trace_deleted.emit(hit)
                return
            if self._trace_kind:
                src = self._to_src(pos)
                if src is not None:
                    self._stroke = [[float(src[0]), float(src[1])]]
                    return
            if self._layouts:
                hit = self._badge_hit(pos)
                if hit is not None:
                    # A badge press is the whole gesture — never also the
                    # start of a drag on whatever sits under it.
                    self.layout_action.emit(hit[0], hit[1])
                    return
                near = self._nearest_vertex(pos, self._layouts)
                if near is not None:
                    self._drag_layout, self._drag_vertex = near
                    self.update()
                    return
            end = self._rot_end()
            if end is not None and (end - QPointF(pos)).manhattanLength() <= GRAB_PX * 2:
                self._drag_rot = True
                return
            if self._handles:
                near = self._nearest_vertex(
                    pos, [[h["knob"] for h in self._handles]])
                if near is not None:
                    self._drag_handle = near[1]
                    self.update()
                    return
            if self._poly:
                near = self._nearest_vertex(pos, [self._poly])
                if near is not None:
                    _, self._drag_vertex = near
                    self.update()
                    return
            out = self._view_to_output(pos)
            if out is not None:
                self._pin_drag = [out[0], out[1], out[1]]
                return
        # Not on a handle — let the base class do its pin/unpin PiP thing.
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev: QMouseEvent) -> None:  # noqa: N802
        pos = ev.position().toPoint() if hasattr(ev, "position") else ev.pos()
        if self._stroke is not None:
            src = self._to_src(pos)
            if src is not None:
                last = self._to_view(*self._stroke[-1])
                if (last - QPointF(pos)).manhattanLength() >= 4:
                    self._stroke.append([float(src[0]), float(src[1])])
                    self.update()
            return
        if self._pin_drag is not None:
            out = self._view_to_output(pos)
            if out is not None:
                self._pin_drag[2] = out[1]      # y only: the mesh is y-only
                self.update()
            return
        if self._drag_handle is not None:
            src = self._to_src(pos)
            if src is not None:
                h = self._handles[self._drag_handle]
                h["knob"][0] = float(src[0])
                self.edited.emit("handle", {"name": h["name"],
                                            "pt": [float(src[0]),
                                                   float(src[1])]})
                self.update()
            return
        if self._drag_rot:
            src = self._to_src(pos)
            if src is not None and self._pix is not None:
                fw, fh = self._frame()
                cx, cy = fw / 2.0, fh / 2.0
                self._rot_deg = math.degrees(math.atan2(src[1] - cy,
                                                        src[0] - cx))
                self.edited.emit("skew_deg", self._rot_deg)
                self.update()
            return
        if self._drag_vertex is not None and self._drag_layout is not None:
            src = self._to_src(pos)
            if src is not None and self._pix is not None:
                fw, fh = self._frame()
                poly = self._layouts[self._drag_layout]
                poly[self._drag_vertex] = [
                    max(0.0, min(float(fw - 1), src[0])),
                    max(0.0, min(float(fh - 1), src[1]))]
                self.edited.emit("layouts", self.layouts())
                self.update()
            return
        if self._drag_vertex is not None and self._poly:
            src = self._to_src(pos)
            if src is not None and self._pix is not None:
                # Clamp into the image: the ROI is intersected with the crop
                # downstream anyway, and a vertex dragged off-canvas would
                # vanish under the cursor.
                fw, fh = self._frame()
                self._poly[self._drag_vertex] = [
                    max(0.0, min(float(fw - 1), src[0])),
                    max(0.0, min(float(fh - 1), src[1]))]
                self.edited.emit("roi", self.polygon())
                self.update()
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev: QMouseEvent) -> None:  # noqa: N802
        if self._stroke is not None:
            stroke, kind = self._stroke, self._trace_kind
            self.set_trace_mode(None)
            self.update()
            if len(stroke) >= 2:
                self.traced.emit(kind, stroke)
            return
        if self._pin_drag is not None:
            u, v0, v1 = self._pin_drag
            self._pin_drag = None
            self.update()
            if abs(v1 - v0) >= 1.0:
                self.pin_dragged.emit(u, v0, v1)
            return
        if (self._drag_rot or self._drag_vertex is not None
                or self._drag_handle is not None):
            self._drag_rot = False
            self._drag_vertex = None
            self._drag_layout = None
            self._drag_handle = None
            self.update()
            # AFTER clearing the flags: the host checks `is_editing()` to
            # tell a drag step from a commit.
            self.edit_finished.emit()
            return
        super().mouseReleaseEvent(ev)

    def mouseDoubleClickEvent(self, ev: QMouseEvent) -> None:  # noqa: N802
        """Double-click an edge to insert a vertex there.

        A hull that follows the text usually needs a point ADDED, not moved —
        the detector's polygon is convex and the page rarely is."""
        pos = ev.position().toPoint() if hasattr(ev, "position") else ev.pos()
        if (ev.button() == Qt.MouseButton.LeftButton and self._layouts
                and self._pix is not None):
            if self._insert_into_layouts(pos):
                return
            super().mouseDoubleClickEvent(ev)
            return
        if (ev.button() != Qt.MouseButton.LeftButton or not self._poly
                or self._pix is None or not self._allow_insert):
            super().mouseDoubleClickEvent(ev)
            return
        n = len(self._poly)
        best_i, best_d, best_pt = None, float(GRAB_PX * 2), None
        target = QPointF(pos)
        for i in range(n):
            a = self._to_view(*self._poly[i])
            b = self._to_view(*self._poly[(i + 1) % n])
            ab = b - a
            L2 = ab.x() ** 2 + ab.y() ** 2
            if L2 <= 1e-9:
                continue
            t = max(0.0, min(1.0, (QPointF.dotProduct(target - a, ab)) / L2))
            foot = a + ab * t
            d = (foot - target).manhattanLength()
            if d < best_d:
                best_i, best_d, best_pt = i, d, foot
        if best_i is None or best_pt is None:
            super().mouseDoubleClickEvent(ev)
            return
        src = self._to_src(best_pt.toPoint())
        if src is None:
            return
        self._poly.insert(best_i + 1, [src[0], src[1]])
        self.edited.emit("roi", self.polygon())
        # Atomic — there is no drag to wait for, so it commits at once.
        self.edit_finished.emit()
        self.update()

    def _insert_into_layouts(self, pos) -> bool:
        """Add a vertex on the nearest edge of the nearest layout."""
        target = QPointF(pos)
        best = None                      # (dist, layout, edge, foot)
        for li, poly in enumerate(self._layouts):
            n = len(poly)
            for i in range(n):
                a = self._to_view(*poly[i])
                b = self._to_view(*poly[(i + 1) % n])
                ab = b - a
                L2 = ab.x() ** 2 + ab.y() ** 2
                if L2 <= 1e-9:
                    continue
                t = max(0.0, min(1.0,
                                 QPointF.dotProduct(target - a, ab) / L2))
                foot = a + ab * t
                d = (foot - target).manhattanLength()
                if d <= GRAB_PX * 2 and (best is None or d < best[0]):
                    best = (d, li, i, foot)
        if best is None:
            return False
        _d, li, edge, foot = best
        src = self._to_src(foot.toPoint())
        if src is None:
            return False
        self._layouts[li].insert(edge + 1, [src[0], src[1]])
        self.edited.emit("layouts", self.layouts())
        self.edit_finished.emit()
        self.update()
        return True

    def _draw_badge(self, p: QPainter, centre: QPointF, glyph: str) -> None:
        """Semi-transparent disc + glyph. Deliberately translucent: it sits on
        top of the page the user is reading to decide whether to keep it."""
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_BADGE_BG)
        p.drawEllipse(centre, BADGE_R, BADGE_R)
        pen = QPen(_BADGE_FG, 2)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        x, y, r = centre.x(), centre.y(), BADGE_R
        if glyph == "+":
            p.drawLine(QPointF(x - r * 0.45, y), QPointF(x + r * 0.45, y))
            p.drawLine(QPointF(x, y - r * 0.45), QPointF(x, y + r * 0.45))
            return
        # Trash: lid, can, two ribs.
        w, h = r * 0.46, r * 0.52
        p.drawLine(QPointF(x - w, y - h * 0.6), QPointF(x + w, y - h * 0.6))
        p.drawLine(QPointF(x - w * 0.45, y - h * 0.6),
                   QPointF(x - w * 0.45, y - h))
        p.drawLine(QPointF(x + w * 0.45, y - h * 0.6),
                   QPointF(x + w * 0.45, y - h))
        p.drawLine(QPointF(x - w * 0.75, y - h * 0.6),
                   QPointF(x - w * 0.6, y + h))
        p.drawLine(QPointF(x + w * 0.75, y - h * 0.6),
                   QPointF(x + w * 0.6, y + h))
        p.drawLine(QPointF(x - w * 0.6, y + h), QPointF(x + w * 0.6, y + h))
        p.drawLine(QPointF(x, y - h * 0.25), QPointF(x, y + h * 0.6))

    # ── paint ─────────────────────────────────────────────────────
    def paintEvent(self, ev) -> None:  # noqa: N802
        super().paintEvent(ev)
        if self._pix is None or (self._poly is None and self._rot_deg is None
                                 and not self._preview and not self._layouts
                                 and self._preview_image is None
                                 and not self._pins and self._pin_drag is None
                                 and not self._handles and not self._traces
                                 and not self._stroke):
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._preview_image is not None:
            self._paint_preview_image(p)
        if self._preview:
            p.setPen(QPen(_PREVIEW_LINE, 1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            for line in self._preview:
                pts = QPolygonF([self._to_view(x, y) for x, y in line])
                p.drawPolyline(pts)
        for li, lpoly in enumerate(self._layouts):
            col = _LAYOUT_LINES[li % len(_LAYOUT_LINES)]
            p.setPen(QPen(col, 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolygon(QPolygonF([self._to_view(x, y) for x, y in lpoly]))
            for i, (x, y) in enumerate(lpoly):
                active = (li == self._drag_layout and i == self._drag_vertex)
                p.setPen(QPen(col, 2))
                p.setBrush(_POLY_ACTIVE if active else _POLY_VERTEX)
                p.drawEllipse(self._to_view(x, y), 5, 5)
            if len(self._layouts) > 1:
                c = self._trash_badge_centre(li)
                if c is not None:
                    self._draw_badge(p, c, "trash")
        if self._layouts:
            add = self._add_badge_centre()
            if add is not None:
                self._draw_badge(p, add, "+")
        if self._poly:
            poly = QPolygonF([self._to_view(x, y) for x, y in self._poly])
            p.setPen(QPen(_POLY_LINE, 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolygon(poly)
            for i, (x, y) in enumerate(self._poly):
                c = _POLY_ACTIVE if i == self._drag_vertex else _POLY_VERTEX
                p.setPen(QPen(_POLY_LINE, 2))
                p.setBrush(c)
                p.drawEllipse(self._to_view(x, y), 5, 5)
        if self._pin_rect is not None and self._preview_image is None:
            p.setPen(QPen(_PIN_LINE, 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            for u, v in self._pins:
                c = self._output_to_view(u, v)
                p.drawLine(c - QPointF(6, 0), c + QPointF(6, 0))
                p.drawEllipse(c, 3, 3)
            if self._pin_drag is not None:
                u, v0, v1 = self._pin_drag
                p.drawLine(self._output_to_view(u, v0),
                           self._output_to_view(u, v1))
                p.drawEllipse(self._output_to_view(u, v1), 4, 4)
        for t in self._traces + ([{"kind": self._trace_kind,
                                   "pts": self._stroke}]
                                 if self._stroke else []):
            p.setPen(QPen(_TRACE_LINES.get(t["kind"], _POLY_ACTIVE), 3))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolyline(QPolygonF([self._to_view(x, y)
                                      for x, y in t["pts"]]))
        for t in self._traces:
            self._draw_badge(p, self._to_view(*t["pts"][len(t["pts"]) // 2]),
                             "trash")
        for i, h in enumerate(self._handles):
            p.setPen(QPen(_HANDLE_LINE, 2, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolyline(QPolygonF([self._to_view(x, y)
                                      for x, y in h["line"]]))
            p.setPen(QPen(_HANDLE_LINE, 2))
            p.setBrush(_POLY_ACTIVE if i == self._drag_handle
                       else _POLY_VERTEX)
            p.drawEllipse(self._to_view(*h["knob"]), 7, 7)
        if self._rot_deg is not None:
            end = self._rot_end()
            if end is not None:
                fw, fh = self._frame()
                centre = self._to_view(fw / 2.0, fh / 2.0)
                p.setPen(QPen(_ROT_LINE, 2, Qt.PenStyle.DashLine))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawLine(centre, end)
                p.setPen(QPen(_ROT_LINE, 2))
                p.setBrush(_ROT_LINE if self._drag_rot else _POLY_VERTEX)
                p.drawEllipse(end, 7, 7)
        p.end()
