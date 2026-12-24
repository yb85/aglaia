# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

import math
import os
import cv2
import itertools
import numpy as np
from dataclasses import dataclass, field
from typing import ClassVar, List, Optional
from aglaia.tr_noop import QT_TRANSLATE_NOOP
from aglaia.ImageBuffer import ImageBuffer, ImageType
from aglaia.meta_schema import MetaKind
from aglaia.processors.abstraction import AbstractImageProcessor, AbstractProcessorOption, ReplayTrait
from aglaia.processors import erase as _erase
from aglaia.processors.utils import is_binary, to_gray, to_rgb

from aglaia.processors.layout_backends import get_backend

@dataclass
class PageOption(AbstractProcessorOption):
    margin_mm: float = 2.0
    # Page margin (mm) KEPT around the detected text by the child ROI, which the
    # Binarizer preserves (it hard-erases everything OUTSIDE the ROI). The crop
    # is computed as ROI + margin_mm (a masked halo around it), so roi_margin_mm
    # works at ANY value, independent of margin_mm — raise it when a tight
    # detector (DBnet) would otherwise clip the page margins. In the editor.
    roi_margin_mm: float = 4.0
    # Shape of the ROI polygon handed downstream: True = convex hull of the
    # page's text boxes (dilated by roi_margin_mm), False = axis-aligned
    # bounding rect. The hull matches the iOS app and is what you want on a
    # slanted / perspective capture: the bounding rect of a rotated text
    # block swallows the corners, which is exactly where the fingers
    # holding the book sit. See `process`.
    roi_hull: bool = True
    max_pages: int = 2
    # When more pages than max_pages are found: "merge" them into one
    # (default), or "discard" the extras (keep the largest) — single-page
    # modes use discard so marginal text from the facing page is dropped.
    over_cap: str = "merge"
    # A spread page with no text (#196): "delete" it (no child), keep a
    # "1px" white placeholder, or a white page that "match"es the others.
    blank_page: str = "delete"
    rescale_threshold: float = 0.01
    binarize_threshold: int = 127
    processing_dpi: Optional[float] = None
    backend: str = "auto"
    # Apple Vision only: smallest detectable text as a fraction of image
    # height. Lower = catches small running heads / page numbers. 0 = default.
    min_text_height: float = 0.01
    # DBnet only: long side (px) of the network input. 0 = auto, the image at
    # processing_dpi itself, kept between 960 and 1920. See dbnet.py.
    target_size: int = 0
    # Reject pages whose INK dynamic range is below this fraction of the
    # MAX range across all merged pages in the same scan. Polarity-agnostic
    # and robust to global contrast variation:
    #   range_i  = p95 - p5 under page i's detection boxes
    #   relative = range_i / max(range_j)
    # Measured under the BOXES, not over the page bbox — see `ink_contrast`,
    # where the bbox measure is a density proxy that deletes sparse pages.
    # Single-page scans always normalise to 1.0 → never dropped.
    # Well-lit pages sit > 0.7, but a real page in the gutter shadow / under
    # uneven lighting can dip to ~0.6 (e.g. a 2-page spread where one side is
    # brighter); bleed-through ghosts stay < 0.5. So the cutoff is 0.5 — drop
    # ghosts, keep dim-but-real pages. 0 = disabled.
    min_contrast: float = 0.5
    # XY-cut gutter width: a vertical whitespace valley must span at least this
    # fraction of page width to split columns/pages. See `xy_cut`.
    gutter_min_frac: float = 0.02
    # Smart-merge tunables. See `smart_merge` / `_pair_score`.
    merge_threshold: float = 0.60
    merge_gap_weight: float = 0.4
    merge_width_weight: float = 0.6
    merge_gap_norm_cap: float = 0.15

    # We can pass specific config dict if needed, or mapping fields here.
    # The existing code utilized a nested 'config' dict.
    # We'll flatten what's needed.

def merge_layouts(boxes):
    if not boxes: return []
    sorted_boxes = sorted(boxes, key=lambda b: b[0])
    merged_groups = []
    if not sorted_boxes: return []
    curr_group = list(sorted_boxes[0])
    for box in sorted_boxes[1:]:
        bx1, by1, bx2, by2 = box
        gx1, gy1, gx2, gy2 = curr_group
        if gx1 < bx2 and bx1 < gx2:
            curr_group[0] = min(gx1, bx1)
            curr_group[1] = min(gy1, by1)
            curr_group[2] = max(gx2, bx2)
            curr_group[3] = max(gy2, by2)
        else:
            merged_groups.append(tuple(curr_group))
            curr_group = list(box)
    if curr_group: merged_groups.append(tuple(curr_group))
    return merged_groups


# A detector box this many times the page's median box height is a title (or
# another display line), not body text. See `tall_lines` and its callers.
TALL_BOX_RATIO = 1.4


# Gutter tolerance of `xy_cut`: a column covered by at most this fraction of
# the boxes (at least one) still counts as whitespace, on pages with at least
# GUTTER_BRIDGE_MIN_BOXES boxes. See `xy_cut`.
GUTTER_BRIDGE_FRAC = 0.02
GUTTER_BRIDGE_MIN_BOXES = 20


def xy_cut(boxes, *, page_w, min_gap_frac=0.02):
    """Split detection boxes into column groups at vertical whitespace gutters.

    This is the X-projection step of the classic recursive XY-cut: project
    every box onto the x-axis, union the coverage into solid runs, and treat
    each interior gap WIDER than ``min_gap_frac × page_w`` as a column / page
    boundary. The Y-cut of XY-cut is deliberately omitted for page detection —
    a page is vertically continuous, so horizontal whitespace between a running
    head and the body must NOT split it into two "pages". Returns the bounding
    rect of each column group, sorted left→right.

    Why this over the old pairwise x-overlap clustering (`merge_layouts`): a
    page boundary is a real *column of whitespace*, not the mere absence of box
    overlap. `merge_layouts` started a new group at ANY gap (touching boxes
    don't "overlap"), so a page-number box sitting flush against the body
    column spawned a phantom 1-box "page" — which then stole a `max_pages`
    slot and forced the two real pages to fuse (the DBnet 2-up mis-split). Here
    a sub-gutter gap keeps boxes in the same column. The one knob,
    `min_gap_frac`, is the minimum gutter width as a fraction of page width —
    directly interpretable, unlike the merge scorer's weights.

    The gutter is not "a band NO box covers", though: one line end crossing
    the crease (a long line, a detector box a little too wide, both likelier
    at a higher detection resolution) bridged it and fused the two pages of
    a spread into one child. So on a page with at least
    `GUTTER_BRIDGE_MIN_BOXES` boxes, a column covered by at most
    `GUTTER_BRIDGE_FRAC` of them (and at least one) still counts as
    whitespace. Two exceptions keep a real block whole. A display line
    (`TALL_BOX_RATIO` × the median height) always occupies its columns: a
    title spanning two columns of one page is not a stray, and the naive
    tolerance cut one in two. And a sparse page (a title page, a short
    chapter end) gets no tolerance at all, since each of its few boxes
    matters. Only a box that does bridge — part of it over covered columns
    — is tolerated: a box over no covered column at all (a lone heading on
    the facing page, a folio past the margin) is an island and keeps its own
    run. A tolerated box still joins the run holding its centre, so nothing
    is lost; only the split moves."""
    if not boxes:
        return []
    boxes = [tuple(int(v) for v in b) for b in boxes]
    min_gap = max(1, int(min_gap_frac * page_w))
    tol = (max(1, int(GUTTER_BRIDGE_FRAC * len(boxes)))
           if len(boxes) >= GUTTER_BRIDGE_MIN_BOXES else 0)
    if tol:
        # Coverage count per column; a display line weighs more than `tol`.
        h_med = float(np.median([b[3] - b[1] for b in boxes]))
        x_hi = max(int(page_w), max(b[2] for b in boxes)) + 2
        diff = np.zeros(x_hi + 1, dtype=np.int64)
        for b in boxes:
            w = tol + 1 if (b[3] - b[1]) >= TALL_BOX_RATIO * h_med else 1
            diff[max(0, b[0])] += w
            diff[max(0, b[2])] -= w
        occ = np.cumsum(diff) > tol
        # A box over no covered column at all bridges nothing: it is an
        # island (a lone heading on an otherwise blank page, a folio past
        # the margin) and keeps its own columns, as without the tolerance.
        for b in boxes:
            lo, hi = max(0, b[0]), max(0, b[2])
            if hi > lo and not occ[lo:hi].any():
                occ[lo:hi] = True
        cols = np.flatnonzero(occ)
        if cols.size:
            # Runs of covered columns; a gap <= min_gap stays inside the run.
            cuts = np.flatnonzero(np.diff(cols) > min_gap)
            starts = np.concatenate(([cols[0]], cols[cuts + 1]))
            ends = np.concatenate((cols[cuts], [cols[-1]]))
            runs = [(int(a), int(e)) for a, e in zip(starts, ends)]
        else:
            tol = 0
    if not tol:
        # Union the x-intervals; a gap < min_gap stays inside the same run
        # (the projection-profile "valley" must be a real gutter, not an
        # inter-word gap).
        ivals = sorted((b[0], b[2]) for b in boxes)
        runs = []
        cs, ce = ivals[0]
        for s, e in ivals[1:]:
            if s <= ce + min_gap:
                ce = max(ce, e)
            else:
                runs.append((cs, ce))
                cs, ce = s, e
        runs.append((cs, ce))
    if len(runs) == 1:
        b = boxes
        return [(min(x[0] for x in b), min(x[1] for x in b),
                 max(x[2] for x in b), max(x[3] for x in b))]
    # Assign each box to the run containing its x-centre (nearest run if it
    # falls inside a gutter), then bound each group.
    groups: list[list] = [[] for _ in runs]
    for b in boxes:
        cx = (b[0] + b[2]) / 2.0
        k = min(range(len(runs)),
                key=lambda i: 0.0 if runs[i][0] <= cx <= runs[i][1]
                else min(abs(cx - runs[i][0]), abs(cx - runs[i][1])))
        groups[k].append(b)
    rects = [(min(x[0] for x in g), min(x[1] for x in g),
              max(x[2] for x in g), max(x[3] for x in g))
             for g in groups if g]
    return sorted(rects, key=lambda r: r[0])

def ink_contrast(gray, pages, boxes):
    """Per-page ink contrast, each relative to the strongest page: a list of
    floats in [0, 1], one per rect in `pages`.

    The measure is `p95 - p5` of the grayscale pixels UNDER THE PAGE'S
    DETECTION BOXES. Polarity-agnostic — it reads the spread between ink and
    the paper immediately around it, whichever is darker — and it is what
    tells a bleed-through ghost from a real page: a ghost is pale WHERE ITS
    INK IS.

    Measuring over the page's whole bbox instead, as this did until 2026-09,
    turned it into a density proxy. A sparse layout is mostly paper, so p5
    lands on paper too and the range collapses however black the ink: a title
    page, two chapter openings and two chronology date columns were deleted
    on a 276-page reference book at 0.12-0.35, where the ink measure puts
    the worst page of the whole book at 0.68.
    """
    g_h, g_w = gray.shape[:2]
    ranges = []
    for (lx1, ly1, lx2, ly2) in pages:
        px = [gray[max(0, b[1]):min(g_h, b[3]),
                   max(0, b[0]):min(g_w, b[2])].ravel()
              for b in boxes
              if lx1 <= (b[0] + b[2]) / 2 <= lx2
              and ly1 <= (b[1] + b[3]) / 2 <= ly2]
        px = [a for a in px if a.size]
        if not px:
            ranges.append(0.0)
            continue
        p5, p95 = np.percentile(np.concatenate(px), (5, 95))
        ranges.append(float(p95 - p5))
    top = max(ranges) if ranges else 0.0
    return [(r / top) if top > 0.0 else 1.0 for r in ranges]


def _manual_roi_for(input_buf, branch_label: str, *, frame_wh):
    """The user's ROI polygon for one about-to-be-created layout, or None.

    PageDetector emits the branches, so its per-layout overrides are not on
    its own buffer — the chain hands it the whole scan's map under
    ``manual_overrides_all`` and it picks by the label it is assigning. The
    polygon is validated against the frame it was drawn on (`frame_wh`): a
    polygon applied to a crop of another size would be silently shifted.
    """
    payload = ((getattr(input_buf, "meta", None) or {})
               .get("manual_overrides_all") or {}).get(str(branch_label))
    if not isinstance(payload, dict):
        return None
    pts = payload.get("roi")
    if not pts:
        return None
    stored = payload.get("frame_wh")
    if stored:
        try:
            if (int(stored[0]) != int(frame_wh[0])
                    or int(stored[1]) != int(frame_wh[1])):
                return None
        except Exception:
            pass
    try:
        return [[float(x), float(y)] for x, y in pts]
    except Exception:
        return None


def _poly_bbox_int(poly, w: int, h: int):
    """Integer bbox of a polygon, clamped into the image. None if degenerate."""
    xs = [float(pt[0]) for pt in poly]
    ys = [float(pt[1]) for pt in poly]
    x1 = max(0, int(math.floor(min(xs))))
    y1 = max(0, int(math.floor(min(ys))))
    x2 = min(int(w), int(math.ceil(max(xs))))
    y2 = min(int(h), int(math.ceil(max(ys))))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return (x1, y1, x2, y2)


def _manual_layouts_for(input_buf, *, frame_wh):
    """The user's hand-drawn layout SET for this page, or None.

    A list of polygons in the coordinates of PageDetector's own input — the
    parent frame the debug view draws on. Stored once per scan on the trunk
    (`branch_path == ""`), because it decides how many branches there will
    be: it is not a property of any one of them (#118).

    When present it REPLACES detection for this page. That is what makes a
    deletion stick — a layout removed by hand must not be found again on the
    next run — and it is what lets a polygon reach outside the crop the
    detector chose, since the crop is derived from the polygon rather than
    the other way round.

    Validated against the frame it was drawn on, like every other spatial
    override: a polygon applied to an image of another size would be
    silently shifted."""
    payload = ((getattr(input_buf, "meta", None) or {})
               .get("manual_overrides_all") or {}).get("")
    if not isinstance(payload, dict):
        return None
    polys = payload.get("layouts")
    if not polys:
        return None
    stored = payload.get("layouts_frame_wh")
    if stored:
        try:
            if (int(stored[0]) != int(frame_wh[0])
                    or int(stored[1]) != int(frame_wh[1])):
                return None
        except Exception:
            pass
    out = []
    for poly in polys:
        try:
            pts = [[float(x), float(y)] for x, y in poly]
        except (TypeError, ValueError):
            continue
        if len(pts) >= 3:
            out.append(pts)
    return out or None


def tall_lines(boxes, *, ratio=TALL_BOX_RATIO):
    """The boxes of `boxes` that are display lines: at least `ratio` × the
    median box height AND shaped like a line of text (at least twice as wide
    as tall).

    The shape half is what keeps an intruder out. A finger, a thumb or the
    edge of a cup that the detector picks up is also taller than a body line,
    but it is upright or squat, never a long horizontal strip; a title is
    exactly that. Empty under 2 boxes: there is no median to compare with."""
    if len(boxes) < 2:
        return []
    h_med = float(np.median([b[3] - b[1] for b in boxes]))
    return [b for b in boxes
            if (b[3] - b[1]) >= ratio * h_med
            and (b[2] - b[0]) >= 2 * (b[3] - b[1])]


def unclip_distance(size, ratio):
    """PaddleOCR's unclip offset for a text kernel of `size` = (length,
    thickness): D = A · ratio / L, with A and L the area and perimeter of the
    kernel rect (DBnet is trained on kernels shrunk by D' = A (1 − 0.4²) / L,
    which ratio = 1.5 undoes)."""
    w, h = size
    if w <= 0 or h <= 0:
        return 0.0
    return w * h * ratio / (2.0 * (w + h))


def unclip_kernels(boxes, *, ratio, keep=0.0, sizes=None, frame_wh=None):
    """The ink extent of each box: `boxes` with their text kernels unclipped,
    for a margin of `max(keep, D)` once the caller pads them by `keep`.

    A DBnet box is the network's shrunk text kernel, not the ink: it falls
    short of the glyphs by D, which grows with their height. The constant
    hull pad (`keep`, 2 mm) covers that for body text, not for a title,
    which lost its first and last letters. So each box grows by `D - keep`
    when that is positive: in practice the titles, display lines and large
    print only — body text, whose D is under 2 mm, is untouched, and so are
    the fingers next to it. (Unclipping every box ON TOP of the pad grew the
    ROI by ~5 % and took them in.)

    D is computed on the kernel's rotated rect, `sizes[i]` = (length,
    thickness), when the backend reports it, else on the box itself. A body
    line slanted by the page curl has a tall axis-aligned box but a body-thick
    kernel; its box would overstate D.

    Only after grouping: the caller keeps the raw boxes for `xy_cut`, since
    widened boxes bridged narrow gutters and fused two pages. `ratio` 0 (a
    backend whose boxes already cover the ink) returns the boxes unchanged."""
    if ratio <= 0.0:
        return list(boxes)
    if sizes is None or len(sizes) != len(boxes):
        sizes = [(b[2] - b[0], b[3] - b[1]) for b in boxes]
    w_max, h_max = frame_wh if frame_wh else (None, None)
    out = []
    for b, sz in zip(boxes, sizes):
        d = int(round(unclip_distance(sz, ratio) - keep))
        if d > 0:
            b = (max(0, b[0] - d), max(0, b[1] - d),
                 b[2] + d if w_max is None else min(w_max, b[2] + d),
                 b[3] + d if h_max is None else min(h_max, b[3] + d))
        out.append(b)
    return out


# A sparse page (at most this many boxes: a title page) keeps every line
# whose centre is within CENTRED_TOL × the page width of the page's axis.
# See `centred_lines`.
CENTRED_MAX_BOXES = 20
CENTRED_TOL = 0.03


def centred_lines(boxes, *, width, tol=CENTRED_TOL,
                  max_boxes=CENTRED_MAX_BOXES):
    """The line-shaped boxes (at least twice as wide as tall) of a sparse
    page whose centre lies on the page's axis — the median of the box
    centres — within `tol × width`.

    That is a title page: every line a display line centred on one axis,
    the widest standing alone past the gap test on both sides. Their
    heights barely differ, so `tall_lines` finds none of them (every line
    is a title, the median is a title too). An intruder comes from the
    side of the book: its centre is off the axis. Empty above `max_boxes`
    boxes: a body page is not a title page."""
    if not boxes or len(boxes) > max_boxes:
        return []
    axis = float(np.median([(b[0] + b[2]) / 2 for b in boxes]))
    return [b for b in boxes
            if (b[2] - b[0]) >= 2 * (b[3] - b[1])
            and abs((b[0] + b[2]) / 2 - axis) <= tol * width]


def tighten_x(inner, *, rect_x, gap_frac=0.10,
              spine_side=None, gutter_x=None):
    """Horizontal bounds of one page: `(tight_x1, tight_x2)`.

    Drops outlier detector boxes — a cable, a hand, the edge of a cup — that
    intrude on the X axis. An intruder sits a large gap past the dense text
    cluster, so walk in from each extreme and stop at the first step below
    `gap_frac × page width`. NOT a blanket 5/95 percentile, which trimmed the
    rightmost ~5% of legitimate justified text on clean scans.

    The gap test cannot tell an intruder from a legitimate element that simply
    stands alone: a lone date in a chronology column, a marginal note, or the
    two longest lines of a short ragged block. What separates the two is the
    SIDE. Hands, cup and cable come from outside the book, never from the
    gutter — so on a two-page spread the spine side needs no gap test at all.
    It is bounded by the crease, and `gutter_x` is where the crease is;
    clamping there refuses anything from the facing page and keeps everything
    of this one (#86). Single-page captures have no crease and keep the test
    on both sides.

    A title wider than the body column fails the gap test the same way: its
    ends stand alone past the column edge, so the walk stopped at the body
    and the title lost its first and last letters (a chapter opening lost
    21 % of its title ink). Display lines (`tall_lines`) therefore always
    extend the bounds on the sides the gap test decides, once the walk is
    done. They stay IN the walk: a title narrower than the long line below
    it is the step that joins that line to the rest, and walking without it
    left the line alone past the gap and cut its first letters. A hand is
    never both that tall and shaped like a line of text. On a title page
    every line is a display line and none is taller than the median, so
    the lines centred on the page's axis (`centred_lines`) extend the
    bounds the same way.

    Under 4 boxes there is nothing to call an outlier against, so the page
    rect stands as it is.
    """
    x1, x2 = rect_x
    if len(inner) < 4:
        return x1, x2
    gap = gap_frac * max(1, x2 - x1)
    keep = tall_lines(inner) + centred_lines(inner, width=x2 - x1)
    if spine_side == "right" and gutter_x is not None:
        tight_x2 = int(min(x2, gutter_x))
    else:
        xr = np.sort(np.array([b[2] for b in inner]))
        i = len(xr) - 1
        while i > 0 and xr[i] - xr[i - 1] > gap:
            i -= 1
        tight_x2 = max([int(xr[i])] + [int(b[2]) for b in keep])
    if spine_side == "left" and gutter_x is not None:
        tight_x1 = int(max(x1, gutter_x))
    else:
        xl = np.sort(np.array([b[0] for b in inner]))
        j = 0
        while j < len(xl) - 1 and xl[j + 1] - xl[j] > gap:
            j += 1
        tight_x1 = min([int(xl[j])] + [int(b[0]) for b in keep])
    if tight_x1 >= tight_x2:
        # Three or more columns can merge into two pages that overlap, with
        # the crease outside one of them: clamping there leaves nothing.
        return x1, x2
    return tight_x1, tight_x2


# `stray_folios`: sizes in mm on the page, contrasts as a fraction of the
# page's own ink range. Measured on real captures, see docs/processors.md.
FOLIO_DPI = 150.0
FOLIO_REACH_MM = 34.0
FOLIO_OVERLAP_MM = 15.0
FOLIO_SIDE_MM = 10.0
FOLIO_H_MM = (1.9, 4.5)
FOLIO_MAX_W_MM = 14.0
FOLIO_MIN_INK = 0.4
FOLIO_MAX_RING = 0.15


def stray_folios(img, boxes, *, dpi, x_limits=None):
    """Page numbers printed above or below a page's text that the detector
    gave no box for: a list of boxes, in the pixels of `img`.

    The detectors look for lines of text, and one or two isolated digits are
    hardly a line: neither DBnet nor Apple Vision sees some of them, at any
    input size. This looks at the pixels instead, so it is the same for every
    backend. `boxes` are the ink boxes of ONE page. The two bands above and
    below them, FOLIO_REACH_MM high, are searched for a cluster of ink that

    - is as tall as a printed digit, and short (three digits, "- 12 -");
    - is as black as the page's own print: show-through is paler;
    - stands alone on plain paper. The 2 mm around it are even, which a
      finger, a stamp, the spine or the edge of the leaf is not;
    - is on the page: the paper between it and the text is even too, which
      rules out a mark on the table.

    `x_limits` are the columns this page may use (the gutter of a spread)."""
    if len(boxes) < 3:
        return []
    H, W = img.shape[:2]
    s = min(1.0, FOLIO_DPI / dpi) if dpi > 0 else 1.0
    mm = dpi * s / 25.4
    if mm < 2.0:
        return []  # under ~50 dpi a digit is a few pixels
    b = np.asarray(boxes, dtype=np.float64)
    tx1, ty1 = b[:, :2].min(axis=0)
    tx2, ty2 = b[:, 2:].max(axis=0)
    side, reach = FOLIO_SIDE_MM * mm / s, FOLIO_REACH_MM * mm / s
    lo, hi = x_limits if x_limits is not None else (0, W)
    x0, x1 = int(max(0, lo, tx1 - side)), int(min(W, hi, tx2 + side))
    y0, y1 = int(max(0, ty1 - reach)), int(min(H, ty2 + reach))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return []
    part = img[y0:y1, x0:x1]
    if part.ndim == 3:
        part = cv2.cvtColor(part, cv2.COLOR_RGB2GRAY)
    part = cv2.resize(part, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ph, pw = part.shape
    q = (b - (x0, y0, x0, y0)) * s

    # The page's own ink range, and the text to leave out: the hull of the
    # boxes, padded as `_hull_roi` pads it.
    px = np.concatenate([part[max(0, int(r[1])):int(r[3]) + 1,
                              max(0, int(r[0])):int(r[2]) + 1].ravel()
                         for r in q])
    if not px.size:
        return []
    p5, p95 = np.percentile(px[::5], (5, 95))
    ink_range = float(p95 - p5)
    if ink_range < 8.0:
        return []
    pad = PageDetector.HULL_PAD_MM * mm
    grown = q + (-pad, -pad, pad, pad)
    pts = np.concatenate([grown[:, [0, 1]], grown[:, [2, 1]],
                          grown[:, [2, 3]], grown[:, [0, 3]]])
    text = np.zeros((ph, pw), np.uint8)
    cv2.fillPoly(text, [cv2.convexHull(np.int32(pts))], 1)

    out = []
    k = int(4.5 * mm) | 1
    # Joins the digits of a number, and the dashes around it.
    join = cv2.getStructuringElement(
        cv2.MORPH_RECT, (int(3.0 * mm) | 1, int(0.6 * mm) | 1))
    ring_w, guard = int(2 * mm), max(1, int(0.4 * mm))
    # Each band overlaps the text box: a slanted or short last line leaves
    # room for a number beside it.
    inside = int(FOLIO_OVERLAP_MM * mm)
    top, bottom = int((ty1 - y0) * s), math.ceil((ty2 - y0) * s)
    for head, c0, c1 in ((True, 0, min(ph, top + inside)),
                         (False, max(0, bottom - inside), ph)):
        g, t = part[c0:c1], text[c0:c1]
        if g.shape[0] < k:
            continue
        drop = cv2.subtract(cv2.medianBlur(g, k), g)
        ink = (drop > 0.3 * ink_range).astype(np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            cv2.dilate(ink, join))
        for i in range(1, len(stats)):
            gx, gy, gw, gh = stats[i, :4]
            if gw > (FOLIO_MAX_W_MM + 3.0) * mm or gh > (FOLIO_H_MM[1] + 1) * mm:
                continue
            m = (labels[gy:gy + gh, gx:gx + gw] == i) & (
                ink[gy:gy + gh, gx:gx + gw] > 0)
            ys, xs = np.nonzero(m)
            ax, ay = gx + int(xs.min()), gy + int(ys.min())
            bx, by = gx + int(xs.max()) + 1, gy + int(ys.max()) + 1
            if not (FOLIO_H_MM[0] * mm <= by - ay <= FOLIO_H_MM[1] * mm
                    and bx - ax <= FOLIO_MAX_W_MM * mm):
                continue
            if t[ay:by, ax:bx].all():
                continue
            if (np.percentile(drop[gy:gy + gh, gx:gx + gw][m], 80)
                    < FOLIO_MIN_INK * ink_range):
                continue
            # The ring around it. One that leaves the image is no margin.
            rx0, ry0, rx1, ry1 = (ax - ring_w, ay - ring_w,
                                  bx + ring_w, by + ring_w)
            if rx0 < 0 or ry0 < 0 or rx1 > pw or ry1 > g.shape[0]:
                continue
            keep = np.ones((ry1 - ry0, rx1 - rx0), bool)
            keep[ring_w - guard:-(ring_w - guard),
                 ring_w - guard:-(ring_w - guard)] = False
            ring = g[ry0:ry1, rx0:rx1][keep]
            d_lo, paper, d_hi = np.percentile(ring, (1, 50, 99))
            if max(paper - d_lo, d_hi - paper) > FOLIO_MAX_RING * ink_range:
                continue
            # The paper from the cluster to the text, row by row.
            col = g[:, ax:bx]
            col = col[by:] if head else col[:ay]
            rows = np.flatnonzero(t[by:, ax:bx].any(axis=1) if head
                                  else t[:ay, ax:bx].any(axis=1))
            if rows.size:
                col = col[:rows[0]] if head else col[rows[-1] + 1:]
            if col.size and np.abs(np.median(col, axis=1) - paper).max() \
                    > 0.3 * ink_range:
                continue
            out.append((int(ax / s) + x0, int((ay + c0) / s) + y0,
                        math.ceil(bx / s) + x0,
                        math.ceil((by + c0) / s) + y0))
    return out


def _pair_score(a, b, *, page_w, page_h,
                gap_weight, width_weight, gap_norm_cap,
                contrast_bonus=0.0):
    """Mergeability score for two page rects.

    Combines axis IoU, size imbalance, and edge proximity. Score lives in
    ~[0,1] before contrast_bonus is added. Horizontal pair (Y-aligned,
    side-by-side) and vertical pair (X-aligned, stacked) are scored
    symmetrically; the max wins. Imbalance dominates so a thin column
    next to a wide one merges even when the gap is modest."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    aw, bw = max(0, ax2 - ax1), max(0, bx2 - bx1)
    ah, bh = max(0, ay2 - ay1), max(0, by2 - by1)

    y_inter = max(0, min(ay2, by2) - max(ay1, by1))
    y_union = max(ay2, by2) - min(ay1, by1)
    y_iou = (y_inter / y_union) if y_union > 0 else 0.0

    x_inter = max(0, min(ax2, bx2) - max(ax1, bx1))
    x_union = max(ax2, bx2) - min(ax1, bx1)
    x_iou = (x_inter / x_union) if x_union > 0 else 0.0

    if ax2 < bx1:
        gap_h = bx1 - ax2
    elif bx2 < ax1:
        gap_h = ax1 - bx2
    else:
        gap_h = 0
    if ay2 < by1:
        gap_v = by1 - ay2
    elif by2 < ay1:
        gap_v = ay1 - by2
    else:
        gap_v = 0

    gap_h_norm = (gap_h / page_w) if page_w > 0 else 0.0
    gap_v_norm = (gap_v / page_h) if page_h > 0 else 0.0
    gap_cap = max(gap_norm_cap, 1e-6)

    w_max, w_min = max(aw, bw), min(aw, bw)
    h_max, h_min = max(ah, bh), min(ah, bh)
    w_imb = (1.0 - w_min / w_max) if w_max > 0 else 0.0
    h_imb = (1.0 - h_min / h_max) if h_max > 0 else 0.0

    prox_h = max(0.0, 1.0 - gap_h_norm / gap_cap)
    prox_v = max(0.0, 1.0 - gap_v_norm / gap_cap)

    score_h = y_iou * (gap_weight * prox_h + width_weight * w_imb)
    score_v = x_iou * (gap_weight * prox_v + width_weight * h_imb)
    return max(score_h, score_v) + contrast_bonus


def smart_merge(pages, *, max_pages, page_w, page_h,
                threshold=0.60, gap_weight=0.4, width_weight=0.6,
                gap_norm_cap=0.15, contrast_bonuses=None,
                over_cap_strategy="merge"):
    """Iteratively merge the best-scoring page pair.

    Two triggers, OR-combined:
      1. The top pair scores ≥ `threshold` (auto-merge true over-splits).
      2. `len(pages) > max_pages` (capacity cap).
    `contrast_bonuses[i]` is added to every score involving page i —
    use to bias ghost / low-contrast pages toward absorption.
    `max_pages <= 0` disables the capacity trigger.

    `over_cap_strategy` controls the capacity trigger (genuine over-splits
    at/above `threshold` always merge regardless):
      * `"merge"`   — merge the highest-scoring pair (default).
      * `"discard"` — drop the smallest page (ghost / marginal text from
        the facing page) instead of absorbing it. For single-page modes."""
    pages = [tuple(int(v) for v in l) for l in pages]
    bonuses = list(contrast_bonuses) if contrast_bonuses is not None \
        else [0.0] * len(pages)
    while len(pages) > 1:
        best_score = -1.0
        best_i = best_j = -1
        for i in range(len(pages)):
            for j in range(i + 1, len(pages)):
                s = _pair_score(
                    pages[i], pages[j],
                    page_w=page_w, page_h=page_h,
                    gap_weight=gap_weight, width_weight=width_weight,
                    gap_norm_cap=gap_norm_cap,
                    contrast_bonus=max(bonuses[i], bonuses[j]),
                )
                if s > best_score:
                    best_score = s
                    best_i, best_j = i, j
        if best_i < 0:
            break
        over_cap = max_pages > 0 and len(pages) > max_pages
        if best_score < threshold:
            if not over_cap:
                break
            if over_cap_strategy == "discard":
                # Over capacity, no genuine over-split: drop the smallest
                # page (facing-page ghost / marginal text) rather than
                # merge it in. Ties prefer dropping the higher-bonus ghost.
                drop = min(
                    range(len(pages)),
                    key=lambda k: ((pages[k][2] - pages[k][0])
                                   * (pages[k][3] - pages[k][1]),
                                   -bonuses[k]))
                pages.pop(drop)
                bonuses.pop(drop)
                continue
            # Capacity forces a merge, but no pair is a genuine over-split (all
            # score < threshold). Merging the top-scoring pair here would fuse
            # the two LARGEST real pages (e.g. a 2-up spread) and orphan a
            # small fragment — an isolated page-number / running-head box the
            # detector dropped just outside the body column — as its own page.
            # Instead absorb the SMALLEST page into its best-scoring neighbour:
            # small folds into large, the real pages stay intact.
            small = min(
                range(len(pages)),
                key=lambda k: (pages[k][2] - pages[k][0])
                              * (pages[k][3] - pages[k][1]))
            partner = max(
                (k for k in range(len(pages)) if k != small),
                key=lambda k: _pair_score(
                    pages[small], pages[k],
                    page_w=page_w, page_h=page_h,
                    gap_weight=gap_weight, width_weight=width_weight,
                    gap_norm_cap=gap_norm_cap,
                    contrast_bonus=max(bonuses[small], bonuses[k])))
            best_i, best_j = min(small, partner), max(small, partner)
        a = pages[best_i]
        b = pages[best_j]
        merged = (
            min(a[0], b[0]), min(a[1], b[1]),
            max(a[2], b[2]), max(a[3], b[3]),
        )
        merged_bonus = max(bonuses[best_i], bonuses[best_j])
        survivors = []
        new_bonuses = []
        for k in range(len(pages)):
            if k in (best_i, best_j):
                continue
            survivors.append(pages[k])
            new_bonuses.append(bonuses[k])
        survivors.append(merged)
        new_bonuses.append(merged_bonus)
        pages = survivors
        bonuses = new_bonuses
    return sorted(pages, key=lambda l: (l[0], l[1]))


#: A gap narrower than this × the median page width takes no blank page.
BLANK_MIN_GAP = 0.75


def blank_slots(pages, *, frame_w, target, min_gap=BLANK_MIN_GAP):
    """Rects for the blank pages a spread lost to having no text (#196).

    Each blank page goes into the largest empty area: the widest of the gaps
    left of the first page, between two pages and right of the last one. It
    takes the median page width (less, if the gap is narrower) and the joint
    height of the pages, centred in the gap; the gap is then split around it.
    Stops at `target` pages, or when no gap holds `min_gap` × a page width —
    so a single page shot in the middle of the frame (a cover) gets none."""
    if not pages or len(pages) >= target:
        return []
    widths = sorted(p[2] - p[0] for p in pages)
    pw = widths[len(widths) // 2]
    y1, y2 = min(p[1] for p in pages), max(p[3] for p in pages)
    xs = sorted((p[0], p[2]) for p in pages)
    gaps = [(0, xs[0][0])]
    gaps += [(a[1], b[0]) for a, b in zip(xs, xs[1:])]
    gaps.append((xs[-1][1], int(frame_w)))
    out = []
    while len(pages) + len(out) < target:
        g0, g1 = max(gaps, key=lambda g: g[1] - g[0])
        if g1 - g0 < min_gap * pw:
            break
        w = min(pw, g1 - g0)
        x0 = g0 + (g1 - g0 - w) // 2
        out.append((x0, y1, x0 + w, y2))
        gaps.remove((g0, g1))
        gaps += [(g0, x0), (x0 + w, g1)]
    return out


def reduce_pages(pages, target_count=2, *, page_w=None, page_h=None):
    """Legacy shim. Forwards to `smart_merge` with default weights."""
    if not pages:
        return []
    if page_w is None:
        page_w = max((l[2] for l in pages), default=1) or 1
    if page_h is None:
        page_h = max((l[3] for l in pages), default=1) or 1
    return [list(l) for l in
            smart_merge(pages, max_pages=target_count,
                        page_w=page_w, page_h=page_h)]

from aglaia.processors.option_specs import _b, _e, _f, _i


class PageDetector(AbstractImageProcessor):
    LABEL = QT_TRANSLATE_NOOP("ProcessingBlock", "Find pages")
    SUMMARY = QT_TRANSLATE_NOOP(
        "ProcessingBlock",
        "Finds each page in the photo and cuts it out.")
    REPLAY_TRAIT = ReplayTrait.ROI  # crop + branch → fixed barrier / source anchor
    OPTION_CLASS = PageOption
    # roi: the child's page polygon; page_side: 'left'|'right' on a split
    # spread (absent on a single page); parent_crop_xywh: the child's bbox in
    # the parent; blank_page: a white page for a textless side (#196).
    PROVIDES_META = frozenset({"roi", "erase", "page_side", "parent_crop_xywh",
                               "blank_page", "principal_point"})
    # The page outline, and the layout SET (stored scan-wide: it decides how
    # many branches exist).
    EDITABLE: ClassVar[dict[str, MetaKind]] = {"roi": MetaKind.POLYGON, "layouts": MetaKind.POLYGONS}

    @classmethod
    def render_debug(cls, img, parent, meta, siblings=None):
        from aglaia.storage import debug_renderers as _dr
        return _dr._page_renderer(img, parent, meta, siblings=siblings)
    MAIN_OPTIONS = {
        "max_pages": QT_TRANSLATE_NOOP("ProcessingBlock", "Pages per photo"),
        "blank_page": QT_TRANSLATE_NOOP("ProcessingBlock", "Empty page"),
        "margin_mm": QT_TRANSLATE_NOOP("ProcessingBlock", "Margin (mm)"),
        "backend": QT_TRANSLATE_NOOP("ProcessingBlock", "Detection model"),
    }
    OPTIONS = {
        "margin_mm": _f(2.0, 0.0, 50.0, 0.5,
                        "Padding around each detected text bbox before cropping."),
        "roi_margin_mm": _f(4.0, 0.0, 50.0, 0.5,
                            "Page margin (mm) KEPT around the text — the Binarizer "
                            "hard-erases outside this ROI. Raise it to keep wider "
                            "margins; works at any value (the crop adds margin_mm "
                            "of masked halo on top)."),
        "roi_hull": _b(True,
                       "ROI shape: on = convex hull of the page's text boxes "
                       "(dilated by roi_margin_mm), off = axis-aligned "
                       "bounding rect. The hull is tighter on a slanted / "
                       "perspective capture, where a rect swallows the "
                       "corners — and with them the fingers holding the book. "
                       "The Binarizer erases everything outside it."),
        "max_pages": _i(2, 1, 3,
                          "Max child crops per page (1 = single page, 2 = two-page spread, 3 = three pages)."),
        "blank_page": _e("delete", ["delete", "1px", "match"],
                         "A page of the spread with no text: delete it, keep a "
                         "1 px white placeholder, or a white page that matches "
                         "the size of the others. It goes into the largest "
                         "empty area of the frame.",
                         visible_when={"max_pages": [2, 3]}),
        "over_cap": _e("merge", ["merge", "discard"],
                       "When more pages than max_pages are found: merge them "
                       "into one, or discard the extras (keep the largest). "
                       "Single-page modes use discard to drop facing-page text."),
        "rescale_threshold": _f(0.01, 0.001, 1.0, 0.001,
                                "Minimum DPI scale-factor delta to trigger a resize.",
                                advanced=True),
        "processing_dpi": _f(150.0, 36.0, 600.0, 10.0,
                             "Downsample to this DPI for detection; full-res used for cropping."),
        "backend": _e("auto",
                      ["auto", "east", "dbnet", "apple_vision", "heuristic"],
                      "Text detector backend. auto = dbnet → apple_vision (macOS) → east."),
        "min_text_height": _f(0.01, 0.0, 0.1, 0.005,
                              "Apple Vision only: smallest text to detect, as a fraction of "
                              "image height. Lower = catches running heads / page numbers the "
                              "page crop would otherwise clip. 0 = Vision's default (~0.03).",
                              advanced=True),
        "target_size": _i(0, 0, 2400,
                          "DBnet only: long side (px) of the image the network "
                          "sees. 0 = auto: the image at processing_dpi, kept "
                          "between 960 and 1920 — small enough text (corner "
                          "page numbers) survives. Lower = faster, but folios "
                          "get lost; above ~2400 OpenCV's dnn crashes.",
                          advanced=True),
        "min_contrast": _f(0.5, 0.0, 1.0, 0.05,
                           "Drop pages whose (p95−p5) range UNDER THEIR DETECTION BOXES "
                           "is below this fraction of the max across all merged pages in "
                           "the scan. Well-lit pages > 0.7, dim/shadowed-but-real pages "
                           "~0.6; bleed-through < 0.5. 0 = disabled."),
        "gutter_min_frac": _f(0.02, 0.005, 0.2, 0.005,
                              "XY-cut: minimum vertical whitespace-gutter width (as a "
                              "fraction of page width) to split columns/pages. Below "
                              "this, adjacent boxes stay in one column — so a page "
                              "number flush against the body never spawns its own page.",
                              advanced=True),
        "merge_threshold": _f(0.60, 0.0, 1.5, 0.05,
                              "Auto-merge any adjacent page pair whose mergeability "
                              "score is ≥ this. Lower = merge more aggressively.",
                              advanced=True),
        "merge_gap_weight": _f(0.4, 0.0, 1.0, 0.05,
                               "Weight of gap-proximity in the merge score (vs width imbalance).",
                               advanced=True),
        "merge_width_weight": _f(0.6, 0.0, 1.0, 0.05,
                                 "Weight of width-imbalance in the merge score. Narrow-vs-wide "
                                 "pairs (e.g. page-number column) score higher.",
                                 advanced=True),
        "merge_gap_norm_cap": _f(0.15, 0.01, 0.5, 0.01,
                                 "Cap for gap normalisation (fraction of page extent). Gaps "
                                 "beyond this contribute nothing to the gap-proximity term.",
                                 advanced=True),
    }

    @classmethod
    def inject_step_options(cls, step_opts: dict, args) -> dict:
        """CLI override for max_pages. The pipeline editor sets the
        YAML default; `--max-pages` stomps it at chain-build time."""
        if hasattr(args, "max_pages"):
            step_opts["max_pages"] = args.max_pages
        return step_opts

    name: str = "PageDetector"

    def __init__(self, options: PageOption):
        super().__init__(options)
        from aglaia.processors.layout_backends.factory import LayoutModelUnavailable
        try:
            self.detector = get_backend(getattr(options, "backend", "auto"))
        except LayoutModelUnavailable:
            # No model + auto: pass pages through untouched rather than crop
            # them with the (removed-from-auto) heuristic. The GUI warns and
            # offers the downloader before processing; headless gates on
            # `aglaia --setup`. process() falls through via `if not detector`.
            self.detector = None
        # Apple Vision sensitivity to small text (running heads); harmless on
        # backends that don't expose the attribute.
        if self.detector is not None and hasattr(self.detector, "min_text_height"):
            self.detector.min_text_height = float(getattr(options, "min_text_height", 0.01))
        # DBnet input size; same pattern, only the dbnet backend has it.
        if self.detector is not None and hasattr(self.detector, "target_size"):
            self.detector.target_size = int(getattr(options, "target_size", 0) or 0)
        self.margin_mm = options.margin_mm
        self.roi_margin_mm = options.roi_margin_mm
        self.roi_hull = bool(getattr(options, "roi_hull", True))
        # 1-3 only (#196). A saved 0 meant "no cap": the widest layout left.
        mp = int(options.max_pages)
        self.max_pages = 3 if mp <= 0 else min(mp, 3)
        self.blank_page = str(getattr(options, "blank_page", "delete"))
        self.over_cap = str(getattr(options, "over_cap", "merge"))
        self.rescale_threshold = options.rescale_threshold
        self.processing_dpi = options.processing_dpi
        self.min_contrast = float(getattr(options, "min_contrast", 0.0))
        self.gutter_min_frac = float(getattr(options, "gutter_min_frac", 0.02))
        self.merge_threshold = float(getattr(options, "merge_threshold", 0.60))
        self.merge_gap_weight = float(getattr(options, "merge_gap_weight", 0.4))
        self.merge_width_weight = float(getattr(options, "merge_width_weight", 0.6))
        self.merge_gap_norm_cap = float(getattr(options, "merge_gap_norm_cap", 0.15))
        self.uses_gpu = bool(getattr(self.detector, "uses_gpu", False))

    # Hull dilation is capped at 2 mm all round, even when roi_margin_mm is
    # larger. Ported from iOS (`PageDetector.swift`, user call 2026-07-11):
    # DBnet boxes hug the ink far tighter than Vision's line boxes, so a
    # smaller pad was clipping ascenders/descenders at the hull edge, while a
    # larger one gives back the corner area the hull exists to remove. The
    # rect path keeps the full roi_margin_mm.
    HULL_PAD_MM = 2.0

    @staticmethod
    def _hull_roi(boxes, *, rect, pad: float, crop, clamp_to):
        """Convex hull of the text boxes inside `rect`, dilated by `pad`,
        expressed in the child's (cropped) coordinates.

        The axis-aligned bbox is the wrong ROI shape for a page that isn't
        shot square-on: a text block photographed at an angle, or bent, has
        its corners far outside the printed area, and that is precisely where
        the fingers holding the book — or the facing page, or a dark paper
        edge — show up. (On iOS those corners were observed surviving the
        Wolf wipe.) The hull hugs the text outline instead, so the Binarizer
        erases them.

        Dilation is exact rather than a centroid-outward nudge: growing every
        box by `pad` on all four sides and re-hulling yields
        ``hull(boxes) ⊕ square(pad)`` (the hull of a Minkowski sum is the
        Minkowski sum of the hull), so no vertex is under-padded and sharp
        corners can't blow up the way a miter offset would.

        `clamp_to` is the rect ROI as (x1, y1, x2, y2) in child coords; the
        hull is clamped into it, so this can only ever tighten the ROI.
        Returns `None` when there is too little to hull and the caller should
        keep the rect. Mirrors iOS `PageDetector.swift`'s `hullROI` branch.
        """
        rx1, ry1, rx2, ry2 = rect
        members = [b for b in boxes
                   if rx1 <= (b[0] + b[2]) / 2 <= rx2
                   and ry1 <= (b[1] + b[3]) / 2 <= ry2]
        if len(members) < 3:
            # Under 3 boxes the hull is a segment or a single padded box —
            # no better than the rect, which is already clamped to the image.
            return None
        cx1, cy1 = crop[0], crop[1]
        lo_x, lo_y, hi_x, hi_y = clamp_to
        corners = np.empty((len(members) * 4, 2), dtype=np.float32)
        for i, (bx1, by1, bx2, by2) in enumerate(members):
            # Clamp each box INTO the tight bounds before dilating, so a box
            # poking past them (the horizontal outlier trim, the running-head
            # band) can't drag the hull back out over what was trimmed.
            x0 = max(float(rx1), float(bx1)) - pad
            x1 = min(float(rx2), float(bx2)) + pad
            y0 = max(float(ry1), float(by1)) - pad
            y1 = min(float(ry2), float(by2)) + pad
            corners[i * 4:i * 4 + 4] = (
                (x0, y0), (x1, y0), (x1, y1), (x0, y1),
            )
        hull = cv2.convexHull(corners)
        if hull is None or len(hull) < 3:
            return None
        # cv2's default (clockwise=False, y-up) is clockwise in image
        # coords — the same winding as the rect path's TL,TR,BR,BL, which
        # `cv2.intersectConvexConvex` in `process` relies on.
        pts = hull.reshape(-1, 2).astype(float)
        pts[:, 0] = np.clip(pts[:, 0] - cx1, lo_x, hi_x)
        pts[:, 1] = np.clip(pts[:, 1] - cy1, lo_y, hi_y)
        return pts.tolist()

    def _blank_child(self, parent, rect, suffix, filestem, side):
        """A white page for a blank side of the spread (#196): 1×1 for
        `1px`, the rect's size for `match`. No crop of the scan — the paper
        there carries only bleed-through, which the Binarizer would turn
        into specks."""
        x1, y1, x2, y2 = (int(v) for v in rect)
        w, h = (1, 1) if self.blank_page == "1px" else (x2 - x1, y2 - y1)
        shape = (h, w) + parent.buffer.shape[2:]
        buf = ImageBuffer(
            np.full(shape, 255, dtype=parent.buffer.dtype),
            ImageType.COLOR, dpi=parent.dpi, path=None, parent=parent,
            filestem=filestem, out_dir=parent.out_dir,
            scan_id=parent.scan_id,
            pipeline_version_id=parent.pipeline_version_id,
            branch_label=suffix,
        )
        buf.meta["roi"] = [[0.0, 0.0], [float(w), 0.0],
                           [float(w), float(h)], [0.0, float(h)]]
        buf.meta["blank_page"] = True
        if side is not None:
            buf.meta["page_side"] = side
        buf.meta["parent_crop_xywh"] = [x1, y1, x2 - x1, y2 - y1]
        return buf

    def process(self, input_buf: ImageBuffer) -> ImageBuffer:
        if not self.detector:
             return input_buf

        img_cv = input_buf.buffer
        h_orig, w_orig = img_cv.shape[:2]
        dpi = input_buf.dpi

        # Decision: do we downscale for detection?
        scale = 1.0
        if self.processing_dpi and self.processing_dpi < dpi:
            scale = self.processing_dpi / dpi
            h_proc, w_proc = int(h_orig * scale), int(w_orig * scale)
            img_proc = cv2.resize(img_cv, (w_proc, h_proc), interpolation=cv2.INTER_AREA)
            _work_dpi = float(self.processing_dpi)
        else:
            img_proc = img_cv
            h_proc, w_proc = h_orig, w_orig
            _work_dpi = float(dpi or 0)
        # Stash the working geometry so the chain's op-log size-chain
        # column shows the actual detection resolution (otherwise the
        # middle term collapses to input).
        self.last_stats = {
            "working_wh_dpi": ((w_proc, h_proc), _work_dpi),
        }

        # Detect
        boxes = self.detector.detect(img_proc)
        # Kernel (length, thickness) per box, from a backend that reports
        # them (DBnet); in full-resolution pixels like the boxes.
        kernel_sizes = getattr(self.detector, "kernel_sizes", None)
        if kernel_sizes is not None and len(kernel_sizes) == len(boxes or []):
            kernel_sizes = [(ln / scale, th / scale) for ln, th in kernel_sizes]
        else:
            kernel_sizes = None
        
        # Scale back if needed
        if scale != 1.0 and boxes:
            inv_scale = 1.0 / scale
            scaled_boxes = []
            for (bx1, by1, bx2, by2) in boxes:
                scaled_boxes.append((
                    int(bx1 * inv_scale),
                    int(by1 * inv_scale),
                    int(bx2 * inv_scale),
                    int(by2 * inv_scale)
                ))
            boxes = scaled_boxes

        # The ink extent of each box, for the page bounds, the band and the
        # hull: DBnet's kernels unclipped (`unclip_kernels`). Grouping and the
        # contrast test keep the raw `boxes`. Index-aligned with `boxes`.
        roi_pad = int((self.roi_margin_mm / 25.4) * dpi)
        hull_pad = min(float(roi_pad), (self.HULL_PAD_MM / 25.4) * dpi)
        ink_boxes = unclip_kernels(
            boxes or [],
            ratio=float(getattr(self.detector, "unclip_ratio", 0.0) or 0.0),
            keep=hull_pad, sizes=kernel_sizes, frame_wh=(w_orig, h_orig))

        if self.debug_enabled():
            vis = to_rgb(img_cv).copy() if img_cv.ndim == 2 else img_cv.copy()
            for (bx1, by1, bx2, by2) in (boxes or []):
                cv2.rectangle(vis, (bx1, by1), (bx2, by2), (0, 255, 0), 1)
            cv2.putText(vis, f"boxes={len(boxes or [])} backend={type(self.detector).__name__}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            self.debug_save(vis, "0_raw_boxes", input_buf)

        if not boxes:
            return input_buf

        # Group boxes into pages/columns by vertical whitespace gutters
        # (XY-cut X-projection) — robust to page-number specks that pairwise
        # x-overlap clustering would orphan into their own page.
        pages = xy_cut(boxes, page_w=w_orig,
                       min_gap_frac=self.gutter_min_frac)
        pages.sort(key=lambda b: b[0])

        # Contrast filter — HARD DROP at the page level (post-merge).
        # Metric: (p95 - p5) of the grayscale pixels UNDER THE PAGE'S
        # DETECTION BOXES, normalised by the max across all pages in the
        # scan. Polarity-agnostic. Layouts whose rel_range falls below
        # `min_contrast` are removed before smart_merge runs — kills
        # bleed-through ghosts that would otherwise survive even an
        # absorption-friendly merge pass.
        #
        # Measuring over the page's whole BBOX instead, as this did until
        # 2026-09, made the metric a density proxy: a sparse layout is
        # mostly paper, so p5 lands on paper too and the range collapses
        # however black its ink. It deleted real content on 5 of the 141
        # spreads of the reference book — a title page, two chapter openings
        # and two chronology date columns, scoring 0.12-0.35 — while under the
        # ink metric the worst page of the whole book scores 0.68. A
        # bleed-through ghost is pale WHERE ITS INK IS, which is exactly
        # what the box pixels measure and the bbox pixels dilute.
        if pages and self.min_contrast > 0.0 and len(pages) > 1:
            gray = img_cv if img_cv.ndim == 2 else cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
            rels = ink_contrast(gray, pages, boxes)
            kept = []
            dropped = []
            for (lay, rel) in zip(pages, rels):
                if rel >= self.min_contrast:
                    kept.append(lay)
                else:
                    dropped.append((lay, rel))
            if self.debug_enabled():
                print(f"[PageDetector] min_contrast={self.min_contrast:.2f}  "
                      f"kept={len(kept)} dropped={len(dropped)}  "
                      f"rels={[round(r, 3) for r in rels]}",
                      flush=True)
                vis = to_rgb(img_cv).copy() if img_cv.ndim == 2 else img_cv.copy()
                for lay in kept:
                    lx1, ly1, lx2, ly2 = lay
                    cv2.rectangle(vis, (lx1, ly1), (lx2, ly2), (0, 200, 0), 3)
                for (lay, rel) in dropped:
                    lx1, ly1, lx2, ly2 = lay
                    cv2.rectangle(vis, (lx1, ly1), (lx2, ly2), (0, 0, 220), 3)
                    cv2.putText(vis, f"{rel:.2f}", (lx1 + 6, ly1 + 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 220), 2)
                self.debug_save(vis, "0b_contrast_filter", input_buf)
            pages = kept

        # A hand-drawn layout set REPLACES detection for this page (#118):
        # its bboxes are the pages, in the order the user left them. Checked
        # before the empty guard, so a layout can be added to a page the
        # detector found nothing on — and a layout deleted by hand is not
        # found again on the next run, which is what makes a deletion stick.
        manual_layouts = _manual_layouts_for(input_buf,
                                             frame_wh=(w_orig, h_orig))
        if manual_layouts is not None:
            pages = [r for r in (_poly_bbox_int(poly, w_orig, h_orig)
                                 for poly in manual_layouts) if r is not None]
            if not pages:
                manual_layouts = None

        if not pages:
            return input_buf

        if manual_layouts is not None:
            # No merge, no cap: the set is the user's, exactly as drawn.
            self.last_stats.update({
                "pages": len(pages),
                "merged": 0,
                "manual": True,
                "sizes": [f"{lx2 - lx1}×{ly2 - ly1}"
                          for (lx1, ly1, lx2, ly2) in pages],
            })
        else:
            # Smart merge: score-based, gap + width-imbalance aware.
            # Auto-merges over-split pairs (score ≥ threshold) and forces
            # merges to hit the `max_pages` cap.
            layouts_before = len(pages)
            pages = list(smart_merge(
                pages,
                max_pages=self.max_pages,
                page_w=w_orig, page_h=h_orig,
                threshold=self.merge_threshold,
                gap_weight=self.merge_gap_weight,
                width_weight=self.merge_width_weight,
                gap_norm_cap=self.merge_gap_norm_cap,
                over_cap_strategy=getattr(self, "over_cap", "merge"),
            ))
            # Surface n_layouts, merged count, and sizes through the chain
            # op-log line. Preserve the working_wh_dpi key we stashed before
            # detection so the size chain still renders correctly.
            sizes = [f"{lx2 - lx1}×{ly2 - ly1}"
                     for (lx1, ly1, lx2, ly2) in pages]
            self.last_stats.update({
                "pages": len(pages),
                "merged": max(0, layouts_before - len(pages)),
                "sizes": sizes,
            })
            if self.debug_enabled() and layouts_before != len(pages):
                print(f"[PageDetector] smart_merge: {layouts_before} → {len(pages)} "
                      f"(threshold={self.merge_threshold:.2f}, max={self.max_pages})",
                      flush=True)

        if self.debug_enabled():
            vis = to_rgb(img_cv).copy() if img_cv.ndim == 2 else img_cv.copy()
            for (bx1, by1, bx2, by2) in boxes:
                cv2.rectangle(vis, (bx1, by1), (bx2, by2), (0, 200, 0), 1)
            for i, (lx1, ly1, lx2, ly2) in enumerate(pages):
                cv2.rectangle(vis, (lx1, ly1), (lx2, ly2), (0, 0, 255), 3)
                cv2.putText(vis, chr(ord('A') + i), (lx1 + 6, ly1 + 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            cv2.putText(vis, f"pages={len(pages)} max={self.max_pages}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            self.debug_save(vis, "1_layouts", input_buf)
        
        # Blank pages (#196): detection found fewer pages than the spread
        # holds. Placed by the largest empty area, then sorted in with the
        # rest so suffixes and page_side follow reading order.
        blanks: set = set()
        if (manual_layouts is None and self.blank_page != "delete"
                and self.max_pages > 1):
            blanks = set(blank_slots(pages, frame_w=w_orig,
                                     target=self.max_pages))
            if blanks:
                pages = sorted([*pages, *blanks], key=lambda b: (b[0], b[1]))
                self.last_stats["blank"] = len(blanks)

        margin_px = int((self.margin_mm / 25.4) * dpi)
        base = input_buf.filestem or "capture"

        # 2-page spread detection: exactly two pages arranged side by
        # side (x-centre separation dominates y). Children get a
        # page_side meta ("left"/"right") that PageDewarper's flat_spline
        # model uses to locate the binding (left page → bound on its
        # right edge). Decided from coordinates, NOT page order — the
        # A/B suffix follows list order, which is not guaranteed sorted.
        spread_sides = None
        spread_gutter = None
        if len(pages) == 2:
            (ax1, ay1, ax2, ay2), (bx1, by1, bx2, by2) = pages
            dx = abs((ax1 + ax2) - (bx1 + bx2)) / 2.0
            dy = abs((ay1 + ay2) - (by1 + by2)) / 2.0
            if dx > dy:
                left_first = (ax1 + ax2) <= (bx1 + bx2)
                spread_sides = (("left", "right") if left_first
                                else ("right", "left"))
                # The gutter between the two pages, i.e. where the crease
                # is. It is the SPINE-side bound of both pages, so the gap
                # trim below can stand down on that side (see the loop).
                inner_x = ((ax2, bx1) if left_first else (bx2, ax1))
                spread_gutter = (inner_x[0] + inner_x[1]) / 2.0

        def suffix_generator():
            for i in itertools.count():
                yield chr(ord('A') + i)
        suffixes = suffix_generator()

        # The optical axis's image point (#259): the input frame's centre
        # unless an earlier step already placed it. Uniform resampling and
        # SkewFinder's rotation about the centre keep it there; the crop
        # below moves it off-centre in each child, which is why the keystone's
        # Zhang–He step cannot take the CROP centre for it.
        _pp = input_buf.meta.get("principal_point")
        if _pp:
            _ppx, _ppy = float(_pp[0][0]), float(_pp[0][1])
        else:
            _ppx = input_buf.buffer.shape[1] / 2.0
            _ppy = input_buf.buffer.shape[0] / 2.0

        # Create children buffers
        manual_branches: list[str] = []
        for idx, (lx1, ly1, lx2, ly2) in enumerate(pages):
            suffix = next(suffixes)
            filestem = f"{base}_{suffix}"

            if (lx1, ly1, lx2, ly2) in blanks:
                input_buf.children.append(self._blank_child(
                    input_buf, (lx1, ly1, lx2, ly2), suffix, filestem,
                    spread_sides[idx] if spread_sides else None))
                continue

            # A left page is bound on its RIGHT edge, and vice versa.
            spine_side = None
            if spread_sides is not None and spread_gutter is not None:
                spine_side = "right" if spread_sides[idx] == "left" else "left"
            # Hand-drawn layout: the polygon IS the ROI. None of the
            # text-tightening below applies — the user has already said where
            # the page is, and re-deriving it from the boxes would drag the
            # answer back to what the detector thought.
            hand_poly = (manual_layouts[idx]
                         if manual_layouts is not None
                         and idx < len(manual_layouts) else None)
            inner = [b for b in ink_boxes
                     if lx1 <= (b[0] + b[2]) / 2 <= lx2
                     and ly1 <= (b[1] + b[3]) / 2 <= ly2]
            # The page rect bounds the raw boxes; an unclipped title may
            # reach past it, and the crease clamp must not cut it back.
            ink_x = (min([lx1] + [b[0] for b in inner]),
                     max([lx2] + [b[2] for b in inner]))
            tight_lx1, tight_lx2 = tighten_x(
                inner, rect_x=ink_x,
                spine_side=spine_side, gutter_x=spread_gutter)
            # Extend the vertical extent to include a running head above / a
            # page number below the merged body rect: boxes inside the page's
            # text column (X span) but just outside its Y span. Search a band
            # ± margin_px around the page bbox.
            tight_ly1, tight_ly2 = ly1, ly2
            band_y1 = max(0, ly1 - margin_px)
            band_y2 = min(h_orig, ly2 + margin_px)
            xcol = [b for b in ink_boxes
                    if lx1 <= (b[0] + b[2]) / 2 <= lx2
                    and band_y1 <= (b[1] + b[3]) / 2 <= band_y2]
            if xcol:
                tight_ly1 = min(tight_ly1, min(b[1] for b in xcol))
                tight_ly2 = max(tight_ly2, max(b[3] for b in xcol))
            # A page number the detector has no box for joins the page here,
            # after the grouping, so it can only ever widen this ROI.
            page_boxes = ink_boxes
            if hand_poly is None:
                limits = None
                if spine_side is not None:
                    limits = ((0, spread_gutter) if spine_side == "right"
                              else (spread_gutter, w_orig))
                strays = stray_folios(
                    img_cv, [b for b in inner
                             if tight_lx1 <= (b[0] + b[2]) / 2 <= tight_lx2],
                    dpi=dpi, x_limits=limits)
                if strays:
                    page_boxes = ink_boxes + strays
                    tight_lx1 = min([tight_lx1] + [b[0] for b in strays])
                    tight_ly1 = min([tight_ly1] + [b[1] for b in strays])
                    tight_lx2 = max([tight_lx2] + [b[2] for b in strays])
                    tight_ly2 = max([tight_ly2] + [b[3] for b in strays])
                    self.last_stats["folios"] = (
                        self.last_stats.get("folios", 0) + len(strays))

            # ROI = tight text bbox + roi_margin_mm — the region the Binarizer
            # KEEPS. The crop is the ROI + margin_mm (the masked halo), computed
            # on the EXTENDED ROI, so the ROI is never clamped by the crop:
            # roi_margin_mm directly sets the kept page margin at ANY value,
            # independent of margin_mm.
            roi_lx1 = max(0, tight_lx1 - roi_pad)
            roi_ly1 = max(0, tight_ly1 - roi_pad)
            roi_lx2 = min(w_orig, tight_lx2 + roi_pad)
            roi_ly2 = min(h_orig, tight_ly2 + roi_pad)
            if hand_poly is not None:
                # The polygon's own bbox, unpadded: the ROI is what was drawn,
                # and the crop below still adds margin_mm of masked halo.
                roi_lx1, roi_ly1, roi_lx2, roi_ly2 = lx1, ly1, lx2, ly2

            fx1 = max(0, roi_lx1 - margin_px)
            fy1 = max(0, roi_ly1 - margin_px)
            fx2 = min(w_orig, roi_lx2 + margin_px)
            fy2 = min(h_orig, roi_ly2 + margin_px)
            sub_img = img_cv[fy1:fy2, fx1:fx2]

            roi_x1 = max(0, roi_lx1 - fx1)
            roi_y1 = max(0, roi_ly1 - fy1)
            roi_x2 = min(fx2 - fx1, roi_lx2 - fx1)
            roi_y2 = min(fy2 - fy1, roi_ly2 - fy1)
            child_roi = [
                [float(roi_x1), float(roi_y1)],
                [float(roi_x2), float(roi_y1)],
                [float(roi_x2), float(roi_y2)],
                [float(roi_x1), float(roi_y2)],
            ]
            if hand_poly is not None:
                child_roi = [[float(x) - fx1, float(y) - fy1]
                             for x, y in hand_poly]
            elif self.roi_hull:
                hull = self._hull_roi(
                    page_boxes,
                    rect=(tight_lx1, tight_ly1, tight_lx2, tight_ly2),
                    pad=hull_pad,
                    crop=(fx1, fy1, fx2, fy2),
                    clamp_to=(roi_x1, roi_y1, roi_x2, roi_y2),
                )
                if hull is not None:
                    child_roi = hull
            # Manual ROI (M9 #94): the user's polygon replaces the detected
            # one for this layout. It is keyed by branch label, which only
            # exists once this step has split the spread — so it lands on the
            # SECOND run, exactly as iOS's `ManualOverrides.roi` does. Still
            # clamped into the crop below and intersected with the parent ROI,
            # so a hand-drawn polygon cannot reach outside the child image.
            manual_roi = (None if hand_poly is not None else _manual_roi_for(
                input_buf, suffix, frame_wh=(fx2 - fx1, fy2 - fy1)))
            if manual_roi is not None:
                child_roi = manual_roi
                manual_branches.append(suffix)
            elif hand_poly is not None:
                # The layout set is the newer, coarser instrument: it decides
                # how many branches exist, so it outranks a per-branch `roi`
                # drawn on a crop that may no longer be the same shape.
                manual_branches.append(suffix)
            if parent_roi := input_buf.meta.get("roi"):
                # Intersect text-tight child_roi (in child coords) with
                # parent_roi (translated to child coords). The previous code
                # overwrote child_roi with parent ∩ crop_rect, which clobbered
                # the text-tight padding whenever parent_roi was the
                # SkewFinder-rotated full-image rect (i.e. always).
                parent_in_child = np.array(parent_roi, dtype=np.float32).copy()
                parent_in_child[:, 0] -= fx1
                parent_in_child[:, 1] -= fy1
                child_poly = np.array(child_roi, dtype=np.float32)
                try:
                    ret, intersection = cv2.intersectConvexConvex(
                        child_poly, parent_in_child
                    )
                    if ret > 0 and intersection is not None:
                        child_roi = intersection.reshape(-1, 2).astype(float).tolist()
                except Exception:
                    pass
            
            l_buf = ImageBuffer(
                sub_img,
                ImageType.COLOR,
                dpi=dpi,
                path=None,
                parent=input_buf,
                filestem=filestem,
                out_dir=input_buf.out_dir, # Propagate out_dir preference
                scan_id=input_buf.scan_id,
                pipeline_version_id=input_buf.pipeline_version_id,
                branch_label=suffix,
            )
            
            if child_roi:
                l_buf.meta["roi"] = child_roi

            # Erase masks are in PARENT coordinates; each child takes the ones
            # that fall inside its own crop, translated into child coords. A
            # stamp on the left page is not the right page's problem, and a
            # mask handed to the wrong child would erase a band of unrelated
            # text.
            _parent_erase = _erase.get(input_buf.meta)
            if _parent_erase:
                _shifted = _erase.transform_translate(
                    _parent_erase, -fx1, -fy1)
                _cw, _ch = fx2 - fx1, fy2 - fy1
                for _poly in _shifted:
                    _xs = [q[0] for q in _poly]
                    _ys = [q[1] for q in _poly]
                    # Any overlap at all: a stamp straddling the gutter is
                    # clipped by the fill, not dropped by the hand-off.
                    if (max(_xs) < 0 or min(_xs) > _cw
                            or max(_ys) < 0 or min(_ys) > _ch):
                        continue
                    _erase.add(l_buf.meta, _poly)
            if suffix in manual_branches:
                # Name WHICH instrument drew it: a per-branch `roi` and a
                # hand-drawn layout set are both hand edits, but only one of
                # them explains why the page count changed.
                l_buf.meta.setdefault("manual", []).append(
                    "layouts" if hand_poly is not None else "roi")

            if spread_sides is not None:
                l_buf.meta["page_side"] = spread_sides[idx]

            # Stamp the crop offset/size into parent coords so downstream
            # debug renderers can draw the child's bbox on the parent
            # (full deskewed) image — otherwise we lose the spatial
            # context once the buffer is cropped.
            l_buf.meta["parent_crop_xywh"] = [
                int(fx1), int(fy1),
                int(fx2 - fx1), int(fy2 - fy1),
            ]
            l_buf.meta["principal_point"] = [[_ppx - fx1, _ppy - fy1]]
            # The camera distance is the same for both pages (#391).
            for key in ("camera_distance_mm", "camera_distance_measured"):
                if key in input_buf.meta:
                    l_buf.meta[key] = input_buf.meta[key]

            # NOTE: We do NOT write here; the chain owns persistence.
            input_buf.children.append(l_buf)
            
        return input_buf.children if input_buf.children else [input_buf]
