# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Vertical placement "auto" for match page size (#226).

A heuristic, not a measurement: line the text blocks up from page to page.

Per page the input is the image height, the text box's top and bottom
measured from the image's top (PDF points), and — when the page was cut out
of a scan by the page detector — where its text started in that scan
(`PageText.origin`). The output is, per page, the gap from the PDF page's
top to the image's top.

1. **Classify** each page against the book's typical full text height ``Hf``
   (75th percentile of the text heights): *empty* (no text box, or one under
   2 % of the page high), *full* (height ≥ 0.85 · Hf); the rest is judged
   against the local top reference — *chapter head* when the text starts
   well below it (> max(0.10 · Hf, 3 · tol)), *short* when it starts at it
   (within 3 · tol), else *unknown*. This step runs in the **scan frame**
   when most pages know their origin: the page detector cuts each page to
   its text, so in its own image every page starts at the top and only the
   scan can tell a chapter head from a short page.
2. **Top reference**, in the image frame: the text tops of full + short
   pages as a piecewise-constant series over the reading order
   (`fit_runs`). A value further than ``tol`` from its run is an outlier; a
   run ends only when `SUSTAIN` consecutive values agree on a new level —
   the book moved.
3. **Magnets**: full / short pages put the RUN's top (not their own,
   possibly noisy, top) on one output line ``T``. Pages that start low
   sit on a magnetic grid: when their text ends where a full page's does
   (within the margin of step 1) their bottom goes on the output bottom line
   if it is stable (most full pages end within ``tol`` of it), else they keep
   the run's offset plus, in the scan frame, the drop they had on paper; when
   it ends early (a title page) their centre goes to the nearest quarter of
   the full text block (`CENTRE_MAGNETS`). Empty / unknown pages copy a
   neighbour's offset — the next page first (the book usually does not move
   between two shots; if it moved before this page it probably did not move
   after it), then the previous.
4. The image never leaves the page: the gap is clamped to ``[0, H − h]``. A
   page clamped by more than `FALLBACK_FRAC` of ``H`` is centred instead.

Why the scan frame only classifies: the crop's position in the scan jitters
by a few mm between facing pages (perspective, dewarp), measured at 4 mm IQR
on a real book against 0.2 mm for the image-frame tops. Placing by it would
visibly shake the text from page to page.

Pure: no Qt, no PDF, no image. `text_box_from_ocr` / `text_box_from_ink`
measure the input; `page_geometry.place` uses the output.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Optional, Sequence

#: Run tolerance, as a fraction of the median page height (≈ 3 mm on a 25 cm
#: page): detection jitter stays inside, a real book move does not.
TOL_FRAC = 0.012
TOL_MIN = 4.0          # in input units (PDF points): never tighter than this
#: Consecutive values that must agree before a new run starts.
SUSTAIN = 3
#: Text box under this fraction of the page height = no text (specks).
EMPTY_FRAC = 0.02
#: Full page: text height ≥ this × the typical full height.
FULL_FRAC = 0.85
#: Chapter head: text starts this far (× Hf) below the local top reference.
HEAD_FRAC = 0.10
#: A clamp larger than this × H falls back to centring the page.
FALLBACK_FRAC = 0.05
#: Where the CENTRE of a block that touches neither the top nor the foot may
#: sit, as fractions of the full text block: it goes to the nearest.
CENTRE_MAGNETS = (0.25, 0.50, 0.75)


@dataclass(frozen=True)
class PageText:
    """One page: image height and text box (top, bottom from the image top),
    ``None`` when there is no text at all.

    ``origin``, when known, is where the page's TEXT TOP sat in the frame the
    page was cut from (the scan, after the page detector's crop) minus
    ``top``, i.e. the image's top in that frame. Pages cut tight to their
    text all start at the image top, so the image frame alone cannot tell a
    chapter head from a short page; the scan frame can, and it is the frame
    in which "the book did not move" means "the value did not change"."""
    height: float
    top: Optional[float] = None
    bottom: Optional[float] = None
    origin: Optional[float] = None


@dataclass
class Run:
    start: int           # first index (into the fitted series' pages)
    end: int             # last index, inclusive
    value: float


@dataclass
class VerticalPlan:
    offsets: list[float]                       # gap page top → image top
    classes: list[str]                         # full|short|chapter|empty|unknown
    runs: list[Run] = field(default_factory=list)   # top runs, page indices
    bottom: Optional[float] = None             # output bottom line, if stable
    clamped: int = 0
    fallback: int = 0
    frame: str = "image"                       # "scan" when origins were used

    def summary(self) -> str:
        counts: dict[str, int] = {}
        for c in self.classes:
            counts[c] = counts.get(c, 0) + 1
        runs = ", ".join(f"p{r.start + 1}-{r.end + 1}@{r.value:.1f}"
                         for r in self.runs) or "none"
        cls = " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        return (f"auto valign (classified in the {self.frame} frame): "
                f"{len(self.runs)} top run(s) "
                f"[{runs}]; {cls}; "
                f"bottom {'stable' if self.bottom is not None else 'unused'}; "
                f"clamped {self.clamped}, centred {self.fallback}")


def fit_runs(series: Sequence[tuple[int, float]], tol: float,
             sustain: int = SUSTAIN) -> list[Run]:
    """Piecewise-constant fit of ``[(page_index, value), …]`` (reading order).

    A run's level is the median of its members. A value within ``tol`` joins
    the current run; one that does not is held as a candidate outlier. When
    the last `sustain` held values agree (within ``tol`` of their median) the
    book moved: a new run starts at the first of them; held values before
    them are outliers. A value that matches the current run again drops the
    held ones as outliers. Runs span page indices, outliers included, so
    every page between two members belongs to their run.

    A trailing group shorter than `sustain` that agrees starts its own run
    (a move in the last pages); one-member runs are folded into a neighbour."""
    if not series:
        return []
    runs: list[tuple[list[int], list[float]]] = [([series[0][0]],
                                                  [series[0][1]])]
    held: list[tuple[int, float]] = []
    for idx, v in series[1:]:
        cur_idx, cur_vals = runs[-1]
        if abs(v - statistics.median(cur_vals)) <= tol:
            cur_idx.append(idx)
            cur_vals.append(v)
            held = []
            continue
        held.append((idx, v))
        tail = held[-sustain:]
        if len(tail) == sustain:
            med = statistics.median(t[1] for t in tail)
            if all(abs(t[1] - med) <= tol for t in tail):
                runs.append(([t[0] for t in tail], [t[1] for t in tail]))
                held = []
    if len(held) >= 2:
        med = statistics.median(t[1] for t in held)
        if all(abs(t[1] - med) <= tol for t in held):
            runs.append(([t[0] for t in held], [t[1] for t in held]))
    # A one-member run (an outlier that opened the series) joins the next run.
    merged: list[tuple[list[int], list[float]]] = []
    for i, (ids, vals) in enumerate(runs):
        if len(vals) == 1 and len(runs) > 1:
            if i + 1 < len(runs):
                runs[i + 1][0].insert(0, ids[0])     # page only, not the value
                continue
            if merged:
                merged[-1][0].append(ids[0])
                continue
        merged.append((ids, vals))
    out: list[Run] = []
    for ids, vals in merged:
        out.append(Run(min(ids), max(ids), statistics.median(vals)))
    return out


def _run_at(runs: Sequence[Run], i: int) -> Optional[Run]:
    """The run covering page `i`, else the nearest one (the next preferred)."""
    if not runs:
        return None
    for r in runs:
        if r.start <= i <= r.end:
            return r
    after = [r for r in runs if r.start > i]
    before = [r for r in runs if r.end < i]
    nxt = min(after, key=lambda r: r.start) if after else None
    prv = max(before, key=lambda r: r.end) if before else None
    if nxt and prv:
        return nxt if (nxt.start - i) <= (i - prv.end) else prv
    return nxt or prv


def classify(pages: Sequence[PageText], pos: Sequence[Optional[float]],
             runs: Sequence[Run], tol: float) -> list[str]:
    """Page classes. ``pos[i]`` = page i's text top in the fitted frame
    (None = not placeable in it); `runs` = top runs fitted on full pages."""
    heights = [p.bottom - p.top for p in pages
               if p.top is not None and p.bottom is not None]
    hf = _percentile(heights, 0.75) if heights else 0.0
    out: list[str] = []
    for i, p in enumerate(pages):
        if p.top is None or p.bottom is None or \
                (p.bottom - p.top) < EMPTY_FRAC * p.height:
            out.append("empty")
            continue
        if (p.bottom - p.top) >= FULL_FRAC * hf:
            out.append("full")
            continue
        r = _run_at(runs, i)
        if r is None or pos[i] is None:
            out.append("unknown")
        elif pos[i] > r.value + max(HEAD_FRAC * hf, 3 * tol):
            out.append("chapter")
        elif abs(pos[i] - r.value) <= 3 * tol:
            out.append("short")
        else:
            out.append("unknown")
    return out


def _percentile(vals: Sequence[float], q: float) -> float:
    s = sorted(vals)
    return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))]


def plan_vertical_offsets(pages: Sequence[PageText],
                          page_h: float) -> VerticalPlan:
    """Per page, the gap from the top of a ``page_h``-high PDF page to the top
    of its image. See the module docstring for the method."""
    n = len(pages)
    if n == 0:
        return VerticalPlan([], [])
    tol = max(TOL_MIN, TOL_FRAC * statistics.median(p.height for p in pages))
    has_text = [p.top is not None and p.bottom is not None
                and (p.bottom - p.top) >= EMPTY_FRAC * p.height for p in pages]
    heights = [p.bottom - p.top for p, t in zip(pages, has_text) if t]
    hf = _percentile(heights, 0.75) if heights else 0.0
    is_full = [t and (p.bottom - p.top) >= FULL_FRAC * hf
               for p, t in zip(pages, has_text)]

    # Classify in the scan frame when most pages know where they were cut
    # from: a page cut tight to its text always starts at its image top, so
    # only the scan can say it started half-way down the paper.
    with_origin = sum(1 for p, t in zip(pages, has_text)
                      if t and p.origin is not None)
    scan = with_origin > 0 and with_origin >= 0.5 * sum(has_text)
    if scan:
        cpos = [(p.origin + p.top) if t and p.origin is not None else None
                for p, t in zip(pages, has_text)]
    else:
        cpos = [p.top if t else None for p, t in zip(pages, has_text)]
    crun = fit_runs([(i, cpos[i]) for i in range(n)
                     if is_full[i] and cpos[i] is not None], tol)
    classes = classify(pages, cpos, crun, tol)

    # Place in the image frame: the top reference over full + short pages.
    top_series = [(i, pages[i].top) for i in range(n)
                  if classes[i] in ("full", "short")]
    runs = fit_runs(top_series, tol)
    frame = "scan" if scan else "image"
    centre = [(page_h - p.height) / 2.0 for p in pages]
    if not runs:
        return VerticalPlan(centre, classes, frame=frame)

    # One output line T: where the run's top lands when its page is centred,
    # median over the anchored pages — the typical page stays centred and the
    # rest line up on it. Not "the line most pages can reach": one page as
    # tall as the book (a mis-crop, a plate left in) would pin every text
    # block to the top. A page that cannot reach T is clamped or centred.
    anchored = [i for i, _ in top_series]
    level = {i: _run_at(runs, i).value for i in range(n)}   # type: ignore[union-attr]
    T = statistics.median(centre[i] + level[i] for i in anchored)

    # Full / short: the RUN's top on T, not the page's own (maybe noisy) top.
    gap: list[Optional[float]] = [None] * n
    for i in anchored:
        gap[i] = T - level[i]

    # Bottom line: output-frame bottoms of full pages, once placed by the top.
    outs = [gap[i] + pages[i].bottom for i in range(n)   # type: ignore[operator]
            if classes[i] == "full"]
    bottom = None
    if len(outs) >= SUSTAIN:
        med = statistics.median(outs)
        close = sum(1 for b in outs if abs(b - med) <= tol)
        if close >= 0.6 * len(outs):          # stable: most pages agree
            bottom = med

    # Pages that start low sit on a magnetic grid. Text that runs down to the
    # foot of a full page (a chapter opening) goes to the bottom line — or,
    # without a stable one, keeps the run's offset plus the drop it had on
    # paper. Text that ends early (a title page) has its centre pulled to the
    # nearest of CENTRE_MAGNETS, so a book's title pages all agree.
    for i in range(n):
        if classes[i] != "chapter":
            continue
        p = pages[i]
        r = _run_at(crun, i)
        assert r is not None and cpos[i] is not None      # else not "chapter"
        drop, block = cpos[i] - r.value, p.bottom - p.top  # type: ignore[operator]
        if drop + block >= hf - max(HEAD_FRAC * hf, 3 * tol):
            if bottom is not None:
                gap[i] = bottom - p.bottom                # type: ignore[operator]
            else:
                gap[i] = T - level[i] + (drop if scan else 0.0)
            continue
        centre_frac = (drop + block / 2.0) / hf
        magnet = min(CENTRE_MAGNETS, key=lambda m: abs(m - centre_frac))
        gap[i] = T + magnet * hf - block / 2.0 - p.top    # type: ignore[operator]

    # Empty / unknown: a neighbour's offset, the next decided page first
    # (the book seldom moves between two shots), else the previous one.
    decided = [g is not None for g in gap]
    for i in range(n):
        if decided[i]:
            continue
        j = next((j for j in range(i + 1, n) if decided[j]), None)
        if j is None:
            j = next((j for j in range(i - 1, -1, -1) if decided[j]), None)
        gap[i] = gap[j] if j is not None else centre[i]

    clamped = fallback = 0
    offsets: list[float] = []
    for i, p in enumerate(pages):
        g = float(gap[i])                      # type: ignore[arg-type]
        hi = max(0.0, page_h - p.height)
        c = min(max(g, 0.0), hi)
        if abs(c - g) > FALLBACK_FRAC * page_h:
            c = centre[i]
            fallback += 1
        elif abs(c - g) > 1e-6:
            clamped += 1
        offsets.append(c)
    return VerticalPlan(offsets, classes, runs, bottom, clamped, fallback,
                        frame=frame)


# ── measuring the text box ──────────────────────────────────────────

def text_box_from_ocr(ocr: dict) -> Optional[tuple[float, float]]:
    """``(top, bottom)`` as fractions of the page height, from the OCR line
    boxes — the union of every line with at least two visible characters.
    None when the OCR has no usable geometry (a whole-page Mistral line with
    no blocks)."""
    from aglaia.workers.pdf_export import ocr_page_frame, ocr_text_lines
    pw, ph = ocr_page_frame(ocr)
    if pw <= 0 or ph <= 0:
        return None
    lines = [ln for ln in (ocr.get("lines") or []) if ln.get("bbox")]
    blocks = ((ocr.get("meta") or {}).get("mistral_page") or {}).get("blocks")
    if not blocks and len(lines) == 1:
        x0, y0, x1, y1 = (float(v) for v in lines[0]["bbox"])
        if (x1 - x0) >= 0.9 * pw and (y1 - y0) >= 0.9 * ph:
            return None                 # one whole-page "line": no geometry
    boxes = [b for t, b in ocr_text_lines(ocr) if len(t.strip()) >= 2]
    boxes = [b for b in boxes if (b[3] - b[1]) < 0.9 * ph]
    if not boxes:
        return None
    top = max(0.0, min(b[1] for b in boxes) / ph)
    bottom = min(1.0, max(b[3] for b in boxes) / ph)
    return (top, bottom) if bottom > top else None


def text_box_from_ink(blob: bytes) -> Optional[tuple[float, float]]:
    """``(top, bottom)`` as fractions of the image height, from a binarised
    ink mask with specks removed and a 3 % border ignored (scan edges and
    page shadows are dark, not text). None when there is no ink."""
    import io

    import numpy as np
    from PIL import Image
    from scipy import ndimage

    im = Image.open(io.BytesIO(blob))
    im.draft("L", (600, 600))                  # JPEG: decode at reduced size
    im = im.convert("L")
    if im.height > 600:
        im = im.resize((max(1, im.width * 600 // im.height), 600))
    a = np.asarray(im)
    h, w = a.shape
    ink = a < 110
    by, bx = max(1, int(0.03 * h)), max(1, int(0.03 * w))
    ink[:by, :] = ink[-by:, :] = False
    ink[:, :bx] = ink[:, -bx:] = False
    ink = ndimage.binary_opening(ink, structure=np.ones((2, 2), bool))
    rows = np.flatnonzero(ink.sum(axis=1) >= max(2, int(0.01 * w)))
    if rows.size < 2:
        return None
    return float(rows[0]) / h, float(rows[-1] + 1) / h
