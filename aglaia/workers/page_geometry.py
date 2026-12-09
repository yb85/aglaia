# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""PDF page geometry — "Match page size" (#225).

A book exported page by page has pages of every size: each image is cropped
to its own page. With match page size, every non-excluded page gets ONE
MediaBox, ``W × H`` = the largest width and the largest height over those
pages (taken independently), and the image is drawn at its own physical size
at an offset inside it. No pixel is added: the image XObject is the same, only
the ``cm`` matrix that places it changes.

Pure: no Qt, no PDF. The builders in `pdf_export` ask `place()` where each
image goes; `inject_ocr_layer` reads the placement back from the page's
content stream, so the text layer follows the image wherever it went.

Page labels are the ones the GUI shows: the scan number ("Scan 011") and,
when the scan was split, the page letter of its branch ("A", "B") — so
``11a`` is page A of scan 11, ``11`` every page of scan 11.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Sequence

VALIGNS = ("auto", "top", "center", "bottom")
HALIGNS = ("left", "center", "right")


class ExcludeListError(ValueError):
    """The exclude list does not parse, or names a page that is not exported."""


@dataclass(frozen=True)
class MatchPageSize:
    """The user's choice. ``exclude`` is the raw list (``"11a, 22, 40b-45a"``)."""
    exclude: str = ""
    valign: str = "auto"
    halign: str = "center"

    def __post_init__(self) -> None:
        if self.valign not in VALIGNS:
            raise ValueError(f"valign must be one of {VALIGNS}, not {self.valign!r}")
        if self.halign not in HALIGNS:
            raise ValueError(f"halign must be one of {HALIGNS}, not {self.halign!r}")
        parse_exclude(self.exclude)        # syntax check up front


@dataclass(frozen=True)
class Label:
    scan: int
    page: Optional[str] = None       # upper-case branch letter, None = whole scan

    def __str__(self) -> str:
        return f"{self.scan}{(self.page or '').lower()}"


_LABEL = re.compile(r"^(\d+)([A-Za-z]?)$")


def _label(tok: str, entry: str) -> Label:
    m = _LABEL.match(tok.strip())
    if not m:
        raise ExcludeListError(f"not a page label: {entry.strip()!r}")
    return Label(int(m.group(1)), m.group(2).upper() or None)


def parse_exclude(text: str) -> list[tuple[Label, Label]]:
    """``"11a, 22, 40b-45a"`` → ``[(11A, 11A), (22, 22), (40B, 45A)]``.

    Entries are comma-separated, spaces ignored; an entry is a label or an
    inclusive range ``x-y`` (in reading order, resolved by `resolve_exclude`).
    Raises `ExcludeListError` on anything else."""
    out: list[tuple[Label, Label]] = []
    for entry in (text or "").split(","):
        if not entry.strip():
            continue
        parts = entry.split("-")
        if len(parts) == 1:
            lab = _label(parts[0], entry)
            out.append((lab, lab))
        elif len(parts) == 2:
            out.append((_label(parts[0], entry), _label(parts[1], entry)))
        else:
            raise ExcludeListError(f"not a page range: {entry.strip()!r}")
    return out


def _matches(lab: Label, key: tuple[int, str]) -> bool:
    scan, branch = key
    if scan != lab.scan:
        return False
    return lab.page is None or (branch or "").upper() == lab.page


def resolve_exclude(text: str, keys: Sequence[tuple[int, str]]) -> set[int]:
    """Indices into `keys` (``(scan_idx, branch_path)`` per page, in reading
    order) that the exclude list names. A range runs from the first page its
    start names to the last page its end names. A label that names no page
    is an error: it is almost always a typo, and silently ignoring it would
    resize the very plate the user meant to keep."""
    out: set[int] = set()
    for lo, hi in parse_exclude(text):
        starts = [i for i, k in enumerate(keys) if _matches(lo, k)]
        ends = [i for i, k in enumerate(keys) if _matches(hi, k)]
        if not starts:
            raise ExcludeListError(f"no exported page {lo}")
        if not ends:
            raise ExcludeListError(f"no exported page {hi}")
        a, b = starts[0], ends[-1]
        if a > b:
            raise ExcludeListError(f"range {lo}-{hi} runs backwards")
        out.update(range(a, b + 1))
    return out


@dataclass(frozen=True)
class Placement:
    """A page's MediaBox (``page_w × page_h``) and where its image sits in it
    (``x, y`` = lower-left corner, PDF points, y up)."""
    page_w: float
    page_h: float
    x: float = 0.0
    y: float = 0.0


@dataclass
class Layout:
    """What a builder needs: the choice, resolved to page indices.

    ``excluded`` holds indices into the builder's ``rows``."""
    valign: str = "center"
    halign: str = "center"
    excluded: set[int] = field(default_factory=set)
    #: valign=auto (#226): row index → text box ``(top, bottom)`` as fractions
    #: of the image height, from its top. Missing = no text found.
    text_boxes: dict[int, tuple[float, float]] = field(default_factory=dict)
    #: valign=auto: row index → where the page's text started in the scan it
    #: was cut from, in points (the page detector's crop). Missing = unknown.
    scan_tops: dict[int, float] = field(default_factory=dict)
    #: filled by `place` for valign=auto: what the heuristic decided.
    summary: str = ""


def _gap(free: float, how: str) -> float:
    if how in ("top", "left"):
        return 0.0
    if how in ("bottom", "right"):
        return free
    return free / 2.0


def place(sizes: Sequence[tuple[int, float, float]],
          layout: Optional[Layout]) -> list[Placement]:
    """One `Placement` per ``(row_index, w_pt, h_pt)`` in `sizes`.

    Without a layout every page is its own image's size, image at the origin —
    the export as it always was. With one, non-excluded pages share
    ``W = max w``, ``H = max h`` and the image is aligned inside; excluded
    pages keep their own size."""
    if layout is None:
        return [Placement(w, h) for _, w, h in sizes]
    kept = [(i, w, h) for i, w, h in sizes if i not in layout.excluded]
    if not kept:
        return [Placement(w, h) for _, w, h in sizes]
    W = max(w for _, w, _ in kept)
    H = max(h for _, _, h in kept)
    tops: dict[int, float] = {}
    if layout.valign == "auto":
        tops = _auto_tops(kept, H, layout)
    out: list[Placement] = []
    for i, w, h in sizes:
        if i in layout.excluded:
            out.append(Placement(w, h))
            continue
        x = _gap(W - w, layout.halign)
        top = tops[i] if i in tops else _gap(H - h, layout.valign)
        out.append(Placement(W, H, x, H - h - top))
    return out


def _auto_tops(kept: Sequence[tuple[int, float, float]], H: float,
               layout: Layout) -> dict[int, float]:
    """valign=auto: the text-block heuristic (`page_auto_align`, #226) over
    the non-excluded pages, in reading order."""
    from aglaia.workers.page_auto_align import PageText, plan_vertical_offsets
    pages = []
    for i, _w, h in kept:
        box = layout.text_boxes.get(i)
        if box is None:
            pages.append(PageText(h))
            continue
        top = box[0] * h
        st = layout.scan_tops.get(i)
        pages.append(PageText(h, top, box[1] * h,
                              None if st is None else st - top))
    plan = plan_vertical_offsets(pages, H)
    layout.summary = plan.summary()
    return {i: g for (i, _w, _h), g in zip(kept, plan.offsets)}

