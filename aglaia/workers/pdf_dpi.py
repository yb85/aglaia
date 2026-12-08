# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Automatic DPI estimate for a scanned page, from its body-text x-height (#219).

A scanned PDF often places its page images in a box sized from a producer
default (72 or 96 points per pixel), so the box says nothing about the paper.
This module guesses the true density from the pixels alone:

1. binarize (Otsu, text dark), take the connected components;
2. the **mode** of their heights, on a log-scale histogram, is the dominant
   lowercase **x-height** in px. The bounds are scale-free: specks are dropped
   relative to the tall end of the height distribution, and the band kept
   around the mode is a ratio of the mode — never an absolute pixel size,
   which would assume the DPI being estimated (so not
   `text_metrics.cc_bounds(dpi)`);
3. body text is assumed set in **11 pt** with an x-height of **0.47 em**
   (≈ 1.82 mm), so ``D = xh_px / (0.47 × 11 / 72)``.

It is a rough estimate: **±20 %** on real books (fonts differ in x-height,
books in body size), enough to replace a 72/96 dpi default, not a calibration.

Page choice: start from the page in the middle of the book, walk outward
alternately (middle+1, middle−1, middle+2, …), and keep a page only when its
**text zone** — the bounding box of the components inside the x-height band —
covers at least half of the page. Plates, blanks and chapter openings are
skipped. At most `MAX_EXAMINED` pages are looked at; the result is the median
over up to `WANT_PAGES` qualifying pages, or ``None`` when none qualifies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterator, Optional

import cv2
import numpy as np

#: Assumed body text: 11 pt, x-height 0.47 em.
BODY_PT = 11.0
XHEIGHT_EM = 0.47
#: x-height in inches under that assumption.
XHEIGHT_IN = XHEIGHT_EM * BODY_PT / 72.0

#: A page's text zone must cover this share of the page to count.
MIN_TEXT_ZONE = 0.5
#: Fewer x-height-band components than this and the page is not text.
MIN_COMPONENTS = 80
#: Pages to median over, and the cap on pages examined.
WANT_PAGES = 5
MAX_EXAMINED = 15

#: Log-histogram bin width (≈ 4 % per bin).
_LOG_BIN = 0.04
#: Components kept around the mode, as ratios of it.
_BAND = (0.8, 1.25)
#: A component shorter than this share of the 90th-percentile height is a
#: speck (dot, comma, noise); the 90th percentile sits near ascender height.
_SPECK_FRAC = 0.35


@dataclass
class PageEstimate:
    """One page's reading."""
    xheight_px: float
    dpi: float
    n_components: int
    text_zone: float  # share of the page covered by the text zone, 0–1


@dataclass
class DpiEstimate:
    """The book's estimate: median over the qualifying pages."""
    dpi: float
    #: 0–1. Falls with the spread across pages and with few components.
    confidence: float
    #: Page indices (0-based) that qualified, in examination order.
    pages: list[int] = field(default_factory=list)
    per_page: list[PageEstimate] = field(default_factory=list)

    @property
    def spread(self) -> float:
        """Relative spread across pages (max − min) / median; 0 for one page."""
        ds = [p.dpi for p in self.per_page]
        return (max(ds) - min(ds)) / self.dpi if len(ds) > 1 else 0.0


def _binarize(img: np.ndarray) -> np.ndarray:
    """uint8 mask, 255 = ink."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask


def _mode_height(h: np.ndarray) -> Optional[float]:
    """Mode of `h` on a log histogram, refined to the median of its bin and
    the two neighbours."""
    if h.size == 0:
        return None
    lh = np.log(h.astype(np.float64))
    lo, hi = lh.min(), lh.max() + _LOG_BIN
    bins = np.arange(lo, hi + _LOG_BIN, _LOG_BIN)
    counts, edges = np.histogram(lh, bins=bins)
    if counts.size == 0:
        return None
    # Light smoothing so one lucky bin does not beat a broad peak.
    smooth = np.convolve(counts, [1, 2, 1], mode="same")
    k = int(np.argmax(smooth))
    a, b = edges[max(k - 1, 0)], edges[min(k + 2, len(edges) - 1)]
    sel = lh[(lh >= a) & (lh < b)]
    return float(np.exp(np.median(sel))) if sel.size else None


def estimate_page(img: np.ndarray) -> Optional[PageEstimate]:
    """x-height reading for one page image (native pixels), or ``None`` when
    the page has too little text or its text zone covers under half of it."""
    mask = _binarize(img)
    H, W = mask.shape[:2]
    n, _labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    st = stats[1:]
    w = st[:, cv2.CC_STAT_WIDTH]
    h = st[:, cv2.CC_STAT_HEIGHT]
    # Ink covering a large part of the page (a border, a plate, a shadow) is
    # not a glyph whatever the scale.
    keep = (h >= 2) & (w >= 1) & (h < H / 8) & (w < W / 8)
    if keep.sum() < MIN_COMPONENTS:
        return None
    hk = h[keep]
    p90 = float(np.percentile(hk, 90))
    keep &= h >= _SPECK_FRAC * p90
    xh = _mode_height(h[keep])
    if xh is None:
        return None
    band = keep & (h >= _BAND[0] * xh) & (h <= _BAND[1] * xh)
    nb = int(band.sum())
    if nb < MIN_COMPONENTS:
        return None
    # Refine on the band itself.
    xh = float(np.median(h[band]))
    # Text zone: bounding box of the components in the band.
    x0 = st[band, cv2.CC_STAT_LEFT].min()
    y0 = st[band, cv2.CC_STAT_TOP].min()
    x1 = (st[band, cv2.CC_STAT_LEFT] + w[band]).max()
    y1 = (st[band, cv2.CC_STAT_TOP] + h[band]).max()
    zone = float((x1 - x0) * (y1 - y0)) / float(H * W)
    if zone < MIN_TEXT_ZONE:
        return None
    return PageEstimate(xheight_px=xh, dpi=xh / XHEIGHT_IN,
                        n_components=nb, text_zone=zone)


def middle_out(n_pages: int, cap: int = MAX_EXAMINED) -> Iterator[int]:
    """Page indices from the middle outward: m, m+1, m−1, m+2, … (≤ `cap`)."""
    if n_pages <= 0:
        return
    m = n_pages // 2
    out = 0
    step = 0
    while out < cap and step <= n_pages:
        for i in ((m,) if step == 0 else (m + step, m - step)):
            if 0 <= i < n_pages and out < cap:
                out += 1
                yield i
        step += 1


def estimate_pages(n_pages: int, render: Callable[[int], np.ndarray], *,
                   want: int = WANT_PAGES, cap: int = MAX_EXAMINED
                   ) -> Optional[DpiEstimate]:
    """Estimate over a book of `n_pages`, rendering page `i` (native pixels)
    with `render(i)`. Walks `middle_out`, stops at `want` qualifying pages."""
    found: list[tuple[int, PageEstimate]] = []
    for i in middle_out(n_pages, cap):
        try:
            est = estimate_page(render(i))
        except Exception:  # noqa: BLE001 — one unreadable page, not a dead estimate
            est = None
        if est is not None:
            found.append((i, est))
            if len(found) >= want:
                break
    return combine([e for _, e in found], [i for i, _ in found])


def combine(per_page: list[PageEstimate], pages: Optional[list[int]] = None
            ) -> Optional[DpiEstimate]:
    """Median over page readings, with a confidence in 0–1."""
    if not per_page:
        return None
    ds = np.array([p.dpi for p in per_page], dtype=np.float64)
    med = float(np.median(ds))
    spread = float((ds.max() - ds.min()) / med) if len(ds) > 1 else 0.0
    n_comp = sum(p.n_components for p in per_page)
    conf = (min(1.0, n_comp / 1500.0)
            * max(0.0, 1.0 - spread / 0.4)
            * min(1.0, 0.5 + 0.1 * len(per_page)))
    return DpiEstimate(dpi=med, confidence=round(conf, 2),
                       pages=list(pages or []), per_page=list(per_page))


def first_qualifying_page(n_pages: int, render: Callable[[int], np.ndarray], *,
                          cap: int = MAX_EXAMINED) -> int:
    """The page the measuring dialog opens on: the first page `middle_out`
    finds with enough text, else the middle page."""
    for i in middle_out(n_pages, cap):
        try:
            if estimate_page(render(i)) is not None:
                return i
        except Exception:  # noqa: BLE001
            continue
    return max(0, n_pages // 2)
