# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Real text lines inside an OCR block, measured on the page image (#238).

Mistral returns one box per paragraph, not lines. The PDF text layer used to
invent the lines (an even re-wrap, each line the full block width), so the
selectable words did not sit on the printed ones. Here the page image decides:

1. inside the block, a horizontal ink projection gives the line **bands**
   (count, top, bottom);
2. each band's leftmost / rightmost ink gives the line's **x-range** — a short
   last line or an indent gets a short box;
3. the block's words go to the lines **in proportion to each line's ink
   width**, cumulatively, so a break is off by about one word at most on
   justified text.

Pure numpy; `None` when the profile cannot be read (no ink, one smear), and the
caller falls back to its estimate.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

#: A row is text when this fraction of the block width carries ink.
_ROW_INK = 0.01
#: Bands thinner than this × the median band are accents / specks: merged.
_THIN = 0.4
#: Bands taller than this × the median are touching lines: split.
_TALL = 1.7


def _ink(gray: np.ndarray) -> np.ndarray:
    """Boolean ink mask: Otsu on the crop, never above mid-grey."""
    g = gray.astype(np.uint8)
    hist = np.bincount(g.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return np.zeros_like(g, dtype=bool)
    p = hist / total
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    denom = omega * (1.0 - omega)
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = np.where(denom > 0, (mu[-1] * omega - mu) ** 2 / denom, 0.0)
    t = int(np.argmax(sb))
    return g <= min(t, 160)


def find_bands(ink: np.ndarray) -> list[tuple[int, int]]:
    """`[(top, bottom_exclusive), …]` text-line bands of an ink mask."""
    h, w = ink.shape
    if h == 0 or w == 0:
        return []
    rows = ink.sum(axis=1) > max(1, _ROW_INK * w)
    bands: list[list[int]] = []
    y = 0
    while y < h:
        if rows[y]:
            y0 = y
            while y < h and rows[y]:
                y += 1
            bands.append([y0, y])
        else:
            y += 1
    if not bands:
        return []
    med = float(np.median([b - a for a, b in bands]))
    # Thin bands (an accent row, a dot) join their nearest neighbour.
    merged = True
    while merged and len(bands) > 1:
        merged = False
        for k, (a, b) in enumerate(bands):
            if b - a < _THIN * med:
                if k == 0:
                    j = 1
                elif k == len(bands) - 1:
                    j = k - 1
                else:
                    j = (k - 1 if a - bands[k - 1][1] <= bands[k + 1][0] - b
                         else k + 1)
                lo, hi = sorted((k, j))
                bands[lo] = [min(bands[lo][0], bands[hi][0]),
                             max(bands[lo][1], bands[hi][1])]
                del bands[hi]
                merged = True
                break
    med = float(np.median([b - a for a, b in bands]))
    out: list[tuple[int, int]] = []
    for a, b in bands:
        n = round((b - a) / med) if med > 0 and (b - a) > _TALL * med else 1
        n = max(1, n)
        step = (b - a) / n
        out.extend((round(a + k * step), round(a + (k + 1) * step))
                   for k in range(n))
    return out


def _x_extent(ink: np.ndarray, a: int, b: int) -> tuple[int, int] | None:
    cols = np.flatnonzero(ink[a:b].any(axis=0))
    if cols.size == 0:
        return None
    return int(cols[0]), int(cols[-1]) + 1


def distribute(words: Sequence[str], widths: Sequence[float]) -> list[str]:
    """Words → one string per line, each line taking a share of the text's
    characters equal to its share of the total ink width."""
    n = len(widths)
    if n == 0:
        return []
    if not words:
        return [""] * n
    total_w = float(sum(widths)) or 1.0
    bounds = np.cumsum(widths) / total_w            # cumulative width share
    sizes = [len(w) + 1 for w in words]
    total_c = float(sum(sizes))
    out: list[list[str]] = [[] for _ in range(n)]
    pos = 0.0
    for w, s in zip(words, sizes):
        mid = (pos + s / 2.0) / total_c
        j = int(np.searchsorted(bounds, mid, side="left"))
        out[min(j, n - 1)].append(w)
        pos += s
    return [" ".join(ws) for ws in out]


def lines_in_block(text: str, box: tuple[float, float, float, float],
                   gray: np.ndarray, scale: tuple[float, float] = (1.0, 1.0)
                   ) -> list[tuple[str, tuple[float, float, float, float]]] | None:
    """`[(text, (x0, y0, x1, y1)), …]` for the block `box` (in the OCR frame),
    measured on `gray` (the page image; `scale` = image px per frame unit).
    None when the image shows no readable line structure there."""
    sx, sy = scale
    x0, y0, x1, y1 = box
    H, W = gray.shape[:2]
    px0, px1 = max(0, int(x0 * sx)), min(W, int(np.ceil(x1 * sx)))
    py0, py1 = max(0, int(y0 * sy)), min(H, int(np.ceil(y1 * sy)))
    if px1 - px0 < 4 or py1 - py0 < 4:
        return None
    crop = gray[py0:py1, px0:px1]
    if crop.ndim == 3:
        crop = crop.mean(axis=2)
    ink = _ink(crop)
    bands = find_bands(ink)
    if not bands:
        return None
    lines = []
    for a, b in bands:
        ext = _x_extent(ink, a, b)
        if ext is not None:
            lines.append((a, b, ext[0], ext[1]))
    words = text.split()
    if not lines or len(lines) > max(1, len(words)):
        return None
    texts = distribute(words, [r - l for _, _, l, r in lines])
    out = []
    for t, (a, b, left, right) in zip(texts, lines):
        if not t:
            continue
        out.append((t, ((px0 + left) / sx, (py0 + a) / sy,
                        (px0 + right) / sx, (py0 + b) / sy)))
    return out or None
