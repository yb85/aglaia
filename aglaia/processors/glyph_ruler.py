# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/
"""Glyph ruler: how evenly a flattened page is scaled, read from its letters.

The same letter has the same size everywhere on a printed page, so the size
ratio of two look-alike letters is the ratio of the local scales where they
sit. No ground truth is needed, and the horizontal scale — invisible to
baseline straightness and margin tilt — is measured directly.

Two signals are mixed in letter sizes: a STEPWISE one (footnotes, quotations
and headings are set in another size) and a SLOW one (what the geometry left
behind). They are separated like this:

  1. match look-alike letters across lines, whatever their size, and solve one
     size per text line;
  2. cut the page into blocks where that size jumps between two lines. A
     residual perspective changes it by well under 1 % a line;
  3. fit one slow field, cubic across and quadratic down the page, on pairs of
     letters of the SAME block. A block's own size cancels in every pair.

Limits. What does not change a size RATIO is invisible: a uniform scale, a
shear, and an aspect error (a page evenly too wide or too narrow).
Needs ~200 separate letters:
touching or cursive scripts give no reading.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

#: A size step between consecutive lines above this (ln) starts a new block.
BLOCK_JUMP = 0.035
_MIN_LETTERS = 200
_MIN_PAIRS = 400
_MIN_BLOCK_LINES = 4
_MIN_BLOCK_LETTERS = 120
_MIN_LINE_LETTERS = 8
#: Floor of the residual scale (ln): the pixel noise of one letter's size. On a
#: clean render most pairs agree exactly, and a zero scale would throw out the
#: pairs that link two font sizes.
_MIN_NOISE = 0.005
_SHAPE_TOL = 0.55       # distance between unit-norm 16×16 letter shapes


@dataclass(frozen=True)
class GlyphField:
    """The slow scale field of a page. With u, v in [-1, 1] across and down
    the text, ln(local scale) = c · (u, u², u³, v, v², uv) + a constant."""
    width: np.ndarray       # c for letter widths (scale along x)
    height: np.ndarray      # c for letter heights (scale along y)
    text_w_mm: float
    text_h_mm: float
    letters: int
    blocks: int             # font-size blocks used

    def x_error_mm(self) -> float:
        """RMS horizontal displacement, mm, implied by the uneven x-scale
        across the page (the u terms), after the best uniform scale."""
        u = np.linspace(-1, 1, 81)
        a, b, c = self.width[:3]
        e = (a * u**2 / 2 + b * u**3 / 3 + c * u**4 / 4) * self.text_w_mm / 2
        e = e - e.mean() - (e @ u) / (u @ u) * u
        return float(np.sqrt(np.mean(e * e)))

    def v_change_pct(self) -> float:
        """Letter-size change from the top of the text to its bottom, %
        (positive: larger at the bottom). What a wrong pitch leaves."""
        return float(100.0 * (self.width[3] + self.height[3]))


def _letters(img: np.ndarray):
    """(shapes, x, y, sx, sy, box height, x-height) of letter-sized ink blobs.
    sx, sy are ink standard deviations: far less quantised than the box."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    ok = ((st[:, 3] >= 10) & (st[:, 3] <= 110) & (st[:, 2] >= 8)
          & (st[:, 2] <= 130) & (st[:, 4] > 40))
    ok[0] = False
    if ok.sum() < _MIN_LETTERS:
        return None
    xh = float(np.median(st[ok, 3]))
    ok &= ((st[:, 3] > 0.75 * xh) & (st[:, 3] < 1.8 * xh)
           & (st[:, 2] > 0.4 * xh) & (st[:, 2] < 1.9 * xh))
    ids = np.flatnonzero(ok)
    if len(ids) < _MIN_LETTERS:
        return None
    shapes = np.empty((len(ids), 256), np.float32)
    geo = np.empty((len(ids), 4))
    for k, i in enumerate(ids):
        x, y, w, h = st[i, :4]
        m = (lab[y:y + h, x:x + w] == i).astype(np.float32)
        a, ax, ay = m.sum(), np.arange(w), np.arange(h)
        px, py = m.sum(0) / a, m.sum(1) / a
        geo[k] = (x + w / 2, y + h / 2,
                  np.sqrt(px @ (ax - px @ ax) ** 2 + 1 / 12),
                  np.sqrt(py @ (ay - py @ ay) ** 2 + 1 / 12))
        shapes[k] = cv2.resize(m, (16, 16), interpolation=cv2.INTER_AREA).ravel()
    shapes -= shapes.mean(1, keepdims=True)
    shapes /= np.linalg.norm(shapes, axis=1, keepdims=True) + 1e-6
    return shapes, *geo.T, st[ids, 3].astype(float), xh


def _lines(y: np.ndarray, h: np.ndarray, xh: float) -> tuple[np.ndarray, int]:
    """Line index of every letter: runs of the vertical profile of the
    letters' middle halves (the page is flattened, its lines are level)."""
    small = h < 1.25 * xh
    if not small.any():
        return np.zeros(len(y), int), 0
    prof = np.zeros(int((y + h).max()) + 2)
    for a, b in zip((y - h / 4)[small].astype(int), (y + h / 4)[small].astype(int)):
        prof[max(a, 0):b + 1] += 1
    k = max(3, int(0.3 * xh))
    prof = np.convolve(prof, np.ones(k) / k, "same")
    on = prof > 0.12 * np.percentile(prof[prof > 0], 80)
    edge = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    mid = (edge[::2] + edge[1::2]) / 2
    return np.abs(y[:, None] - mid[None]).argmin(1), len(mid)


def _robust_lsq(A: np.ndarray, t: np.ndarray, ridge: float) -> np.ndarray:
    w = np.ones(len(t))
    x = np.zeros(A.shape[1])
    for _ in range(12):
        Aw = A * w[:, None]
        x = np.linalg.solve(Aw.T @ Aw + ridge * np.eye(A.shape[1]), Aw.T @ (t * w))
        e = t - A @ x
        scale = max(1.4826 * float(np.median(np.abs(e))), _MIN_NOISE)
        w = 1 / np.sqrt(1 + (e / (2 * scale)) ** 2)
    return x


def _pairs(shapes: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    k = min(k, len(shapes) - 1)
    d, j = cKDTree(shapes).query(shapes, k=k + 1)
    i = np.repeat(np.arange(len(shapes)), k)
    ok = d[:, 1:].ravel() < _SHAPE_TOL
    return i[ok], j[:, 1:].ravel()[ok]


def _blocks(size: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Font-size block of each line, -1 for lines that carry no evidence
    (too few letters, or a block too short to show a slow variation)."""
    block = np.full(len(size), -1)
    recent: list[float] = []
    b = 0
    for ln in np.flatnonzero(count >= _MIN_LINE_LETTERS):
        if recent and abs(size[ln] - np.median(recent[-3:])) > BLOCK_JUMP:
            b, recent = b + 1, []
        recent.append(size[ln])
        block[ln] = b
    for z in range(b + 1):
        m = block == z
        if m.sum() < _MIN_BLOCK_LINES or count[m].sum() < _MIN_BLOCK_LETTERS:
            block[m] = -1
    return block


def measure(img: np.ndarray, dpi: float) -> GlyphField | None:
    """The slow scale field of a flattened page (dark text on light), or None
    when it holds too few separate letters to tell."""
    got = _letters(img)
    if got is None:
        return None
    shapes, x, y, sx, sy, h, xh = got
    line, n_lines = _lines(y, h, xh)
    if n_lines < _MIN_BLOCK_LINES:
        return None

    i, j = _pairs(shapes, 12)
    ok = (line[i] != line[j]) & (np.abs(np.log(h[i] / h[j])) < 0.45)
    i, j = i[ok], j[ok]
    if len(i) < _MIN_PAIRS:
        return None
    size = np.log(sx * sy) / 2
    A = np.zeros((len(i), n_lines))
    A[np.arange(len(i)), line[i]] = 1
    A[np.arange(len(i)), line[j]] = -1
    line_size = _robust_lsq(A, size[i] - size[j], ridge=0.5)
    block = _blocks(line_size, np.bincount(line, minlength=n_lines))[line]

    use = np.flatnonzero(block >= 0)
    if len(use) < _MIN_LETTERS:
        return None
    i, j = _pairs(shapes[use], 8)
    i, j = use[i], use[j]
    ok = (block[i] == block[j]) & (np.abs(np.log(h[i] / h[j])) < 0.12)
    i, j = i[ok], j[ok]
    if len(i) < _MIN_PAIRS:
        return None
    (x0, x1), (y0, y1) = np.percentile(x, [1, 99]), np.percentile(y, [1, 99])
    if x1 <= x0 or y1 <= y0:
        return None
    u = np.clip((x - x0) / (x1 - x0), 0, 1) * 2 - 1
    v = np.clip((y - y0) / (y1 - y0), 0, 1) * 2 - 1
    basis = np.stack([u, u**2, u**3, v, v**2, u * v], 1)
    A = basis[i] - basis[j]
    return GlyphField(
        width=_robust_lsq(A, np.log(sx[i] / sx[j]), ridge=1.0),
        height=_robust_lsq(A, np.log(sy[i] / sy[j]), ridge=1.0),
        text_w_mm=float((x1 - x0) / dpi * 25.4),
        text_h_mm=float((y1 - y0) / dpi * 25.4),
        letters=len(use), blocks=len(np.unique(block[use])))
