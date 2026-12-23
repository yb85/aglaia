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

import math
from dataclasses import dataclass

import cv2
import numpy as np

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
    for k, (i, (x, y, w, h)) in enumerate(zip(ids.tolist(), st[ids, :4].tolist())):
        m = (lab[y:y + h, x:x + w] == i).astype(np.float32)
        q = cv2.moments(m)
        geo[k] = (x + w / 2, y + h / 2,
                  math.sqrt(q["mu20"] / q["m00"] + 1 / 12),
                  math.sqrt(q["mu02"] / q["m00"] + 1 / 12))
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


class _Differences:
    """The design matrix of pairwise differences size[a] − size[b] over `n`
    unknowns, plus optional dense columns. Its weighted Gram matrix is a
    graph Laplacian: one sum over the pairs, no sparse product."""

    def __init__(self, a: np.ndarray, b: np.ndarray, n: int, dense=None):
        self.a, self.b, self.n = a, b, n
        self.dense = np.zeros((len(a), 0)) if dense is None else dense
        self.shape = (len(a), n + self.dense.shape[1])

    def _to_nodes(self, v: np.ndarray) -> np.ndarray:
        """Dᵀv."""
        return (np.bincount(self.a, v, self.n) - np.bincount(self.b, v, self.n))

    def gram(self, w: np.ndarray) -> np.ndarray:
        n = self.n
        off = np.bincount(self.a * n + self.b, w, n * n).reshape(n, n)
        off = off + off.T
        G = np.empty((self.shape[1],) * 2)
        G[:n, :n] = np.diag(off.sum(1)) - off
        wx = self.dense * w[:, None]
        for k in range(self.dense.shape[1]):
            G[:n, n + k] = G[n + k, :n] = self._to_nodes(wx[:, k])
        G[n:, n:] = wx.T @ self.dense
        return G

    def __matmul__(self, x: np.ndarray) -> np.ndarray:
        return x[self.a] - x[self.b] + self.dense @ x[self.n:]

    def rhs(self, v: np.ndarray) -> np.ndarray:
        return np.r_[self._to_nodes(v), v @ self.dense]


class _Dense:
    """The same three products for a plain dense design matrix."""

    def __init__(self, A: np.ndarray):
        self.A, self.shape = A, A.shape

    def gram(self, w: np.ndarray) -> np.ndarray:
        return (self.A * w[:, None]).T @ self.A

    def __matmul__(self, x: np.ndarray) -> np.ndarray:
        return self.A @ x

    def rhs(self, v: np.ndarray) -> np.ndarray:
        return v @ self.A


def _robust_lsq(A, t: np.ndarray, ridge: float) -> np.ndarray:
    w = np.ones(len(t))
    x = np.zeros(A.shape[1])
    for _ in range(12):
        x = np.linalg.solve(A.gram(w * w) + ridge * np.eye(A.shape[1]),
                            A.rhs(t * w * w))
        e = t - A @ x
        scale = max(1.4826 * float(np.median(np.abs(e))), _MIN_NOISE)
        w = 1 / np.sqrt(1 + (e / (2 * scale)) ** 2)
    return x


class _LookAlikes:
    """Every pair of letters similar enough to compare, best first per letter.
    Brute force: a tree does not prune in 256 dimensions — so it is done once
    for the page."""

    def __init__(self, shapes: np.ndarray):
        n = len(shapes)
        like = shapes @ shapes.T            # unit vectors: d² = 2 − 2·like
        np.fill_diagonal(like, -1.0)
        flat = np.flatnonzero(like > 1.0 - _SHAPE_TOL ** 2 / 2)
        i, j = np.divmod(flat, n)
        order = np.lexsort((-like.ravel()[flat], i))
        self.i, self.j, self.n = i[order], j[order], n

    def pairs(self, k: int, among: np.ndarray | None = None
              ) -> tuple[np.ndarray, np.ndarray]:
        """(i, j): each letter i of `among` (default: all) with its k most
        similar ones there."""
        i, j = self.i, self.j
        if among is not None:
            on = np.zeros(self.n, bool)
            on[among] = True
            ok = on[i] & on[j]
            i, j = i[ok], j[ok]
        ok = np.arange(len(i)) - np.searchsorted(i, i) < k
        return i[ok], j[ok]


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


@dataclass(frozen=True)
class GlyphMap:
    """Letter sizes of a page as evidence for a camera + surface fit: ln size
    in the cells of a grid, one set of cells per font-size block.

    `width` / `height` are ln sizes known up to one constant per block, and
    `root_w` / `root_h` the square roots B of their precision: a prediction m
    costs |B (m − width)|², in units of the noise variance. B comes from
    letter PAIRS, so a constant — of the page or of a block — costs nothing."""
    pts: np.ndarray         # (K, 2) cell centroids, px of the measured image
    width: np.ndarray       # (K,)
    height: np.ndarray
    root_w: np.ndarray      # (K, K)
    root_h: np.ndarray
    letters: int
    blocks: int


def _cell_sizes(a, b, t, n_cells: int, n_letters: int):
    """ln size per cell from pairwise ratios t = size[a] − size[b], and the
    square root of its precision. Pairs share letters, so the precision is
    scaled down to one observation per letter."""
    A = _Differences(a, b, n_cells)
    c = _robust_lsq(A, t, ridge=1e-3)
    e = t - A @ c
    var = max(1.4826 * float(np.median(np.abs(e))), _MIN_NOISE) ** 2
    w = 1 / (1 + e * e / (4 * var))
    L = A.gram(w) * (n_letters / len(a)) / var
    val, vec = np.linalg.eigh(L)
    return c, np.sqrt(np.maximum(val, 0.0))[:, None] * vec.T


def size_map(img: np.ndarray, lines: list[np.ndarray],
             grid: tuple[int, int] = (8, 6)) -> GlyphMap | None:
    """The `GlyphMap` of a page as photographed. `lines`: one (n, 2) polyline
    per text line, px, left to right, in any order; the lines may be curved
    and tilted. None when the page has too few separate letters on them."""
    got = _letters(img)
    if got is None or len(lines) < _MIN_BLOCK_LINES:
        return None
    shapes, x, y, sx, sy, h, xh = got
    lines = sorted((np.asarray(p, float) for p in lines), key=lambda p: p[:, 1].mean())
    n_lines = len(lines)
    gap = np.full((n_lines, len(x)), np.inf)
    for k, p in enumerate(lines):
        inside = (x > p[0, 0] - 2 * xh) & (x < p[-1, 0] + 2 * xh)
        gap[k, inside] = np.abs(np.interp(x[inside], p[:, 0], p[:, 1]) - y[inside])
    line = gap.argmin(0)
    use = np.flatnonzero(gap.min(0) < 0.8 * xh)
    if len(use) < _MIN_LETTERS:
        return None
    shapes, x, y, sx, sy, h, line = (q[use] for q in (shapes, x, y, sx, sy, h, line))

    # Line sizes, as in `measure`, next to one profile across the page: the
    # curl shrinks the letters at the binding, and a short line that lies
    # there is not set in a smaller font.
    alike = _LookAlikes(shapes)
    i, j = alike.pairs(12)
    ok = (line[i] != line[j]) & (np.abs(np.log(h[i] / h[j])) < 0.45)
    i, j = i[ok], j[ok]
    if len(i) < _MIN_PAIRS:
        return None
    (x0, x1), (y0, y1) = np.percentile(x, [1, 99]), np.percentile(y, [1, 99])
    if x1 <= x0 or y1 <= y0:
        return None
    u = np.clip((x - x0) / (x1 - x0), 0, 1)
    v = np.clip((y - y0) / (y1 - y0), 0, 1)
    across = np.stack([(2 * u - 1) ** k for k in (1, 2, 3)], 1)
    A = _Differences(line[i], line[j], n_lines, across[i] - across[j])
    size = np.log(sx * sy) / 2
    line_size = _robust_lsq(A, size[i] - size[j], ridge=0.5)[:n_lines]
    block = _blocks(line_size, np.bincount(line, minlength=n_lines))[line]

    keep = np.flatnonzero(block >= 0)
    if len(keep) < _MIN_LETTERS:
        return None
    nx, ny = grid
    cell = (block * ny + np.minimum((v * ny).astype(int), ny - 1)) * nx \
        + np.minimum((u * nx).astype(int), nx - 1)
    ids, idx = np.unique(cell[keep], return_inverse=True)
    node = np.full(len(x), -1)
    node[keep] = idx
    i, j = alike.pairs(8, keep)
    ok = ((block[i] == block[j]) & (node[i] != node[j])
          & (np.abs(np.log(h[i] / h[j])) < 0.25))
    i, j = i[ok], j[ok]
    if len(i) < _MIN_PAIRS:
        return None
    n = np.bincount(idx)
    w, rw = _cell_sizes(node[i], node[j], np.log(sx[i] / sx[j]), len(ids), len(keep))
    hh, rh = _cell_sizes(node[i], node[j], np.log(sy[i] / sy[j]), len(ids), len(keep))
    return GlyphMap(
        pts=np.stack([np.bincount(idx, x[keep]) / n, np.bincount(idx, y[keep]) / n], 1),
        width=w, height=hh, root_w=rw, root_h=rh, letters=len(keep),
        blocks=len(np.unique(block[keep])))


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

    alike = _LookAlikes(shapes)
    i, j = alike.pairs(12)
    ok = (line[i] != line[j]) & (np.abs(np.log(h[i] / h[j])) < 0.45)
    i, j = i[ok], j[ok]
    if len(i) < _MIN_PAIRS:
        return None
    size = np.log(sx * sy) / 2
    A = _Differences(line[i], line[j], n_lines)
    line_size = _robust_lsq(A, size[i] - size[j], ridge=0.5)
    block = _blocks(line_size, np.bincount(line, minlength=n_lines))[line]

    use = np.flatnonzero(block >= 0)
    if len(use) < _MIN_LETTERS:
        return None
    i, j = alike.pairs(8, use)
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
    A = _Dense(basis[i] - basis[j])
    return GlyphField(
        width=_robust_lsq(A, np.log(sx[i] / sx[j]), ridge=1.0),
        height=_robust_lsq(A, np.log(sy[i] / sy[j]), ridge=1.0),
        text_w_mm=float((x1 - x0) / dpi * 25.4),
        text_h_mm=float((y1 - y0) / dpi * 25.4),
        letters=len(use), blocks=len(np.unique(block[use])))
