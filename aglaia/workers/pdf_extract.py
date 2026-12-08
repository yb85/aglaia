# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""PDF → image extraction via pypdfium2.

Each PDF page becomes one RGB ndarray. A born-digital page renders at the
requested density; a scanned page renders at the native density of its image
and is stamped with its true DPI (the scale model, #217 — see below).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import pypdfium2 as pdfium


def open_pdf(path) -> pdfium.PdfDocument:
    return pdfium.PdfDocument(str(path))


def page_count(path) -> int:
    doc = open_pdf(path)
    try:
        return len(doc)
    finally:
        doc.close()


def render_page(doc: pdfium.PdfDocument, page_index: int,
                render_dpi: float) -> np.ndarray:
    """Render one PDF page to an RGB ndarray.

    `render_dpi` is interpreted as user-space density: a 600 dpi target
    on a US-Letter page (8.5 × 11 in) yields a 5100 × 6600 pixmap. The
    function does not return the dpi — callers pass it in and use the
    same value when persisting the image (it's an authoritative tag, not
    a measurement).
    """
    page = doc[page_index]
    try:
        scale = render_dpi / 72.0
        bitmap = page.render(scale=scale)
        pil = bitmap.to_pil()
        if pil.mode != "RGB":
            pil = pil.convert("RGB")
        return np.asarray(pil, dtype=np.uint8)
    finally:
        # PdfPage objects pin a reference into libpdfium; closing keeps
        # the per-document footprint flat for multi-page PDFs.
        try:
            page.close()
        except Exception:
            pass


def iter_pages(path, *, render_dpi: float = 200.0
               ) -> Iterator[tuple[int, np.ndarray, float]]:
    """Yield `(page_index, rgb_array, dpi)` for every page.

    Convenience generator for ingestors that want a single loop instead
    of opening / iterating the document themselves."""
    doc = open_pdf(path)
    try:
        n = len(doc)
        for i in range(n):
            arr = render_page(doc, i, render_dpi)
            yield i, arr, float(render_dpi)
    finally:
        doc.close()


def render_one(path, page_index: int, render_dpi: float) -> np.ndarray:
    """One-shot helper: open the doc, render one page, close. Avoid for
    large batches (use `iter_pages` instead)."""
    doc = open_pdf(path)
    try:
        return render_page(doc, page_index, render_dpi)
    finally:
        doc.close()


# ── scale model for scanned PDFs (#217) ───────────────────────────────────
#
# A scanned PDF places each page image in a page box whose size often comes
# from a producer default (72 or 96 points per pixel) when the scanner wrote
# none, so the box says nothing physical. Per file, one scale factor
#
#     k = true pixels per inch ÷ box pixels per inch
#
# links the two. The page is rendered at its NATIVE box density `n_box` (every
# native pixel, no up-sampling) and stamped `k × n_box` — the true DPI `D`.
# A page with no image covering most of it is born-digital: its box is real,
# k = 1, and it renders as before.

#: An image must cover this share of the page box to be the page's scan.
NATIVE_MIN_COVER = 0.5
#: Box-implied native densities that are producer defaults, not measurements.
DEFAULT_BOX_DPIS = (72.0, 96.0)
#: Sane page width range for the box-implied page, in cm (shorter / longer side).
SANE_PAGE_CM = (7.0, 45.0)
#: Pages sampled (middle-out) to characterise a file.
_SAMPLE_PAGES = 5


@dataclass
class NativeImage:
    """The largest image object of a page, and the density it is displayed at."""
    px_w: int
    px_h: int
    box_dpi: float   # native pixels per box inch (n_box)
    cover: float     # share of the page box it covers


@dataclass
class PdfScale:
    """What the boxes of a PDF say, before any measurement."""
    n_pages: int
    #: Median native box density over the sampled pages; None = born-digital.
    native_box_dpi: Optional[float]
    #: Box size of the first sampled page, in inches (w, h).
    page_in: tuple[float, float]
    #: Native pixel size of that page's image, or None.
    native_px: Optional[tuple[int, int]] = None

    @property
    def scanned(self) -> bool:
        return self.native_box_dpi is not None

    @property
    def suspicious(self) -> bool:
        """The box is probably a producer default: native density 72 or 96
        (±1), or a box-implied page outside a sane size."""
        if not self.scanned:
            return False
        n = float(self.native_box_dpi)
        if any(abs(n - d) <= 1.0 for d in DEFAULT_BOX_DPIS):
            return True
        w_cm, h_cm = (v * 2.54 for v in self.page_in)
        return min(w_cm, h_cm) < SANE_PAGE_CM[0] or max(w_cm, h_cm) > SANE_PAGE_CM[1]

    def page_cm(self, true_dpi: Optional[float]) -> tuple[float, float]:
        """Page size in cm implied by `true_dpi` (the box when None)."""
        k = 1.0 if (true_dpi is None or not self.scanned) else true_dpi / float(self.native_box_dpi)
        return (self.page_in[0] * 2.54 / k, self.page_in[1] * 2.54 / k)


def native_image(page: pdfium.PdfPage) -> Optional[NativeImage]:
    """The page's scan: its largest image object, when that image covers at
    least half the page box. Its displayed size comes from the object's quad
    points (rotation-safe: pixel width runs along the quad's first edge)."""
    import math
    pw, ph = page.get_size()
    if pw <= 0 or ph <= 0:
        return None
    best: Optional[NativeImage] = None
    best_area = 0.0
    try:
        objs = list(page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE]))
    except Exception:  # noqa: BLE001 — unreadable objects → treat as born-digital
        return None
    for obj in objs:
        try:
            px_w, px_h = obj.get_px_size()
            q = obj.get_quad_points()
        except Exception:  # noqa: BLE001
            continue
        if px_w <= 0 or px_h <= 0:
            continue
        (x0, y0), (x1, y1), _, (x3, y3) = q
        dw = math.hypot(x1 - x0, y1 - y0)   # displayed width, pt
        dh = math.hypot(x3 - x0, y3 - y0)   # displayed height, pt
        if dw <= 0 or dh <= 0:
            continue
        area = dw * dh
        if area > best_area:
            best_area = area
            dens = math.sqrt((px_w / (dw / 72.0)) * (px_h / (dh / 72.0)))
            best = NativeImage(int(px_w), int(px_h), float(dens),
                               min(1.0, area / (pw * ph)))
    if best is None or best.cover < NATIVE_MIN_COVER:
        return None
    return best


def analyse_pdf(path) -> PdfScale:
    """Characterise a PDF from up to 5 pages around its middle."""
    from aglaia.workers.pdf_dpi import middle_out
    doc = open_pdf(path)
    try:
        n = len(doc)
        dens: list[float] = []
        page_in = (0.0, 0.0)
        native_px = None
        for i in middle_out(n, _SAMPLE_PAGES):
            page = doc[i]
            try:
                w, h = page.get_size()
                if page_in == (0.0, 0.0):
                    page_in = (w / 72.0, h / 72.0)
                ni = native_image(page)
                if ni is not None:
                    dens.append(ni.box_dpi)
                    if native_px is None:
                        native_px = (ni.px_w, ni.px_h)
                        page_in = (w / 72.0, h / 72.0)
            finally:
                page.close()
        # Scanned only if most sampled pages carry a scan.
        native = float(np.median(dens)) if dens and len(dens) * 2 >= min(n, _SAMPLE_PAGES) else None
        return PdfScale(n_pages=n, native_box_dpi=native, page_in=page_in,
                        native_px=native_px if native else None)
    finally:
        doc.close()


def page_native_dpi(doc: pdfium.PdfDocument, page_index: int) -> Optional[float]:
    """Native box density of one page, or None when it carries no scan."""
    page = doc[page_index]
    try:
        ni = native_image(page)
        return ni.box_dpi if ni is not None else None
    finally:
        page.close()


def render_native(doc: pdfium.PdfDocument, page_index: int, *,
                  fallback_box_dpi: float) -> tuple[np.ndarray, float]:
    """Render a page at its native box density (or `fallback_box_dpi` when
    it has no scan). Returns ``(rgb, box_dpi_used)``."""
    n = page_native_dpi(doc, page_index) or float(fallback_box_dpi)
    return render_page(doc, page_index, n), n


@dataclass
class PdfDpiDecision:
    """How one PDF is rendered and stamped."""
    path: Path
    scale: PdfScale
    #: True DPI of the page images; None = born-digital (render as before).
    true_dpi: Optional[float]
    #: given | estimated | box | born-digital
    how: str
    #: Set when the automatic estimate was asked for and found nothing.
    warning: str = ""
    confidence: Optional[float] = None

    @property
    def k(self) -> Optional[float]:
        """Scale factor, None when 1 (born-digital or box trusted)."""
        if self.true_dpi is None or not self.scale.scanned:
            return None
        k = float(self.true_dpi) / float(self.scale.native_box_dpi)
        return None if abs(k - 1.0) < 1e-6 else k

    def describe(self) -> str:
        """One line for the console."""
        name = Path(self.path).name
        if self.how == "born-digital":
            return f"  {name}: born-digital, box trusted"
        w, h = self.scale.page_cm(self.true_dpi)
        how = {"given": "given", "estimated": "estimated", "box": "from the page box"}[self.how]
        extra = (f", confidence {self.confidence:.2f}"
                 if self.how == "estimated" and self.confidence is not None else "")
        return (f"  {name}: {self.true_dpi:.0f} dpi ({how}{extra}) — "
                f"page {w:.1f} × {h:.1f} cm")


def estimate_pdf_dpi(path, scale: Optional[PdfScale] = None):
    """The #219 x-height estimate for a scanned PDF, rendered at native
    density. Returns a `pdf_dpi.DpiEstimate` or None."""
    from aglaia.workers import pdf_dpi
    scale = scale or analyse_pdf(path)
    if not scale.scanned:
        return None
    doc = open_pdf(path)
    try:
        return pdf_dpi.estimate_pages(
            len(doc),
            lambda i: render_native(doc, i, fallback_box_dpi=scale.native_box_dpi)[0])
    finally:
        doc.close()


def decide_pdf_dpi(path, *, given: Optional[float] = None,
                   auto: bool = False) -> PdfDpiDecision:
    """Pick the true DPI of a PDF's page images.

    - born-digital → box trusted (`true_dpi` None);
    - `given` → that is the true DPI;
    - `auto`, or a suspicious box with nothing given → the x-height estimate,
      falling back to the box (with `warning`) when it finds no text;
    - otherwise → the box.
    """
    scale = analyse_pdf(path)
    if not scale.scanned:
        return PdfDpiDecision(Path(path), scale, None, "born-digital")
    if given is not None:
        return PdfDpiDecision(Path(path), scale, float(given), "given")
    if auto or scale.suspicious:
        est = estimate_pdf_dpi(path, scale)
        if est is not None:
            return PdfDpiDecision(Path(path), scale, float(est.dpi), "estimated",
                                  confidence=est.confidence)
        return PdfDpiDecision(
            Path(path), scale, float(scale.native_box_dpi), "box",
            warning="no body text found to estimate the DPI; using the page box")
    return PdfDpiDecision(Path(path), scale, float(scale.native_box_dpi), "box")


def iter_pdf_pages(doc: pdfium.PdfDocument, decision: Optional[PdfDpiDecision],
                   *, render_dpi: float
                   ) -> Iterator[tuple[int, np.ndarray, float, Optional[float]]]:
    """Yield ``(page_index, rgb, stamp_dpi, k)`` for every page.

    Born-digital (or no decision): render at `render_dpi`, stamp it, k None.
    Scanned: render each page at its native box density and stamp
    ``k × density`` — the true DPI."""
    n = len(doc)
    if decision is None or decision.true_dpi is None or not decision.scale.scanned:
        for i in range(n):
            yield i, render_page(doc, i, render_dpi), float(render_dpi), None
        return
    k_val = float(decision.true_dpi) / float(decision.scale.native_box_dpi)
    for i in range(n):
        arr, box = render_native(doc, i, fallback_box_dpi=decision.scale.native_box_dpi)
        yield i, arr, float(k_val * box), decision.k
