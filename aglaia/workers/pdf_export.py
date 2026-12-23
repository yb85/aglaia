# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""PDF assembly — bitonal (G4 / JBIG2 lossless), colour / grayscale
(DCTDecode), and the invisible OCR text overlay.

For 1-bit pages we target JBIG2Decode (~25–37 % smaller than G4 on
Aglaïa-style scans) with CCITTFaxDecode K=-1 (CCITT G4) as a universally-
supported fallback. Colour pages embed the JPEG bytes verbatim as a
DCTDecode XObject; PNG / non-JPEG sources are re-encoded at quality 90.

Native binary dependencies:
  - `pikepdf` (libqpdf wrapper) — assembles the PDF object graph.
  - `aglaia_jbig2` (optional) — PyO3 wrapper around jbig2enc-rust.

If `aglaia_jbig2` isn't installed, JBIG2 mode falls back to G4 with a
console warning.
"""

from __future__ import annotations

import io
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Sequence

from PIL import Image

if TYPE_CHECKING:
    from aglaia.workers.page_geometry import Layout

try:
    import pikepdf
    from pikepdf import Name, Stream
except Exception as e:  # pragma: no cover
    pikepdf = None
    _PIKEPDF_ERR = e


def _row_to_pil(row) -> Image.Image:
    """Decode an image row to a PIL Image (already-binarised → mode '1')."""
    blob = bytes(row["blob"])
    im = Image.open(io.BytesIO(blob))
    if im.mode != "1":
        im = im.convert("1")
    return im


def _g4_compress(im: Image.Image) -> bytes:
    """CCITT G4 byte stream for the PIL image. Strips TIFF wrapper —
    PDF /CCITTFaxDecode takes the raw G4 codewords."""
    buf = io.BytesIO()
    # Force a single-strip TIFF so we can return the whole codestream
    # in one slice. PIL's default chunks at ~270 rows/strip and per-strip
    # G4 alignment doesn't concatenate cleanly.
    from PIL.TiffImagePlugin import ImageFileDirectory_v2
    ifd = ImageFileDirectory_v2()
    ifd[278] = im.height  # RowsPerStrip
    im.save(buf, format="TIFF", compression="group4", tiffinfo=ifd)
    tiff_bytes = buf.getvalue()
    return _extract_tiff_strip(tiff_bytes)


def _extract_tiff_strip(tiff: bytes) -> bytes:
    """Single-strip TIFF → raw G4 codestream. PIL writes single-strip
    G4 by default for 1-bit images."""
    import struct
    if tiff[:2] == b"II":
        endian = "<"
    elif tiff[:2] == b"MM":
        endian = ">"
    else:
        raise ValueError("not a TIFF")
    magic, = struct.unpack(f"{endian}H", tiff[2:4])
    if magic != 42:
        raise ValueError(f"unsupported TIFF magic: {magic}")
    ifd_off, = struct.unpack(f"{endian}I", tiff[4:8])
    n_entries, = struct.unpack(f"{endian}H", tiff[ifd_off:ifd_off + 2])
    strip_off = strip_n = None
    for i in range(n_entries):
        entry = tiff[ifd_off + 2 + i * 12: ifd_off + 2 + i * 12 + 12]
        tag, = struct.unpack(f"{endian}H", entry[0:2])
        # type, count, value/offset
        ttype, count, value = struct.unpack(f"{endian}HII", entry[2:12])
        if tag == 273:        # StripOffsets
            strip_off = value
        elif tag == 279:      # StripByteCounts
            strip_n = value
    if strip_off is None or strip_n is None:
        raise ValueError("TIFF missing strip offsets")
    return tiff[strip_off:strip_off + strip_n]


def _jbig2_compress(im: Image.Image) -> bytes:
    """Lossless JBIG2 embedded stream (no file header) for /JBIG2Decode."""
    from aglaia_jbig2 import encode_page_lossless
    import numpy as np
    arr = np.array(im, dtype=bool)
    # PIL '1' has 255=white; we want 1=black, 0=white.
    flat = (~arr).astype("uint8").reshape(-1)
    h, w = arr.shape
    return encode_page_lossless(bytes(flat), w, h)


def _page_dpi(row) -> float:
    try:
        return float(row["dpi"]) or 300.0
    except (KeyError, TypeError):
        return 300.0


def _make_image_xobject(pdf: "pikepdf.Pdf", *, width: int, height: int,
                        stream: bytes, pdf_filter: Name,
                        decode_parms: dict | None = None) -> "pikepdf.Object":
    obj = Stream(pdf, stream)
    obj.Type = Name.XObject
    obj.Subtype = Name.Image
    obj.Width = width
    obj.Height = height
    obj.ColorSpace = Name.DeviceGray
    obj.BitsPerComponent = 1
    obj.Filter = pdf_filter
    if decode_parms is not None:
        obj.DecodeParms = pikepdf.Dictionary(**decode_parms)
    return obj


# ── native (colour / grayscale) PDF assembly via pikepdf ────────────────
#
# JPG blobs embed losslessly as `DCTDecode` (raw stream = the JPEG bytes);
# PNGs and other formats are re-encoded as JPEG quality 90 and embedded
# the same way. Colour space is decided per row (`type` BW / GRAY / COLOR).

def _make_jpeg_xobject(pdf: "pikepdf.Pdf", *, width: int, height: int,
                       jpeg_bytes: bytes, color_space: Name) -> "pikepdf.Object":
    obj = Stream(pdf, jpeg_bytes)
    obj.Type = Name.XObject
    obj.Subtype = Name.Image
    obj.Width = width
    obj.Height = height
    obj.ColorSpace = color_space
    obj.BitsPerComponent = 8
    obj.Filter = Name.DCTDecode
    return obj


def _row_to_jpeg(row) -> tuple[bytes, int, int, Name]:
    """Best-effort: keep the row's bytes verbatim when it's already JPEG.

    For PNG / unknown rows: decode via PIL and re-encode at quality 90.
    Returns `(jpeg_bytes, width, height, color_space_name)`.
    """
    blob = bytes(row["blob"])
    fmt = (row["format"] or "").upper()
    if fmt == "JPG":
        im = Image.open(io.BytesIO(blob))
        if im.mode == "L":
            cs = Name.DeviceGray
        elif im.mode == "1":
            im = im.convert("L")
            cs = Name.DeviceGray
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=90)
            blob = buf.getvalue()
        else:
            if im.mode != "RGB":
                im = im.convert("RGB")
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=90)
                blob = buf.getvalue()
            cs = Name.DeviceRGB
        return blob, im.width, im.height, cs

    im = Image.open(io.BytesIO(blob))
    if im.mode == "1" or im.mode == "L":
        im = im.convert("L")
        cs = Name.DeviceGray
    else:
        if im.mode != "RGB":
            im = im.convert("RGB")
        cs = Name.DeviceRGB
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue(), im.width, im.height, cs


def build_native_pdf(rows: Sequence, output_path: Path, *,
                     pages: list | None = None,
                     layout: "Layout | None" = None) -> bool:
    """Build a PDF whose pages embed the row blobs as DCTDecode JPEGs.

    Per row: re-use the JPEG bytes verbatim when possible (lossless),
    otherwise re-encode at quality 90. Page size matches the image's
    pixel dimensions at the row's stored DPI — or, with a `layout` (match
    page size, #225), one size for every non-excluded page, the image
    placed inside it (see `page_geometry.place`).
    """
    if pikepdf is None:
        raise RuntimeError(f"pikepdf required for native PDF export: {_PIKEPDF_ERR}")
    pdf = pikepdf.Pdf.new()
    items: list[tuple[int, object, float, float]] = []
    for idx, row in enumerate(rows):
        try:
            jpeg_bytes, w, h, cs = _row_to_jpeg(row)
        except Exception:
            continue
        dpi = _page_dpi(row)
        img_obj = _make_jpeg_xobject(
            pdf, width=w, height=h,
            jpeg_bytes=jpeg_bytes, color_space=cs,
        )
        items.append((idx, img_obj, 72.0 * w / dpi, 72.0 * h / dpi))
    if not items:
        return False
    _add_pages(pdf, items, layout,
               [Name.PDF, Name.ImageC, Name.ImageI, Name.ImageB], pages)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.save(str(output_path))
    return True


def _add_pages(pdf: "pikepdf.Pdf", items: list, layout: "Layout | None",
               procset: list, pages: list | None) -> None:
    """One page per ``(row_index, image_xobject, w_pt, h_pt)``, sized and
    placed by `page_geometry.place`. The image XObject is never touched:
    match page size moves the image with its `cm` matrix, it adds no pixel."""
    from aglaia.workers.page_geometry import place
    spots = place([(i, w, h) for i, _, w, h in items], layout)
    for (idx, img_obj, w, h), spot in zip(items, spots):
        if spot.x == 0 and spot.y == 0:
            cm = f"{w:.4f} 0 0 {h:.4f} 0 0 cm"
        else:
            cm = f"{w:.4f} 0 0 {h:.4f} {spot.x:.4f} {spot.y:.4f} cm"
        contents = pikepdf.Stream(pdf, f"q\n{cm}\n/Im0 Do\nQ\n".encode())
        page = pdf.add_blank_page(page_size=(spot.page_w, spot.page_h))
        page.Contents = contents
        page.Resources = pikepdf.Dictionary(
            XObject=pikepdf.Dictionary(Im0=img_obj),
            ProcSet=list(procset),
        )
        if pages is not None:
            pages.append(idx)


def image_rect(page) -> tuple[float, float, float, float]:
    """``(x, y, w, h)`` of the page image in PDF points — the `cm` that the
    builders write before ``/Im0 Do``. With match page size (#225) the image
    no longer fills the MediaBox, and the OCR layer must land on the image,
    not on the page. Falls back to the MediaBox for a page that is not ours."""
    rect = page.mediabox
    fallback = (float(rect[0]), float(rect[1]),
                float(rect[2] - rect[0]), float(rect[3] - rect[1]))
    try:
        ops = pikepdf.parse_content_stream(page)
    except Exception:
        return fallback
    cm = None
    for operands, op in ops:
        name = str(op)
        if name == "cm" and len(operands) == 6:
            cm = [float(v) for v in operands]
        elif name == "Do" and operands and str(operands[0]) == "/Im0" \
                and cm is not None:
            a, b, c, d, e, f = cm
            if b == 0 and c == 0 and a > 0 and d > 0:
                return (e, f, a, d)
            return fallback
    return fallback


# ── invisible OCR text layer (Helvetica + WinAnsi, render mode 3) ──────


def _pdf_escape_winansi(text: str) -> bytes:
    """PDF literal-string body for Helvetica/WinAnsi.

    Non-Latin-1 codepoints are dropped (Helvetica has no glyph for them
    without an embedded TrueType subset). Special chars (\\, (, )) are
    escaped per PDF 7.3.4.2.
    """
    try:
        raw = text.encode("cp1252")
    except UnicodeEncodeError:
        # Drop unencodable characters one by one.
        out = []
        for ch in text:
            try:
                out.append(ch.encode("cp1252"))
            except UnicodeEncodeError:
                continue
        raw = b"".join(out)
    return (raw
            .replace(b"\\", b"\\\\")
            .replace(b"(", b"\\(")
            .replace(b")", b"\\)"))


#: A stored line covering at least this fraction of the page in both axes is
#: not a line: it is a whole page of text with no geometry (Mistral).
_FULL_PAGE_FRAC = 0.9

_MD_NOISE = re.compile(r"^\s{0,3}(#{1,6}\s+|[-*+]\s+|>\s*)|\*\*|__|`")


def _md_plain(line: str) -> str:
    """Drop the Markdown syntax a reader would not search for (heading hashes,
    bullets, quote marks, bold/code markers). Words stay exactly as OCR'd."""
    return _MD_NOISE.sub("", line).strip()


def _wrap(text: str, n: int) -> list[str]:
    """Greedy word wrap of `text` into about `n` lines of even length."""
    words = text.split()
    if not words or n <= 1:
        return [" ".join(words)] if words else []
    budget = max(1, len(" ".join(words)) // n)
    out: list[str] = []
    cur: list[str] = []
    size = 0
    for w in words:
        if cur and size + 1 + len(w) > budget and len(out) < n - 1:
            out.append(" ".join(cur))
            cur, size = [], 0
        size += (1 if cur else 0) + len(w)
        cur.append(w)
    if cur:
        out.append(" ".join(cur))
    return out


def _spread(text: str, box) -> list[tuple[str, tuple]]:
    """Split `text` into lines and stack them evenly inside `box`, top to
    bottom, so each gets a height that fits the page instead of one run the
    size of the box.

    Newlines are not enough to count the lines. Mistral runs paragraphs
    together inside one block — a real page carries 1 178 characters with no
    break — so the count also comes from the box: at a font of 0.8 × line
    height and Helvetica's ~0.5 em advance, `n` lines of a `w × h` box hold
    about ``n² · w / (0.4 · h)`` characters, hence
    ``n ≥ √(chars · 0.4 · h / w)``. Below that, the text is re-wrapped."""
    rows = [t for t in (_md_plain(s) for s in text.splitlines()) if t]
    if not rows:
        return []
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    if bw > 0 and bh > 0:
        chars = sum(len(r) for r in rows) + len(rows) - 1
        need = math.ceil(math.sqrt(chars * 0.4 * bh / bw))
        if need > len(rows):
            rows = _wrap(" ".join(rows), need)
    step = (y1 - y0) / len(rows)
    return [(t, (x0, y0 + k * step, x1, y0 + (k + 1) * step))
            for k, t in enumerate(rows)]


def ocr_page_frame(ocr: dict) -> tuple[float, float]:
    """The stored page frame, ``(page_w, page_h)``.

    A run imported after its node was replaced was stored with a 0 × 0 frame
    (#159). Mistral's own ``dimensions`` are then the frame its blocks live in,
    so the page can still be placed instead of being counted as missing."""
    w = float(ocr.get("page_w") or 0)
    h = float(ocr.get("page_h") or 0)
    if w > 0 and h > 0:
        return w, h
    dims = ((ocr.get("meta") or {}).get("mistral_page") or {}).get("dimensions") or {}
    return float(dims.get("width") or 0), float(dims.get("height") or 0)


def ocr_text_lines(ocr: dict, image=None) -> list[tuple[str, tuple]]:
    """``[(text, (x0, y0, x1, y1)), …]`` in the stored page frame
    (``page_w`` × ``page_h``), in reading order.

    Engines disagree on what a "line" is, and the layer must not care:

    - Apple Vision / Surya store real lines, each with its own box.
    - **Mistral stores one "line" whose box is the whole page** and whose text
      is the page's whole Markdown. Drawn as it stands, that is a font the
      height of the page on a baseline at its bottom edge, one line long,
      running off the right of the page — every consumer that clips to the
      page (PyMuPDF, pdftotext) extracts a few glyphs (#149). The geometry was
      kept all along in ``meta.mistral_page.blocks``, but in the pixel frame
      of the image SENT to Mistral (``dimensions``), which is the ``ocr_dpi``
      downsample of the page — so it is rescaled here.
    - With neither, a whole-page text is stacked over the page, which at least
      keeps every line on it.

    ``image`` (the page as a grey array, any resolution) lets a Mistral block
    be cut into its REAL lines — count, band and ink width measured on the
    page (`ocr_line_geometry`, #238); without it, or where the profile cannot
    be read, the lines are estimated (`_spread`).
    """
    page_w, page_h = ocr_page_frame(ocr)
    if page_w <= 0 or page_h <= 0:
        return []
    mp = ((ocr.get("meta") or {}).get("mistral_page") or {})
    blocks = mp.get("blocks") or []
    dims = mp.get("dimensions") or {}
    sent_w = float(dims.get("width") or 0)
    sent_h = float(dims.get("height") or 0)
    if blocks and sent_w > 0 and sent_h > 0:
        sx, sy = page_w / sent_w, page_h / sent_h
        img_scale = None
        if image is not None and getattr(image, "ndim", 0) >= 2:
            img_scale = (image.shape[1] / page_w, image.shape[0] / page_h)
        out: list[tuple[str, tuple]] = []
        for b in blocks:
            try:
                box = (float(b["top_left_x"]) * sx, float(b["top_left_y"]) * sy,
                       float(b["bottom_right_x"]) * sx,
                       float(b["bottom_right_y"]) * sy)
            except (KeyError, TypeError, ValueError):
                continue
            content = str(b.get("content") or "")
            measured = None
            if img_scale is not None:
                from aglaia.workers.ocr_line_geometry import lines_in_block
                plain = " ".join(t for t in (_md_plain(r)
                                             for r in content.splitlines()) if t)
                measured = lines_in_block(plain, box, image, img_scale)
            out.extend(measured or _spread(content, box))
        if out:
            return out
    lines = [ln for ln in (ocr.get("lines") or [])
             if ln.get("bbox") and ln.get("text")]
    if len(lines) == 1:
        x0, y0, x1, y1 = (float(v) for v in lines[0]["bbox"])
        if (x1 - x0) >= _FULL_PAGE_FRAC * page_w and \
                (y1 - y0) >= _FULL_PAGE_FRAC * page_h:
            return _spread(lines[0]["text"], (x0, y0, x1, y1))
    return [(ln["text"], tuple(float(v) for v in ln["bbox"])) for ln in lines]


#: Helvetica's mean advance width, in ems — enough to size a horizontal scale
#: that keeps an invisible run inside its box.
_HELV_EM = 0.5


def inject_ocr_layer(pdf_path: Path, ocr_per_page: list,
                     page_image=None) -> dict:
    """Overlay each page with invisible Helvetica text (render mode 3) so the
    produced PDF stays selectable / searchable.

    `ocr_per_page[i]` is `None` or an OCR result for PDF page `i`. Each run is
    sized to its line box and horizontally scaled (`Tz`) to its width, so the
    text stays on the page.

    Returns ``{"expected", "written", "missing"}``: pages whose OCR carries
    text, pages that actually received some, and the 1-based numbers of those
    that did not — so the caller can refuse to call it an OCR PDF.
    """
    stats = {"expected": 0, "written": 0, "missing": []}
    if pikepdf is None or not any(ocr_per_page):
        return stats
    with pikepdf.open(str(pdf_path), allow_overwriting_input=True) as pdf:
        font_obj = pdf.make_indirect(pikepdf.Dictionary(
            Type=Name.Font, Subtype=Name.Type1,
            BaseFont=Name("/Helvetica"), Encoding=Name.WinAnsiEncoding,
        ))
        for i, page in enumerate(pdf.pages):
            ocr = ocr_per_page[i] if i < len(ocr_per_page) else None
            if not ocr:
                continue
            has_text = any((ln.get("text") or "").strip()
                           for ln in (ocr.get("lines") or []))
            if not has_text:
                continue                    # a blank page: nothing owed
            stats["expected"] += 1
            # The page image lets Mistral blocks be cut into their real lines
            # (#238); decoded one page at a time, never the whole book.
            img = None
            has_blocks = bool(((ocr.get("meta") or {}).get("mistral_page")
                               or {}).get("blocks"))
            if page_image is not None and has_blocks:
                try:
                    img = page_image(i)
                except Exception:  # noqa: BLE001 — an undecodable image only
                    img = None     # costs the measured lines: estimate instead
            placed = ocr_text_lines(ocr, img)
            try:
                # The image's rect, not the MediaBox: with match page size
                # (#225) the image sits at an offset inside a larger page,
                # and the text must sit on the image.
                ix, iy, pw, ph = image_rect(page)
            except Exception:
                placed = []
            if not placed:
                stats["missing"].append(i + 1)
                continue
            frame_w, frame_h = ocr_page_frame(ocr)
            sx = pw / frame_w
            sy = ph / frame_h
            try:
                res = page.Resources
            except Exception:
                res = pikepdf.Dictionary()
                page.Resources = res
            if Name.Font not in res:
                res.Font = pikepdf.Dictionary()
            res.Font.AglaiaOCR = font_obj
            buf = io.BytesIO()
            buf.write(b"q\n")
            wrote = 0
            for text, (x0, y0, x1, y1) in placed:
                w = (x1 - x0) * sx
                h = (y1 - y0) * sy
                if w <= 0 or h <= 0:
                    continue
                escaped = _pdf_escape_winansi(text)
                if not escaped:
                    continue
                fs = max(2.0, h * 0.8)
                # Squeeze or stretch the run to its box width. Without it a
                # long line in a small font still overflows the page edge,
                # which is where a clipping extractor drops it.
                natural = fs * _HELV_EM * max(1, len(escaped))
                tz = max(5.0, min(400.0, 100.0 * w / natural))
                # PDF origin is bottom-left, image y runs down: put the
                # baseline near the bottom of the box so descenders sit in it.
                pdf_x = ix + x0 * sx
                pdf_y = iy + ph - y1 * sy + 0.2 * h
                buf.write(b"BT\n")
                buf.write(f"/AglaiaOCR {fs:.2f} Tf\n".encode("ascii"))
                buf.write(b"3 Tr\n")
                buf.write(f"{tz:.1f} Tz\n".encode("ascii"))
                buf.write(f"1 0 0 1 {pdf_x:.2f} {pdf_y:.2f} Tm\n"
                          .encode("ascii"))
                buf.write(b"(" + escaped + b") Tj\nET\n")
                wrote += 1
            buf.write(b"Q\n")
            if wrote:
                page.contents_add(pikepdf.Stream(pdf, buf.getvalue()))
                stats["written"] += 1
            else:
                stats["missing"].append(i + 1)
        pdf.save(str(pdf_path))
    return stats


def _resolve_bw_engine(engine: str) -> str:
    """"jbig2" when its encoder is installed, else "g4"."""
    if engine != "jbig2":
        return engine
    # Probe the actual encoder symbol, not just `import aglaia_jbig2`:
    # the repo ships an `aglaia_jbig2/` crate dir, so a bare import
    # succeeds as a *namespace package* (when the wheel isn't built)
    # while `encode_page_lossless` is missing — which silently broke
    # JBIG2 export (build raised mid-loop → no file). Importing the
    # function forces a real availability check → clean G4 fallback.
    try:
        from aglaia_jbig2 import encode_page_lossless  # noqa: F401
    except Exception:
        import sys
        print("[pdf_export] aglaia_jbig2 encoder unavailable; "
              "falling back to G4", file=sys.stderr)
        return "g4"
    return engine


def _bitonal_xobject(pdf: "pikepdf.Pdf", row, engine: str
                     ) -> tuple["pikepdf.Object", int, int]:
    """`(image XObject, width, height)` of a BW row, 1 bit per pixel."""
    im = _row_to_pil(row)
    w, h = im.width, im.height
    if engine == "jbig2":
        return _make_image_xobject(
            pdf, width=w, height=h, stream=_jbig2_compress(im),
            pdf_filter=Name.JBIG2Decode), w, h
    return _make_image_xobject(
        pdf, width=w, height=h, stream=_g4_compress(im),
        pdf_filter=Name.CCITTFaxDecode,
        decode_parms={
            "K": -1,
            "Columns": w,
            "Rows": h,
            # PIL writes TIFF G4 with Photometric=0 (white=0,
            # black=1) — set BlackIs1 to match, otherwise PDF
            # readers swap fg/bg and the page looks inverted.
            "BlackIs1": True,
        }), w, h


def build_bitonal_pdf(rows: Sequence, output_path: Path, *, engine: str = "jbig2",
                      pages: list | None = None,
                      layout: "Layout | None" = None) -> bool:
    """Build a PDF with every page in the smallest form its type allows.

    BW rows become 1-bit images; a colour or grey row among them (a cover, a
    plate) is embedded as a JPEG, as `build_native_pdf` does. The choice is
    made per page: one colour page must neither be dropped nor turn a whole
    book into JPEGs.

    `engine`, for the BW rows: "jbig2" (lossless via aglaia_jbig2; falls back
    to G4 if the module is missing) or "g4" (CCITTFaxDecode K=-1).

    `layout`: match page size (#225), as in `build_native_pdf`.

    Returns True on success. A colour row that cannot be decoded is skipped;
    `pages` receives the index of each row that became a page.
    """
    if pikepdf is None:
        raise RuntimeError(f"pikepdf required for bitonal PDF export: {_PIKEPDF_ERR}")
    engine = _resolve_bw_engine(engine)
    pdf = pikepdf.Pdf.new()
    items: list[tuple[int, object, float, float]] = []
    procset = [Name.PDF, Name.ImageB]
    for idx, row in enumerate(rows):
        if row["type"] == "BW":
            img_obj, w, h = _bitonal_xobject(pdf, row, engine)
        else:
            try:
                jpeg_bytes, w, h, cs = _row_to_jpeg(row)
            except Exception:
                continue
            img_obj = _make_jpeg_xobject(pdf, width=w, height=h,
                                         jpeg_bytes=jpeg_bytes, color_space=cs)
            procset = [Name.PDF, Name.ImageC, Name.ImageI, Name.ImageB]
        dpi = _page_dpi(row)
        items.append((idx, img_obj, 72.0 * w / dpi, 72.0 * h / dpi))
    if not items:
        return False
    _add_pages(pdf, items, layout, procset, pages)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.save(str(output_path))
    return True
