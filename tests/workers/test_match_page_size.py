# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""PDF export "Match page size" (#225).

One MediaBox for every non-excluded page (max width × max height, taken
independently), the image drawn at its own size at an offset — no pixel added
— and the OCR layer following the image, not the page."""
import io
import zipfile

import pikepdf
import pypdfium2 as pdfium
import pytest
from PIL import Image

from aglaia.storage.db import open_db
from aglaia.storage.repo import (BranchRepo, ImageRepo, NodeRepo, OcrRepo,
                                 PipelineRepo, ScanRepo)
from aglaia.workers import pdf_export
from aglaia.workers.cli import _parse_export_arg, match_page_from_params
from aglaia.workers.page_geometry import (ExcludeListError, Label, Layout,
                                          MatchPageSize, parse_exclude, place,
                                          resolve_exclude)
from aglaia.workers.PDFprocessor import create_pdf_from_db

DPI = 72.0          # 1 px = 1 pt: sizes read straight off the MediaBox


# ── exclude list ─────────────────────────────────────────────────────

def test_parse_single_page_label():
    assert parse_exclude("11a") == [(Label(11, "A"), Label(11, "A"))]


def test_parse_bare_scan_number():
    assert parse_exclude("22") == [(Label(22), Label(22))]


def test_parse_upper_case_letter():
    assert parse_exclude("34B") == [(Label(34, "B"), Label(34, "B"))]


def test_parse_range():
    assert parse_exclude("40b-45a") == [(Label(40, "B"), Label(45, "A"))]


def test_parse_spaces_and_empty_entries():
    assert parse_exclude(" 11a ,  22 ,, 40b - 45a ") == [
        (Label(11, "A"), Label(11, "A")), (Label(22), Label(22)),
        (Label(40, "B"), Label(45, "A"))]
    assert parse_exclude("") == []


@pytest.mark.parametrize("bad", ["abc", "11aa", "a11", "11a-", "-3",
                                 "1-2-3", "11;12", "11.5"])
def test_parse_rejects_bad_input(bad):
    with pytest.raises(ExcludeListError):
        parse_exclude(bad)


KEYS = [(10, ""), (11, "A"), (11, "B"), (12, "A"), (12, "B"), (13, "")]


def test_resolve_labels_against_reading_order():
    assert resolve_exclude("11a", KEYS) == {1}
    assert resolve_exclude("12", KEYS) == {3, 4}
    assert resolve_exclude("11b-12a", KEYS) == {2, 3}
    assert resolve_exclude("11-12", KEYS) == {1, 2, 3, 4}
    assert resolve_exclude("10, 13", KEYS) == {0, 5}


@pytest.mark.parametrize("bad", ["14", "10a", "12b-11a"])
def test_resolve_refuses_unknown_pages_and_backward_ranges(bad):
    with pytest.raises(ExcludeListError):
        resolve_exclude(bad, KEYS)


# ── placement (pure) ─────────────────────────────────────────────────

SIZES = [(0, 400.0, 600.0), (1, 420.0, 580.0), (2, 900.0, 300.0)]


def test_no_layout_is_each_image_its_own_page():
    assert [(p.page_w, p.page_h, p.x, p.y) for p in place(SIZES, None)] == [
        (400, 600, 0, 0), (420, 580, 0, 0), (900, 300, 0, 0)]


def test_page_size_is_the_independent_max_over_kept_pages():
    spots = place(SIZES[:2], Layout("top", "left"))
    assert {(p.page_w, p.page_h) for p in spots} == {(420, 600)}


def test_excluded_page_keeps_its_size_and_does_not_count():
    spots = place(SIZES, Layout("center", "center", excluded={2}))
    assert (spots[2].page_w, spots[2].page_h, spots[2].x, spots[2].y) == \
        (900, 300, 0, 0)
    assert (spots[0].page_w, spots[0].page_h) == (420, 600)


@pytest.mark.parametrize("valign,halign,xy", [
    ("top", "left", (0, 0)), ("center", "center", (10, 0)),
    ("bottom", "right", (20, 0)), ("auto", "center", (10, 0))])
def test_alignment_of_the_widest_and_tallest(valign, halign, xy):
    # page 0 is 400 × 600 in a 420 × 600 frame: only x moves.
    assert (place(SIZES[:2], Layout(valign, halign))[0].x,
            place(SIZES[:2], Layout(valign, halign))[0].y) == xy


@pytest.mark.parametrize("valign,y", [("top", 0), ("center", 10),
                                      ("bottom", 20)])
def test_vertical_alignment_in_pdf_coordinates(valign, y):
    # page 1 is 580 tall in a 600 frame. PDF y runs up: top → y = 20.
    assert place(SIZES[:2], Layout(valign, "left"))[1].y == 20 - y


# ── CLI spec ─────────────────────────────────────────────────────────

def test_cli_spec_parses_match_options():
    [task] = _parse_export_arg(
        'pdf:g4:match=1:exclude="11a,40b-45a":valign=top:halign=right')
    mp = match_page_from_params(task.params)
    assert mp == MatchPageSize("11a,40b-45a", "top", "right")
    assert match_page_from_params({}) is None
    assert match_page_from_params({"match": "0"}) is None


@pytest.mark.parametrize("spec", ["pdf:match=1:valign=middle",
                                  "pdf:match=1:exclude=11aa",
                                  "textpack:match=maybe"])
def test_cli_spec_refuses_bad_match_options(spec):
    with pytest.raises(SystemExit):
        _parse_export_arg(spec)


# ── builders ─────────────────────────────────────────────────────────

def _row(w, h, kind, scan, branch=""):
    buf = io.BytesIO()
    if kind == "BW":
        Image.new("1", (w, h), 1).save(buf, "PNG")
        fmt = "PNG"
    else:
        Image.new("RGB", (w, h), (200, 180, 160)).save(buf, "JPEG")
        fmt = "JPG"
    return {"blob": buf.getvalue(), "dpi": DPI, "type": kind, "format": fmt,
            "width": w, "height": h, "scan_idx": scan, "branch_path": branch}


ROW_SIZES = [(400, 600), (420, 580), (900, 300)]


def _build(kind, layout, out):
    rows = [_row(w, h, kind, i + 1) for i, (w, h) in enumerate(ROW_SIZES)]
    if kind == "BW":
        assert pdf_export.build_bitonal_pdf(rows, out, engine="g4",
                                            layout=layout)
    else:
        assert pdf_export.build_native_pdf(rows, out, layout=layout)
    return pikepdf.open(str(out))


def _box(page):
    return tuple(round(float(v), 3) for v in page.mediabox)


@pytest.mark.parametrize("kind", ["BW", "COLOR"])
def test_toggle_off_pins_todays_pages(kind, tmp_path):
    pdf = _build(kind, None, tmp_path / "o.pdf")
    assert [_box(p) for p in pdf.pages] == [
        (0, 0, w, h) for w, h in ROW_SIZES]
    for page, (w, h) in zip(pdf.pages, ROW_SIZES):
        assert page.Contents.read_bytes() == \
            f"q\n{w:.4f} 0 0 {h:.4f} 0 0 cm\n/Im0 Do\nQ\n".encode()


@pytest.mark.parametrize("kind", ["BW", "COLOR"])
def test_match_gives_one_size_and_keeps_images_unchanged(kind, tmp_path):
    off = _build(kind, None, tmp_path / "off.pdf")
    on = _build(kind, Layout("bottom", "right", excluded={2}),
                tmp_path / "on.pdf")
    boxes = [_box(p) for p in on.pages]
    assert boxes[0] == boxes[1] == (0, 0, 420, 600)
    assert boxes[2] == (0, 0, 900, 300)                   # excluded
    for a, b in zip(off.pages, on.pages):
        ia, ib = a.Resources.XObject.Im0, b.Resources.XObject.Im0
        assert ia.read_raw_bytes() == ib.read_raw_bytes()
        assert (ia.Width, ia.Height) == (ib.Width, ib.Height)
    # bottom/right: page 0 (400 × 600) sits at x = 20, page 1 (420 × 580) at y = 0
    assert pdf_export.image_rect(on.pages[0]) == (20, 0, 400, 600)
    assert pdf_export.image_rect(on.pages[1]) == (0, 0, 420, 580)
    assert pdf_export.image_rect(on.pages[2]) == (0, 0, 900, 300)


# ── OCR layer follows the image ──────────────────────────────────────

WORD = "Alphabet"
WORD_BOX = (60, 100, 260, 130)          # image pixels, from the top-left


def _apple_result(w, h):
    return {"engine": "apple_vision", "languages": ["fr"],
            "page_w": w, "page_h": h,
            "lines": [{"text": WORD, "bbox": list(WORD_BOX),
                       "confidence": 1.0}]}


def _project(tmp_path, kind):
    """Three scans of different sizes, each with one OCR'd word."""
    db = open_db(str(tmp_path / "p.agl"))
    pv = PipelineRepo(db).upsert("name: t\npipeline: []\n", "t", 0)
    for i, (w, h) in enumerate(ROW_SIZES):
        r = _row(w, h, kind, 0)
        scan = ScanRepo(db).create("import", pv)
        img = ImageRepo(db).insert(r["blob"], r["format"], kind, w, h, DPI)
        node = NodeRepo(db).insert(
            scan_id=scan, parent_id=None, pipeline_version_id=pv, step_idx=0,
            step_name=None, processor_name=None, branch_label=None, depth=0,
            filestem=f"p{i}", image_id=img)
        BranchRepo(db).upsert(scan, "", node)
        run = OcrRepo(db).start(scan_id=scan, node_id=node, branch_path="",
                                engine="apple_vision", languages=["fr"])
        OcrRepo(db).finish(run, _apple_result(w, h))
    db.commit()
    return db


def _word_in_image(pdf_path):
    """Per page: where WORD's first glyph sits, relative to the placed image's
    lower-left corner (PDF points), and the image rect itself."""
    rects = [pdf_export.image_rect(p) for p in pikepdf.open(str(pdf_path)).pages]
    doc = pdfium.PdfDocument(str(pdf_path))
    out = []
    for i, (ix, iy, _w, _h) in enumerate(rects):
        tp = doc[i].get_textpage()
        hit = tp.search(WORD).get_next()
        assert hit is not None, f"{WORD} not on page {i + 1}"
        left, bottom, _r, _t = tp.get_charbox(hit[0])
        out.append((round(left - ix, 2), round(bottom - iy, 2)))
    return out, rects


def _scan_labels(db):
    return [int(r["idx"]) for r in db.execute("SELECT idx FROM scans ORDER BY idx")]


@pytest.mark.parametrize("kind,comp", [("BW", "g4"), ("COLOR", "native")])
@pytest.mark.parametrize("valign", ["top", "center", "bottom", "auto"])
def test_ocr_word_lands_on_the_same_image_pixels(tmp_path, kind, comp, valign):
    db = _project(tmp_path, kind)
    off, on = tmp_path / "off.pdf", tmp_path / "on.pdf"
    assert create_pdf_from_db(db, off, compression=comp, add_ocr_layer=True)
    last = _scan_labels(db)[-1]
    assert create_pdf_from_db(
        db, on, compression=comp, add_ocr_layer=True,
        match_page=MatchPageSize(exclude=str(last), valign=valign,
                                 halign="right"))
    pos_off, rects_off = _word_in_image(off)
    pos_on, rects_on = _word_in_image(on)
    assert rects_on != rects_off                 # the images did move …
    assert pos_on == pos_off                     # … and the text with them
    # and the glyph sits on the word's box: x0 of the box, inside its rows.
    for (dx, dy), (_x, _y, _w, h) in zip(pos_on, rects_on):
        assert abs(dx - WORD_BOX[0]) < 2
        assert h - WORD_BOX[3] - 1 <= dy <= h - WORD_BOX[1]


def test_textpack_source_pdf_gets_the_matched_page_size(tmp_path):
    from aglaia.workers.textpack_export import write_textpack
    db = _project(tmp_path, "BW")
    out = tmp_path / "book.textpack"
    write_textpack(db, out, compression="g4",
                   match_page=MatchPageSize(valign="top", halign="right"))
    with zipfile.ZipFile(out) as z:
        [name] = [n for n in z.namelist() if n.endswith("assets/source.pdf")]
        pdf_path = tmp_path / "source.pdf"
        pdf_path.write_bytes(z.read(name))
    pdf = pikepdf.open(str(pdf_path))
    assert {_box(p) for p in pdf.pages} == {(0, 0, 900, 600)}
    pos, rects = _word_in_image(pdf_path)
    assert rects[1] == (480, 20, 420, 580)        # top/right inside 900 × 600
    for (dx, _dy) in pos:
        assert abs(dx - WORD_BOX[0]) < 2


def test_an_exclude_label_with_no_page_refuses_the_export(tmp_path):
    db = _project(tmp_path, "BW")
    with pytest.raises(ExcludeListError):
        create_pdf_from_db(db, tmp_path / "o.pdf", compression="g4",
                           match_page=MatchPageSize(exclude="999"))


# ── Inspect: page sizes as points (#228) ─────────────────────────────

from aglaia.workers.page_geometry import (MM_PER_PT, ToggleRefused,   # noqa: E402
                                          matched_size, page_label,
                                          page_points, toggle_page)

PTS_KEYS = [(10, ""), (11, "A"), (11, "B"), (12, "A"), (12, "B"), (13, "")]
PTS = page_points([(k, w, h) for k, (w, h) in zip(
    PTS_KEYS, [(400, 600), (420, 580), (410, 900), (400, 600), (1200, 610),
               (400, 600)])])


def test_points_carry_label_and_size_in_mm():
    assert [p.label for p in PTS] == ["10", "11a", "11b", "12a", "12b", "13"]
    assert abs(PTS[1].w_mm - 420 * MM_PER_PT) < 1e-9
    assert abs(PTS[2].h_mm - 900 * 25.4 / 72) < 1e-9
    assert page_label((11, "AB")) is None


def test_matched_size_and_the_pages_that_set_it():
    s = matched_size(PTS, set())
    assert (s.sets_w, s.sets_h) == ({4}, {2})
    assert abs(s.w_mm - 1200 * MM_PER_PT) < 1e-9
    s = matched_size(PTS, {2, 4})
    assert s.sets_w == {1}
    assert s.sets_h == {0, 3, 5}
    assert matched_size(PTS, set(range(6))) is None


def test_toggle_appends_and_removes_single_entries():
    assert toggle_page("", PTS_KEYS, 2) == "11b"
    assert toggle_page("11b", PTS_KEYS, 4) == "11b, 12b"
    assert toggle_page("11b,  12b", PTS_KEYS, 2) == "12b"
    # a bare number naming a one-page scan is that page's own entry
    assert toggle_page("10, 12b", PTS_KEYS, 0) == "12b"
    # ranges stay as typed when another page is added
    assert toggle_page("11a-12a", PTS_KEYS, 4) == "11a-12a, 12b"


@pytest.mark.parametrize("text,index,entry", [
    ("11a-12a", 2, "11a-12a"),      # inside a typed range
    ("12", 3, "12"),                # a bare number covering two pages
])
def test_toggle_refuses_to_cut_a_range(text, index, entry):
    with pytest.raises(ToggleRefused) as e:
        toggle_page(text, PTS_KEYS, index)
    assert e.value.entry == entry


def test_exclude_errors_carry_a_code_for_translation():
    with pytest.raises(ExcludeListError) as e:
        parse_exclude("11a, 4x4")
    assert e.value.code == "not_label" and e.value.params == {"entry": "4x4"}
    assert str(e.value) == "not a page label: '4x4'"
    with pytest.raises(ExcludeListError) as e:
        resolve_exclude("12b-11a", KEYS)
    assert e.value.code == "backwards"
    assert e.value.params == {"lo": "12b", "hi": "11a"}
