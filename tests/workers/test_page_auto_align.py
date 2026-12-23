# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""valign=auto for match page size (#226) — synthetic series.

Units are PDF points. A page image is 600 high (the PDF page 640), its text
block 480 high; "top" is where the text starts in the image."""
import io

from PIL import Image, ImageDraw

from aglaia.workers.page_auto_align import (PageText, fit_runs,
                                            plan_vertical_offsets,
                                            text_box_from_ink,
                                            text_box_from_ocr)
from aglaia.workers.page_geometry import Layout, place

H_IMG, H_PAGE, BLOCK = 600.0, 640.0, 480.0


def full(top, h=H_IMG):
    return PageText(h, top, top + BLOCK)


def text_tops(pages, plan):
    """Where each page's text top lands on the PDF page."""
    return [g + p.top if p.top is not None else None
            for p, g in zip(pages, plan.offsets)]


def test_constant_top_is_one_run_and_one_line():
    pages = [full(60 + (i % 3) * 1.5) for i in range(12)]   # 1.5 pt jitter
    plan = plan_vertical_offsets(pages, H_PAGE)
    assert len(plan.runs) == 1
    assert set(plan.classes) == {"full"}
    # the run's level is used, not each page's jitter: one offset for all
    assert len({round(g, 6) for g in plan.offsets}) == 1


def test_book_move_mid_book_makes_two_runs_and_aligns_both():
    pages = [full(60)] * 8 + [full(90)] * 8       # moved 30 pt after page 8
    plan = plan_vertical_offsets(pages, H_PAGE)
    assert [(r.start, r.end) for r in plan.runs] == [(0, 7), (8, 15)]
    lands = text_tops(pages, plan)
    assert max(lands) - min(lands) < 1e-6
    assert plan.clamped == plan.fallback == 0


def test_outliers_inside_a_run_do_not_break_it_nor_move_their_page():
    tops = [60] * 5 + [85] + [60] * 4 + [40, 41] + [60] * 4
    pages = [full(t) for t in tops]
    plan = plan_vertical_offsets(pages, H_PAGE)
    assert len(plan.runs) == 1
    # an outlier page keeps the run's offset (its own top was mis-measured)
    assert len({round(g, 6) for g in plan.offsets}) == 1


def test_fit_runs_needs_a_sustained_jump():
    s = list(enumerate([10, 10, 10, 30, 30, 10, 10, 30, 30, 30, 30]))
    runs = fit_runs(s, tol=3)
    assert [(r.start, r.end, r.value) for r in runs] == [(0, 6, 10),
                                                         (7, 10, 30)]


def test_chapter_head_lands_on_the_bottom_line():
    pages = [full(60)] * 6 + [PageText(H_IMG, 300, 540)] + [full(60)] * 6
    plan = plan_vertical_offsets(pages, H_PAGE)
    assert plan.classes[6] == "chapter"
    assert plan.bottom is not None
    bottoms = [g + p.bottom for p, g in zip(pages, plan.offsets)]
    assert abs(bottoms[6] - bottoms[0]) < 1e-6


def test_chapter_head_keeps_the_run_offset_without_a_stable_bottom():
    # full pages whose bottoms disagree (block heights vary a lot)
    pages = [PageText(H_IMG, 60, 60 + h) for h in (480, 430, 470, 420, 480,
                                                   425, 475)]
    pages.insert(3, PageText(H_IMG, 300, 540))
    plan = plan_vertical_offsets(pages, H_PAGE)
    assert plan.classes[3] == "chapter"
    assert plan.bottom is None
    assert abs(plan.offsets[3] - plan.offsets[0]) < 1e-6


def test_short_page_follows_the_top():
    pages = [full(60)] * 5 + [PageText(H_IMG, 61, 200)] + [full(60)] * 5
    plan = plan_vertical_offsets(pages, H_PAGE)
    assert plan.classes[5] == "short"
    lands = text_tops(pages, plan)
    assert abs(lands[5] - lands[0]) < 2


def test_empty_page_takes_the_next_pages_offset():
    # the book moves right after the blank page: the blank goes with the next
    pages = [full(60)] * 5 + [PageText(H_IMG)] + [full(90)] * 5
    plan = plan_vertical_offsets(pages, H_PAGE)
    assert plan.classes[5] == "empty"
    assert plan.offsets[5] == plan.offsets[6]
    assert plan.offsets[5] != plan.offsets[4]


def test_trailing_empty_page_takes_the_previous_offset():
    pages = [full(60)] * 5 + [PageText(H_IMG, 10, 11)]     # a speck, no text
    plan = plan_vertical_offsets(pages, H_PAGE)
    assert plan.classes[5] == "empty"
    assert plan.offsets[5] == plan.offsets[4]


def test_clamping_keeps_the_image_on_the_page_and_falls_back_when_large():
    # Three runs no single line can serve (an image 600 high moves at most
    # 40 in a 640 page). The run at 200 is ~100 away from the line: centred.
    pages = [full(60)] * 8 + [full(105)] * 4 + [full(200)] * 4
    plan = plan_vertical_offsets(pages, H_PAGE)
    assert len(plan.runs) == 3
    for p, g in zip(pages, plan.offsets):
        assert -1e-6 <= g <= H_PAGE - p.height + 1e-6
    assert plan.fallback == 4
    assert plan.offsets[12:] == [20.0] * 4              # fell back to centre
    assert plan.clamped >= 4
    assert f"clamped {plan.clamped}, centred 4" in plan.summary()


def test_a_page_as_tall_as_the_book_is_clamped_not_followed():
    # It cannot move; the others stay centred rather than all pinned to it.
    pages = [full(60)] * 6 + [PageText(H_PAGE, 60, 60 + BLOCK)] + \
        [full(60)] * 6
    plan = plan_vertical_offsets(pages, H_PAGE)
    assert plan.offsets[0] == 20.0 and plan.offsets[6] == 0.0
    assert plan.clamped == 1 and plan.fallback == 0


def test_no_text_anywhere_is_centred():
    pages = [PageText(H_IMG)] * 3
    plan = plan_vertical_offsets(pages, H_PAGE)
    assert plan.offsets == [20.0] * 3


def test_place_uses_the_plan_for_auto():
    sizes = [(0, 400.0, 600.0), (1, 400.0, 640.0), (2, 400.0, 600.0)]
    boxes = {0: (0.1, 0.9), 1: (60 / 640, (60 + 480) / 640), 2: (0.1, 0.9)}
    layout = Layout("auto", "center", text_boxes=boxes)
    spots = place(sizes, layout)
    # text tops (page frame, from the top) agree across the movable pages;
    # the page as tall as the book cannot move and is clamped
    tops = [640 - s.y - h + boxes[i][0] * h
            for (i, _w, h), s in zip(sizes, spots)]
    assert abs(tops[0] - tops[2]) < 1e-6 and tops[0] == 80.0
    assert spots[1].y == 0
    assert "top run" in layout.summary


def test_text_box_from_ocr_unions_the_lines():
    ocr = {"page_w": 1000, "page_h": 2000, "lines": [
        {"text": "Titre", "bbox": [100, 200, 900, 260]},
        {"text": ".", "bbox": [500, 1990, 505, 1995]},          # a speck
        {"text": "Dernière ligne", "bbox": [100, 1700, 900, 1760]}]}
    assert text_box_from_ocr(ocr) == (0.1, 0.88)


def test_text_box_from_ocr_refuses_a_geometry_free_page():
    ocr = {"page_w": 1000, "page_h": 2000, "lines": [
        {"text": "toute la page", "bbox": [0, 0, 1000, 2000]}]}
    assert text_box_from_ocr(ocr) is None


def test_text_box_from_ink_ignores_specks_and_borders():
    im = Image.new("L", (500, 1000), 255)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 499, 10], fill=0)            # scan edge, in the border
    d.rectangle([100, 200, 400, 790], fill=0)       # the text block
    d.point([(250, 900)], fill=0)                   # a speck
    buf = io.BytesIO()
    im.save(buf, "PNG")
    top, bottom = text_box_from_ink(buf.getvalue())
    assert abs(top - 0.2) < 0.01 and abs(bottom - 0.79) < 0.01
    blank = io.BytesIO()
    Image.new("L", (500, 1000), 255).save(blank, "PNG")
    assert text_box_from_ink(blank.getvalue()) is None


# ── pages cut tight to their text: the scan frame classifies ─────────

def tight(scan_top, block, h_extra=20.0):
    """A page cut to its text (10 pt margin), whose text started at
    `scan_top` in the scan."""
    return PageText(block + h_extra, 10.0, 10.0 + block,
                    origin=scan_top - 10.0)


def test_tight_crop_chapter_head_is_found_in_the_scan_frame():
    pages = [tight(60, BLOCK)] * 5 + [tight(300, 240)] + [tight(60, BLOCK)] * 5
    # in its own image the head starts at the top, like every page …
    image_only = [PageText(p.height, p.top, p.bottom) for p in pages]
    assert plan_vertical_offsets(image_only, H_PAGE).classes[5] == "short"
    # … the scan says it started 240 pt lower
    plan = plan_vertical_offsets(pages, H_PAGE)
    assert plan.classes[5] == "chapter"
    assert "scan frame" in plan.summary()
    bottoms = [g + p.bottom for p, g in zip(pages, plan.offsets)]
    assert abs(bottoms[5] - bottoms[0]) < 1e-6          # bottom magnet


def test_tight_crop_chapter_head_keeps_its_drop_without_a_bottom_line():
    blocks = [480, 430, 470, 420, 480, 425]              # bottoms disagree
    pages = [tight(60, b) for b in blocks]
    pages.insert(3, tight(200, 200))                     # dropped by 140
    plan = plan_vertical_offsets(pages, 560.0)
    assert plan.classes[3] == "chapter" and plan.bottom is None
    lands = text_tops(pages, plan)
    assert abs(lands[3] - lands[0] - 140) < 1e-6
    assert max(lands[i] for i in (0, 1, 2, 4, 5, 6)) - \
        min(lands[i] for i in (0, 1, 2, 4, 5, 6)) < 1e-6


def test_tight_crop_short_page_starts_at_the_usual_top():
    pages = [tight(60, BLOCK)] * 5 + [tight(61, 150)] + [tight(60, BLOCK)] * 5
    plan = plan_vertical_offsets(pages, H_PAGE)
    assert plan.classes[5] == "short"
    lands = text_tops(pages, plan)
    assert abs(lands[5] - lands[0]) < 1e-6


def _centre(pages, plan, i):
    """Centre of page i's text, as a fraction of the full text block."""
    top = plan.offsets[0] + pages[0].top
    p = pages[i]
    return (plan.offsets[i] + (p.top + p.bottom) / 2 - top) / BLOCK


def test_a_title_page_goes_to_the_nearest_quarter_not_the_foot():
    # one line each, dropped on paper by a third, a half and four fifths
    for drop, magnet in ((0.30, 0.25), (0.46, 0.50), (0.53, 0.50), (0.80, 0.75)):
        title = tight(60 + drop * BLOCK - 12.5, 25)
        pages = [tight(60, BLOCK)] * 5 + [title] + [tight(60, BLOCK)] * 5
        plan = plan_vertical_offsets(pages, H_PAGE)
        assert plan.classes[5] == "chapter" and plan.bottom is not None
        assert abs(_centre(pages, plan, 5) - magnet) < 1e-6


def test_a_title_page_in_an_uncut_image_goes_to_the_grid_too():
    pages = [full(60)] * 5 + [PageText(H_IMG, 300, 325)] + [full(60)] * 5
    plan = plan_vertical_offsets(pages, H_PAGE)
    assert abs(_centre(pages, plan, 5) - 0.5) < 1e-6


def test_the_top_and_the_foot_win_over_a_nearer_quarter():
    book = [tight(60, BLOCK)] * 5
    # centre at 0.72, right by ¾, but the text ends 8 % above the foot
    low = tight(60 + 0.52 * BLOCK, 0.40 * BLOCK)
    # centre at 0.24, right by ¼, but the text starts 6 % below the top
    high = tight(60 + 0.06 * BLOCK, 0.36 * BLOCK)
    pages = [*book, low, *book, high, *book]
    plan = plan_vertical_offsets(pages, H_PAGE)
    tops = text_tops(pages, plan)
    bottoms = [g + p.bottom for p, g in zip(pages, plan.offsets)]
    assert abs(bottoms[5] - bottoms[0]) < 1e-6
    assert abs(tops[11] - tops[0]) < 1e-6
