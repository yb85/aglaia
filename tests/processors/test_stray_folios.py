# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Page numbers the text detector has no box for (`PageDetector.stray_folios`).

Drawn pages only: a grey sheet on a darker table, black bars for the lines the
detector reports, and one lone mark the detector says nothing about.
"""
import cv2
import numpy as np
import pytest

from aglaia.ImageBuffer import ImageBuffer, ImageType
from aglaia.processors import PageDetector as pd_mod
from aglaia.processors.PageDetector import PageDetector, PageOption, stray_folios

DPI = 200
PAPER, TABLE, INK = 190, 90, 40
SHEET = (150, 100, 1050, 1500)
FOLIO_AT = (585, 1360)          # baseline origin, 11 mm under the last line


def _page(folio="7", at=FOLIO_AT, ink=INK, seed=0):
    """(image, line boxes): a sheet with 20 lines of text."""
    img = np.full((1650, 1200), TABLE, np.uint8)
    x0, y0, x1, y1 = SHEET
    img[y0:y1, x0:x1] = PAPER
    boxes = []
    for i in range(20):
        y = 250 + 50 * i
        for x in range(250, 950, 24):
            cv2.rectangle(img, (x, y), (x + 14, y + 20), INK, 3)
        boxes.append((250, y, 950, y + 21))
    if folio:
        cv2.putText(img, folio, at, cv2.FONT_HERSHEY_SIMPLEX, 1.0, int(ink), 3)
    noise = np.random.default_rng(seed).normal(0, 2, img.shape)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB), boxes


def _holds(boxes, x, y):
    return any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in boxes)


@pytest.mark.parametrize("folio", ["7", "1", "12", "147", "- 5 -"])
@pytest.mark.parametrize("at", [(585, 1360), (255, 1330), (585, 180)])
def test_a_page_number_is_found(folio, at):
    """Under the text, at the edge of the column, above it."""
    img, boxes = _page(folio, at)
    found = stray_folios(img, boxes, dpi=DPI)
    assert len(found) == 1
    x0, y0, x1, y1 = found[0]
    (w, h), _ = cv2.getTextSize(folio, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
    assert abs(x0 - at[0]) < 8 and abs(y1 - at[1]) < 8
    assert abs((x1 - x0) - w) < 14 and abs((y1 - y0) - h) < 10


def test_a_bare_margin_gives_nothing():
    img, boxes = _page(folio=None)
    assert stray_folios(img, boxes, dpi=DPI) == []


def test_show_through_is_too_pale():
    img, boxes = _page(ink=PAPER - 54)
    assert stray_folios(img, boxes, dpi=DPI) == []


def test_a_speck_is_too_small():
    img, boxes = _page(folio=None)
    cv2.circle(img, (600, 1350), 4, (INK,) * 3, -1)
    assert stray_folios(img, boxes, dpi=DPI) == []


def test_a_mark_on_the_table_is_off_the_page():
    """Same mark, same contrast, but the edge of the sheet is in between."""
    img, boxes = _page(folio=None)
    img[1330:] = TABLE + 20
    for y, n in ((1290, 1), (1390, 0)):
        im = img.copy()
        cv2.putText(im, "7", (585, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)
        assert len(stray_folios(im, boxes, dpi=DPI)) == n


def test_a_mark_against_a_finger_is_left_out():
    img, boxes = _page()
    cv2.circle(img, (690, 1350), 80, (150, 100, 90), -1)
    assert stray_folios(img, boxes, dpi=DPI) == []


def test_the_spine_shadow_is_no_page_number():
    """The dark wedge between two leaves at the foot of the spine."""
    img, boxes = _page(folio=None)
    cv2.fillPoly(img, [np.array([(590, 1500), (600, 1470), (610, 1500)])],
                 (TABLE,) * 3)
    assert stray_folios(img, boxes, dpi=DPI) == []


def test_it_stays_on_its_side_of_the_gutter():
    img, boxes = _page(at=(960, 1360))
    assert stray_folios(img, boxes, dpi=DPI)
    assert stray_folios(img, boxes, dpi=DPI, x_limits=(0, 970)) == []


class _Blind:
    """A detector that sees the lines and not the page number."""
    unclip_ratio = 0.0
    uses_gpu = False

    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, img):
        return list(self.boxes)


@pytest.mark.parametrize("hull", [True, False])
def test_the_page_number_is_inside_the_page(monkeypatch, hull):
    """End to end, on any backend: the digit is in the child's ROI, and
    nothing changes for a page without one."""
    def run(folio):
        img, boxes = _page(folio)
        monkeypatch.setattr(pd_mod, "get_backend", lambda _n: _Blind(boxes))
        det = PageDetector(PageOption(margin_mm=2.0, roi_hull=hull))
        child, = det.process(ImageBuffer(img, ImageType.COLOR, dpi=DPI,
                                         filestem="t"))
        x, y = child.meta["parent_crop_xywh"][:2]
        return np.float32(np.add(child.meta["roi"], (x, y))), det.last_stats

    roi, stats = run("7")
    for corner in ((587, 1338), (603, 1338), (590, 1360)):
        assert cv2.pointPolygonTest(roi, corner, False) > 0
    assert stats["folios"] == 1

    bare, stats = run(None)
    assert bare[:, 1].max() < 1260 and "folios" not in stats
