# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The x-height DPI estimate (#219)."""

from __future__ import annotations

import pytest

from aglaia.workers import pdf_dpi
from tests.text_pages import blank_page, text_page

pytest.importorskip("matplotlib")


@pytest.mark.parametrize("dpi", [200, 300, 400])
def test_11pt_text_reads_within_15_percent(dpi):
    est = pdf_dpi.estimate_page(text_page(dpi))
    assert est is not None
    assert abs(est.dpi - dpi) / dpi <= 0.15, est


def test_a_blank_page_gives_none():
    assert pdf_dpi.estimate_page(blank_page(300)) is None


def test_a_page_with_a_small_text_block_does_not_qualify():
    """A chapter opening: a few lines at the top, the rest blank."""
    import numpy as np
    page = blank_page(300)
    text = text_page(300)
    h = page.shape[0]
    page[: h // 4] = text[: h // 4]
    assert pdf_dpi.estimate_page(page) is None
    assert pdf_dpi.estimate_page(np.ascontiguousarray(text)) is not None


def test_middle_out_order_and_cap():
    assert list(pdf_dpi.middle_out(7)) == [3, 4, 2, 5, 1, 6, 0]
    assert list(pdf_dpi.middle_out(1)) == [0]
    assert list(pdf_dpi.middle_out(0)) == []
    assert len(list(pdf_dpi.middle_out(200, cap=15))) == 15


def test_blank_middle_page_reads_from_its_neighbours():
    pages = {i: text_page(300, seed=i) for i in (0, 1, 3, 4)}
    pages[2] = blank_page(300)
    seen = []

    def render(i):
        seen.append(i)
        return pages[i]

    est = pdf_dpi.estimate_pages(5, render)
    assert est is not None
    assert seen[0] == 2 and 2 not in est.pages
    assert sorted(est.pages) == [0, 1, 3, 4]
    assert abs(est.dpi - 300) / 300 <= 0.15
    assert 0.0 < est.confidence <= 1.0
    assert pdf_dpi.first_qualifying_page(5, lambda i: pages[i]) == 3


def test_all_blank_book_gives_none_and_examines_at_most_the_cap():
    seen = []

    def render(i):
        seen.append(i)
        return blank_page(100)

    assert pdf_dpi.estimate_pages(40, render) is None
    assert len(seen) == pdf_dpi.MAX_EXAMINED
    assert pdf_dpi.first_qualifying_page(40, render) == 20
