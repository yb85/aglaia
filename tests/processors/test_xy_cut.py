# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""XY-cut X-projection page splitter.

Groups text-detection boxes into columns/pages at vertical whitespace gutters
wider than `min_gap_frac × page_w`. Replaces the old pairwise x-overlap
clustering, whose ANY-gap split orphaned a flush page-number box into its own
page (the DBnet 2-up mis-split)."""

from __future__ import annotations

from aglaia.processors.PageDetector import xy_cut

W = 1920


def _col(x0, x1, n=15, y0=300, dy=40):
    return [(x0, y0 + dy * i, x1, y0 + 18 + dy * i) for i in range(n)]


def test_empty():
    assert xy_cut([], page_w=W) == []


def test_single_page_one_group():
    out = xy_cut(_col(200, 1700), page_w=W)
    assert len(out) == 1
    assert out[0][0] == 200 and out[0][2] == 1700


def test_two_page_spread_splits_at_gutter():
    out = xy_cut(_col(354, 874) + _col(977, 1510), page_w=W)
    assert len(out) == 2
    assert out[0][2] <= 900 and out[1][0] >= 950   # split at the gutter


def test_flush_page_number_speck_folds_into_column():
    # The regression: a page-number box touching the body column (0 px gap)
    # must NOT become its own group — it rides with the left page.
    speck = (340, 90, 354, 98)
    out = xy_cut([speck] + _col(354, 874) + _col(977, 1510), page_w=W)
    assert len(out) == 2, f"speck must not spawn a 3rd group: {out}"
    left = min(out, key=lambda r: r[0])
    assert left[0] == 340 and left[2] == 874   # speck absorbed into left bounds


def test_sub_gutter_gap_does_not_split():
    # A gap narrower than min_gap_frac × W (here 2% = 38 px) stays one column.
    out = xy_cut(_col(200, 700) + _col(720, 1200), page_w=W, min_gap_frac=0.02)
    assert len(out) == 1, f"20 px gap < 38 px gutter must not split: {out}"


def test_real_gutter_above_threshold_splits():
    # Same columns, but now a 120 px gap (> 38 px) is a real gutter.
    out = xy_cut(_col(200, 700) + _col(820, 1320), page_w=W, min_gap_frac=0.02)
    assert len(out) == 2


def test_three_columns():
    out = xy_cut(_col(100, 500) + _col(700, 1100) + _col(1300, 1700), page_w=W)
    assert len(out) == 3
    assert [r[0] for r in out] == sorted(r[0] for r in out)   # left→right


def test_one_line_bridging_the_gutter_does_not_fuse_the_spread():
    """One line end crossing the crease used to fuse the two pages: the
    gutter was "a band no box covers". On a full spread one stray box among
    30 is tolerated."""
    left, right = _col(354, 874), _col(977, 1510)
    bridge = (600, 380, 1000, 398)        # body-height line across the gutter
    out = xy_cut(left + [bridge] + right, page_w=W)
    assert len(out) == 2, out
    assert out[0][2] >= 1000 or out[1][0] <= 600   # the bridge rides along


def test_a_title_across_two_columns_keeps_the_page_whole():
    """A display line spanning both columns of one page is part of it, not a
    stray: it is never tolerated."""
    title = (200, 100, 1300, 160)          # 3× the line height
    out = xy_cut([title] + _col(200, 700) + _col(820, 1300), page_w=W)
    assert len(out) == 1, out


def test_a_sparse_page_gets_no_tolerance():
    """A title page or a chapter end: under 20 boxes, every box counts, so a
    short line joining two short blocks keeps them one page."""
    blocks = _col(300, 700, n=6) + _col(820, 1200, n=6)
    bridge = (650, 600, 870, 618)
    assert len(xy_cut(blocks + [bridge], page_w=W)) == 1


def test_a_lone_heading_on_the_facing_page_stays_a_page():
    """The tolerance is for boxes that BRIDGE. A single box over no covered
    column (a chapter heading alone on the right page) is an island and
    keeps its own run, as before."""
    heading = (1250, 400, 1400, 450)
    out = xy_cut(_col(354, 874, n=30, dy=20) + [heading], page_w=W)
    assert len(out) == 2, out
