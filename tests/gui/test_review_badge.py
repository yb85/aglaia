# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Pages flagged for review are easy to find in the card grid (#249).

A flag the user cannot find is no better than the SUCCESS it replaced: the
page gets a badge whose tooltip says why, and the grid can be narrowed to the
cards that carry one.
"""
import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QLabel, QWidget

from aglaia.gui.colors import COLOR_REVIEW
from aglaia.gui.FlowLayout import FlowLayout
from aglaia.gui.ScanItemWidget import ScanItemWidget
from aglaia.gui.widgets import ReviewBadge, review_tooltip


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class _Loader:
    """Stands in for the ThumbLoader: no thumbnail is ever ready, so the
    card renders its placeholders — enough for the overlays."""

    def __init__(self):
        from PySide6.QtCore import QObject, Signal

        class _Sig(QObject):
            ready = Signal(int)
        self._sig = _Sig()
        self.ready = self._sig.ready

    def get(self, *a, **k):
        return None

    def request(self, *a, **k):
        return None


def _card(parent, idx=1):
    return ScanItemWidget(
        scan_id=idx, idx=idx, raw_node_id=1, raw_image_id=1,
        raw_filestem=f"s{idx}", pipeline_steps=["01_trap", "02_dewarp"],
        thumb_loader=_Loader(), parent=parent)


def _event(card, nid, parent, step, stem, meta=None):
    card.handle_event(node_id=nid, parent_node_id=parent, image_id=None,
                      step_name=step, filestem=stem, meta=meta)


def test_the_tooltip_reads_the_reasons_in_words(app):
    assert review_tooltip(["trap:shear", "dewarp:stretch_weak"]) == (
        "Check this page: keystone sheared; dewarp stretches a sparse page")
    assert review_tooltip(["plugin:odd"]) == "Check this page: plugin:odd"
    assert review_tooltip([]) == ""
    badge = ReviewBadge(["trap:shear"])
    assert not badge.pixmap().isNull(), "the flag glyph did not load"


def test_every_reason_a_step_can_give_is_worded():
    codes = {
        "trap": ("full_width", "shear", "convergence", "side_ratio",
                 "text_coverage"),
        "dewarp": ("curl_railed", "stretch_weak", "stretch_extreme",
                   "page_size"),
        "rectify": ("joint_failed", "joint_review", "focal", "margins", "pose"),
    }
    for owner, checks in codes.items():
        for check in checks:
            assert f"{owner}:{check}" not in review_tooltip([f"{owner}:{check}"])


def test_a_flagged_layout_gets_the_badge_and_survives_the_filter(app):
    host = QWidget()
    flow = FlowLayout(host)
    flagged, clean = _card(host, 1), _card(host, 2)
    for c in (flagged, clean):
        flow.insertWidget(flow.count(), c)
        c.set_processing(False)
    _event(flagged, 10, None, "raw", "s1")
    _event(flagged, 11, 10, "01_trap", "s1_A",
           {"status": 4, "review_reasons": ["trap:shear"]})
    _event(clean, 20, None, "raw", "s2")
    _event(clean, 21, 20, "01_trap", "s2_A", {"status": 1})
    for c in (flagged, clean):
        c.refresh_composite()

    assert flagged.review_reasons("s1_A") == ["trap:shear"]
    assert flagged.has_review_flags() and not clean.has_review_flags()
    badges = flagged.findChildren(ReviewBadge)
    assert len(badges) == 1 and "keystone sheared" in badges[0].toolTip()
    assert clean.findChildren(ReviewBadge) == []
    borders = [w.styleSheet() for w in flagged.findChildren(QLabel)]
    assert any(f"border: 3px solid {COLOR_REVIEW}" in b for b in borders)
    assert not any("purple" in b for b in borders)

    host.show()
    for c in (flagged, clean):
        c.set_review_filter(True)
    assert flagged.isVisible() and not clean.isVisible()
    assert clean.property("filtered_out") is True
    # The filtered-out card gives up its slot: the flagged one moves first.
    flow.setGeometry(host.rect())
    assert flagged.geometry().x() == flow.contentsMargins().left()

    # A hidden page does not keep its scan in the filter.
    flagged.items["s1_A"]["trashed"] = True
    flagged.set_review_filter(True)
    assert not flagged.isVisible()

    for c in (flagged, clean):
        c.set_review_filter(False)
    assert clean.isVisible() and not clean.property("filtered_out")
    host.close()
