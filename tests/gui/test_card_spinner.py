"""The "still processing" overlay must stay cheap and stay on top.

Every spinner frame used to repaint the whole overlay above a
QGraphicsOpacityEffect, which re-rendered all the thumbs of the card."""

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QObject  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from aglaia.gui.ScanItemWidget import ScanItemWidget, _SpinnerOverlay  # noqa: E402


@pytest.fixture
def card():
    app = QApplication.instance() or QApplication([])
    host = QWidget()
    host.resize(500, 700)
    w = ScanItemWidget(
        scan_id=1, idx=1, raw_node_id=1, raw_image_id=1, raw_filestem="s_001",
        pipeline_steps=["01_a"], thumb_loader=lambda *_a: None, parent=host)
    w.restore_node(node_id=1, parent_node_id=None, image_id=1,
                   step_name="raw", filestem="s_001")
    host.show()
    w.refresh_composite()
    w.show()
    app.processEvents()
    yield app, w
    w.set_processing(False)
    host.close()


class _Paints(QObject):
    def __init__(self):
        super().__init__()
        self.rects = []

    def eventFilter(self, _obj, ev):  # noqa: N802 — Qt API
        if ev.type() == QEvent.Type.Paint:
            self.rects.append(ev.rect())
        return False


def test_a_tick_repaints_only_the_glyph(card):
    app, w = card
    w.set_processing(True)
    QTest.qWait(400)   # let the first full paint and the pending refresh land
    _SpinnerOverlay._shared_timer.stop()
    seen = _Paints()
    w._spinner.installEventFilter(seen)
    _SpinnerOverlay._tick_all()
    app.processEvents()
    assert seen.rects
    whole = w._spinner.width() * w._spinner.height()
    assert all(r.width() * r.height() < whole / 2 for r in seen.rects)


def test_no_graphics_effect_under_the_spinner(card):
    _app, w = card
    w.set_processing(True)
    assert w.thumbs_container.graphicsEffect() is None


def test_thumbs_built_while_processing_stay_under_the_overlay(card):
    app, w = card
    w.set_processing(True)
    w.refresh_composite()
    app.processEvents()
    box = w.thumbs_container
    widgets = [c for c in box.children() if isinstance(c, QWidget)]
    assert widgets[-1] is w._spinner
    assert w._spinner.geometry() == box.rect()


def test_the_shared_timer_stops_with_the_last_spinner(card):
    _app, w = card
    w.set_processing(True)
    assert _SpinnerOverlay._shared_timer.isActive()
    w.set_processing(False)
    assert not _SpinnerOverlay._shared_timer.isActive()
