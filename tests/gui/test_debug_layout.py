"""The debug view gives the page image the height of the window: the controls
sit beside it, not under it."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication

from aglaia.gui.DebugViewerTab import DebugViewerWidget
from aglaia.storage.db import open_db


@pytest.fixture
def view(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(DebugViewerWidget, "_split_session", None)
    monkeypatch.setattr(DebugViewerWidget, "_large_session", False)
    db = tmp_path / "p.agl"
    open_db(db).close()
    v = DebugViewerWidget(str(db), 1)
    v.resize(1400, 860)
    v.show()
    app.processEvents()
    yield v
    v._overlay_job.wait(5000)
    v.close()


def test_the_image_gets_the_height_and_most_of_the_width(view):
    assert view.canvas.height() > 0.9 * view.height()
    assert view.canvas.width() > 0.55 * view.width()


def test_the_control_page_does_not_change_the_image_size(view):
    sizes = set()
    for page in view._field_pages.values():
        view._show_editor_page(page)
        QApplication.processEvents()
        sizes.add((view.canvas.width(), view.canvas.height()))
    assert len(sizes) == 1


def test_large_image_hides_both_side_columns_and_is_remembered(view):
    before = view.canvas.width()
    view.large_btn.setChecked(True)
    QApplication.processEvents()
    assert not view.strip.isVisible() and not view._panel.isVisible()
    assert view.canvas.width() > before + 400
    assert DebugViewerWidget._large_session is True
    view.large_btn.setChecked(False)
    QApplication.processEvents()
    assert view.strip.isVisible() and view._panel.isVisible()


def test_a_handle_just_outside_the_picture_stays_on_the_canvas(view):
    view.canvas.set_image(QPixmap(2400, 2200))
    fit = view.canvas._fit_rect()
    assert fit.left() >= 20 and fit.right() <= view.canvas.width() - 20
