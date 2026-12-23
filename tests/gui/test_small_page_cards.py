"""A page smaller than its buttons stays readable in the scan card."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication

from aglaia.gui.ScanItemWidget import _roomy


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _page(w, h):
    pix = QPixmap(w, h)
    pix.fill(Qt.GlobalColor.red)
    return pix


def test_a_page_of_normal_size_does_not_change(app):
    pix = _page(208, 300)
    assert _roomy(pix) is pix


def test_a_thin_page_keeps_clear_of_both_button_rows(app):
    img = _roomy(_page(208, 46)).toImage()
    assert (img.width(), img.height()) == (208, 110)
    red = [y for y in range(img.height()) if img.pixelColor(100, y) == Qt.GlobalColor.red]
    assert (red[0], red[-1]) == (32, 77)        # the buttons take 4-28 at each end


@pytest.mark.parametrize("size", [(1, 1), (23, 23), (49, 49), (237, 237), (200, 300)])
def test_an_empty_page_is_a_white_page_with_a_text(app, size):
    img = _roomy(_page(*size), "Empty page").toImage()
    assert img.width() >= 96 and img.height() >= 120
    colours = {img.pixelColor(x, y).name()
               for x in range(img.width()) for y in range(img.height())}
    assert "#ffffff" in colours and "#ff0000" not in colours and len(colours) > 1
