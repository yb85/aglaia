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


def test_the_final_image_of_an_empty_page_is_known_as_empty(app, monkeypatch):
    """The final pass does not carry the mark; the stages before it do."""
    from PySide6.QtCore import QObject, Signal
    from PySide6.QtWidgets import QWidget

    import importlib
    mod = importlib.import_module("aglaia.gui.ScanItemWidget")

    class Loader(QObject):
        ready = Signal(int)

        def __call__(self, *a):
            return None
    texts = []
    monkeypatch.setattr(mod, "_roomy", lambda pix, text="": texts.append(text) or pix)
    parent, loader = QWidget(), Loader()
    card = mod.ScanItemWidget(
        scan_id=1, idx=1, raw_node_id=1, raw_image_id=1, raw_filestem="s",
        pipeline_steps=["01_pages", "02_replay"], thumb_loader=loader, parent=parent)
    for nid, up, step, stem, meta in (
            (1, None, "raw", "s", {}),
            (2, 1, "01_pages", "s_A", {"blank_page": True}),
            (3, 1, "01_pages", "s_B", {}),
            (4, 2, "02_replay", "s_A", {}),
            (5, 3, "02_replay", "s_B", {})):
        card.handle_event(node_id=nid, parent_node_id=up, image_id=None,
                          step_name=step, filestem=stem, meta=meta)
    texts.clear()
    card.refresh_composite()
    assert sorted(texts) == ["", "Empty page"]
