# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/
"""The import panel reads a PDF with the library the app ships."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PIL import Image
from PySide6.QtWidgets import QApplication

from aglaia.gui.sidebar.tabs.ImportTab import (
    _make_thumb,
    _pdf_page_count,
)


def test_pdf_page_count_and_thumbnail(tmp_path):
    QApplication.instance() or QApplication([])
    p = tmp_path / "two.pdf"
    red = Image.new("RGB", (400, 400), (200, 0, 0))
    red.save(p, save_all=True, append_images=[red])
    assert _pdf_page_count(p) == 2
    img = _make_thumb(p, "pdf").toImage()
    c = img.pixelColor(img.width() // 2, img.height() // 2)
    assert c.red() > 150 and c.green() < 60
