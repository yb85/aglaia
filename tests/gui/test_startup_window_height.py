# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The launcher's fixed height, and the New-project page it has to hold.

`_window_size()` sizes the window from the recents grid plus the landing
page's chrome. The New-project page is taller and brings its own chrome, so
the window used to be too short: Qt asked for a taller one on the first page
switch, and the OS applied it once during the first drag.

The floor therefore has to be the page's own `sizeHint()` plus the *outer*
margins — `chrome_h` already contains those margins, because the landing
page's chrome sits inside the stack. Adding `chrome_h` to the page counted
them twice: 992 px, which does not fit a 768 px screen.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication                      # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def launcher(app, monkeypatch, tmp_path):
    """A real launcher — `_window_size()` reads the pages it built."""
    monkeypatch.setenv("AGLAIA_APP_DATA_DIR", str(tmp_path / "appdata"))
    from aglaia.gui.StartupWindow import StartupWindow
    w = StartupWindow()
    # Not the developer's QSettings.
    monkeypatch.setattr(w, "_remember_parent", lambda *a: None)
    yield w
    w.close()
    w.deleteLater()


def _pad(w) -> int:
    """What sits around the stack: `outer`'s margins, nothing else."""
    m = w.layout().contentsMargins()
    return m.top() + m.bottom()


def _grid_only_height(w) -> int:
    """`_window_size()` as it would be with no New-project page to hold.

    Measured through the real function rather than recomputed here: the grid
    geometry is the thing this test must not hard-code.
    """
    page = w._stack.widget(1)
    w._stack.removeWidget(page)
    try:
        return w._window_size()[1]
    finally:
        w._stack.insertWidget(1, page)


def test_height_is_the_grid_or_the_page_plus_margins(launcher):
    page = launcher._stack.widget(1)
    floor = page.sizeHint().height() + _pad(launcher)
    expected = max(_grid_only_height(launcher), floor)

    assert launcher.height() == expected, (
        f"{launcher.height()} px for a floor of {floor} px and a grid that "
        "asks for the rest — is the landing chrome counted twice?"
    )


def test_the_page_is_not_cramped(launcher):
    """The floor exists for this: the page must fit as it was built."""
    page = launcher._stack.widget(1)
    assert launcher.height() >= page.sizeHint().height() + _pad(launcher)


def test_showing_it_does_not_change_the_size(app, launcher):
    """A size that only settles once visible is the 700 <-> 766 flicker."""
    before = (launcher.width(), launcher.height())
    launcher.show()
    app.processEvents()
    assert (launcher.width(), launcher.height()) == before
