# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The line "Aglaïa X is available" and what a click does (#370)."""

from __future__ import annotations

import threading
import time

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QThread                                  # noqa: E402
from PySide6.QtGui import QDesktopServices, QGuiApplication         # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget    # noqa: E402

from aglaia import update_check as uc                               # noqa: E402
from aglaia.app_data import db as cfg                               # noqa: E402
from aglaia.gui import UpdateNotice as un                           # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def outdated(qapp, tmp_path, monkeypatch):
    """A packaged 1.0.1 that already knows 1.0.2. Any request is a failure."""
    monkeypatch.setenv("AGLAIA_APP_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(uc, "install_kind", lambda: "app")
    monkeypatch.setattr(uc, "get_version", lambda: "1.0.1")
    requests = []
    monkeypatch.setattr(uc, "fetch_latest_version",
                        lambda *a, **k: requests.append(1))
    with cfg.session() as conn:
        cfg.set(conn, cfg.KEY_UPDATE_LATEST, "1.0.2")
    return requests


@pytest.fixture()
def opened(monkeypatch):
    urls = []
    monkeypatch.setattr(QDesktopServices, "openUrl",
                        lambda url: urls.append(url.toString()))
    return urls


@pytest.fixture()
def host(qapp):
    w = QWidget()
    yield w
    w.deleteLater()


def test_a_click_opens_our_own_release_page(outdated, opened, host):
    n = un.UpdateNotice(host)
    assert not n.isHidden()
    assert "1.0.2" in n.link.text()
    n.link.click()
    assert opened == ["https://github.com/yb85/aglaia/releases/latest"]


def test_a_package_install_gets_its_command(outdated, opened, host, monkeypatch):
    monkeypatch.setattr(uc, "install_kind", lambda: "formula")
    n = un.UpdateNotice(host)
    assert "brew upgrade aglaia-cli" in n.link.text()
    n.link.click()
    assert QGuiApplication.clipboard().text() == "brew upgrade aglaia-cli"
    assert opened == []


def test_hiding_one_notice_hides_them_all(outdated, host):
    a, b = un.UpdateNotice(host), un.UpdateNotice(host)
    a.hide_btn.click()
    assert a.isHidden() and b.isHidden()
    assert un.UpdateNotice(host).isHidden()


def test_nothing_known_shows_nothing(outdated, host):
    with cfg.session() as conn:
        cfg.set(conn, cfg.KEY_UPDATE_LATEST, "")
    assert un.UpdateNotice(host).isHidden()


def test_startup_screen_and_status_bar_show_it_and_ask_nothing(outdated):
    from aglaia.gui.StartupWindow import StartupWindow
    from aglaia.gui.StatusBarWidget import StatusBarWidget
    from PySide6.QtWidgets import QLabel
    start, bar = StartupWindow(), StatusBarWidget()
    for w in (start, bar):
        assert w.isAncestorOf(w.update_notice)
        assert not w.update_notice.isHidden()
    # Capture mode swaps the log for its own message; the notice stays last.
    bar.use_capture_widgets(QLabel("ready"))
    assert bar._row.indexOf(bar.update_notice) == bar._row.count() - 1
    for _ in range(5):
        QApplication.processEvents()
    assert outdated == []
    assert not [t for t in threading.enumerate() if t.name == "UpdateCheck"]
    start.deleteLater()
    bar.deleteLater()


def test_the_answer_arrives_on_the_gui_thread(outdated, host, monkeypatch):
    with cfg.session() as conn:
        cfg.set(conn, cfg.KEY_UPDATE_LATEST, "")
    go, seen = threading.Event(), []

    def slow(*a, **k):
        seen.append(threading.current_thread())
        go.wait(5)
        return "1.0.2"

    monkeypatch.setattr(uc, "fetch_latest_version", slow)
    n = un.UpdateNotice(host)

    class Probe(QWidget):
        def note(self):
            seen.append(QThread.currentThread())

    probe = Probe(host)
    un.notifier().changed.connect(probe.note)
    t0 = time.monotonic()
    un.notifier().start_check()
    assert time.monotonic() - t0 < 1        # the server has not answered yet
    assert n.isHidden()
    go.set()
    end = time.monotonic() + 5
    while n.isHidden() and time.monotonic() < end:
        QApplication.processEvents()
    assert "1.0.2" in n.link.text()
    assert seen[0].daemon and seen[0] is not threading.main_thread()
    assert seen[1] == QApplication.instance().thread()


def test_the_settings_switch(outdated, host):
    from aglaia.gui.SettingsTab import SettingsTab
    n = un.UpdateNotice(host)
    tab = SettingsTab()
    assert tab.update_check_box.isChecked()
    tab.update_check_box.setChecked(False)
    tab._save_and_apply()
    assert n.isHidden()
    assert not SettingsTab().update_check_box.isChecked()


@pytest.mark.parametrize("kind, button", [("app", "Upgrade"),
                                          ("cask", "Copy the command")])
def test_report_a_bug_uses_the_same_answer(outdated, opened, monkeypatch, kind,
                                           button):
    """Also for a version whose notice was hidden."""
    from aglaia.gui import BugReportDialog as brd
    monkeypatch.setattr(uc, "install_kind", lambda: kind)
    uc.hide("1.0.2")
    monkeypatch.setattr(brd, "BugReportDialog",
                        lambda *a: pytest.fail("the report opened"))
    monkeypatch.setattr(QMessageBox, "exec", lambda self: 0)
    monkeypatch.setattr(
        QMessageBox, "clickedButton",
        lambda self: next(b for b in self.buttons() if b.text() == button))
    brd.open_bug_report(None)
    assert opened == ([uc.RELEASES_URL] if kind == "app" else [])
    assert outdated == [1]      # due, so it asked: once
    brd.open_bug_report(None)
    assert outdated == [1]


def test_the_startup_screen_does_not_move_when_the_notice_appears(outdated):
    """With a full grid there is no spare height: one line more cut the cards."""
    from aglaia.gui.StartupWindow import StartupWindow
    with cfg.session() as conn:
        for i in range(7):
            cfg.remember_project(conn, f"/nowhere/{i}.agl")
    w = StartupWindow()
    page = w._stack.widget(0)
    shown = page.minimumSizeHint().height()
    uc.hide("1.0.2")
    un.notifier().changed.emit()
    assert w.update_notice.isHidden()
    assert page.minimumSizeHint().height() == shown
    w.show()
    QApplication.processEvents()
    assert page.height() >= shown
    assert w.focusWidget() is not w.update_notice.link
    w.deleteLater()
