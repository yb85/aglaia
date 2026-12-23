# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The update check: versions, install kinds, once a day, no surprises (#370)."""

from __future__ import annotations

import ast
import io
import json
import sys
import time
from pathlib import Path

import pytest

from aglaia import update_check as uc
from aglaia.app_data import db as cfg

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def app(tmp_path, monkeypatch):
    """A packaged 1.0.1 with its own settings. `app.answers` is what the server
    says next; `app.requests` counts the requests."""
    monkeypatch.setenv("AGLAIA_APP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(uc, "install_kind", lambda: "app")
    monkeypatch.setattr(uc, "get_version", lambda: "1.0.1")

    class App:
        answer: object = {"version": "1.0.2"}
        requests: list = []

    state = App()
    state.requests = []

    def urlopen(req, *, timeout):
        state.requests.append(req)
        if isinstance(state.answer, Exception):
            raise state.answer
        return io.BytesIO(json.dumps(state.answer).encode())

    monkeypatch.setattr(uc.net, "urlopen", urlopen)
    return state


def _set(key, value):
    with cfg.session() as conn:
        cfg.set(conn, key, value)


def _a_day_later():
    _set(cfg.KEY_UPDATE_CHECKED_AT, time.time() - uc.CHECK_INTERVAL_S - 1)


# ── versions ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("latest, current, newer", [
    ("1.0.2", "1.0.1", True),
    ("1.0.10", "1.0.9", True),
    ("1.1", "1.0.9", True),
    ("1.0.1", "1.0.1", False),
    ("1.0", "1.0.0", False),
    ("1.0.1", "1.0.2", False),
    # A pre-release build learns about the final version…
    ("1.0.2", "1.0.2rc1", True),
    ("1.0.2", "1.0.2-beta.1", True),
    ("1.0.2", "1.0.2.dev0+gabc", True),
    # …but not about an older one, and a post-release is not a pre-release.
    ("1.0.1", "1.0.2rc1", False),
    ("1.0.2", "1.0.2.post1", False),
    # A pre-release is never announced.
    ("1.0.3rc1", "1.0.2", False),
    ("1.0.2", "0.0.0-dev", False),
    ("1.0.2", "unknown", False),
])
def test_version_order(latest, current, newer):
    assert uc.is_newer(latest, current) is newer


@pytest.mark.parametrize("text", [
    "1.0.3rc1", "<b>1.0.3</b>", "1.0.3\nhttps://example.com", "1", "", None,
    3, ["1.0.3"], "9" * 50 + ".0", "١.٢.٣",
])
def test_only_a_plain_version_is_accepted(app, text):
    app.answer = {"version": text}
    uc.check()
    assert app.requests
    assert uc.available_version() is None


# ── once a day, kept across restarts ─────────────────────────────────

def test_one_request_a_day(app):
    uc.check()
    uc.check()
    assert len(app.requests) == 1
    assert uc.available_version() == "1.0.2"
    _a_day_later()
    uc.check()
    assert len(app.requests) == 2


def test_a_failed_check_counts_and_keeps_what_was_known(app):
    uc.check()
    _a_day_later()
    for answer in (OSError("offline"), {"version": None}, ["nonsense"]):
        app.answer = answer
        _a_day_later()
        n = len(app.requests)
        uc.check()
        uc.check()
        assert len(app.requests) == n + 1
        assert uc.available_version() == "1.0.2"


def test_a_clock_set_back_does_not_stop_the_checks(app):
    _set(cfg.KEY_UPDATE_CHECKED_AT, time.time() + 1e7)
    uc.check()
    assert len(app.requests) == 1


def test_the_notice_ends_with_the_upgrade(app, monkeypatch):
    uc.check()
    monkeypatch.setattr(uc, "get_version", lambda: "1.0.2")
    assert uc.available_version() is None


def test_off_means_no_request_and_no_notice(app):
    uc.check()
    _a_day_later()
    _set(cfg.KEY_UPDATE_CHECK, False)
    uc.check()
    assert len(app.requests) == 1
    assert uc.available_version() is None


def test_hidden_until_the_next_version(app):
    uc.check()
    uc.hide("1.0.2")
    assert uc.available_version() is None
    assert uc.available_version(include_hidden=True) == "1.0.2"
    app.answer = {"version": "1.0.3"}
    _a_day_later()
    uc.check()
    assert uc.available_version() == "1.0.3"


def test_a_source_checkout_neither_asks_nor_tells(app, monkeypatch):
    uc.check()
    _a_day_later()
    monkeypatch.setattr(uc, "install_kind", lambda: "source")
    uc.check()
    assert len(app.requests) == 1
    assert uc.available_version() is None


def test_the_request_says_version_system_processor_and_no_more(app, monkeypatch):
    monkeypatch.setattr(uc.platform, "system", lambda: "Linux")
    monkeypatch.setattr(uc.platform, "release", lambda: "6.1")
    monkeypatch.setattr(uc.platform, "machine", lambda: "x86_64")
    uc.check()
    req, = app.requests
    assert dict(req.header_items()) == {
        "Accept": "application/json",
        "User-agent": "Aglaia/1.0.1 (Linux 6.1; x86_64)"}
    assert req.data is None and "?" not in req.full_url


# ── install kinds ────────────────────────────────────────────────────

@pytest.fixture()
def kind(monkeypatch):
    uc.install_kind.cache_clear()
    yield uc.install_kind
    uc.install_kind.cache_clear()


def _bundle(folder: Path) -> Path:
    exe = folder / "Aglaia.app" / "Contents" / "MacOS" / "Aglaia"
    exe.parent.mkdir(parents=True)
    exe.touch()
    return exe


def test_this_checkout_is_a_source_install(kind):
    assert kind() == "source"
    assert uc.upgrade_command() is None


def test_a_cask_is_told_from_the_disk_image_by_the_link_homebrew_leaves(
        kind, monkeypatch, tmp_path):
    exe = _bundle(tmp_path / "Applications")
    room = tmp_path / "brew" / "Caskroom" / "aglaia" / "1.0.1"
    room.mkdir(parents=True)
    (room / "Aglaia.app").symlink_to(tmp_path / "Applications" / "Aglaia.app")
    monkeypatch.setenv("HOMEBREW_PREFIX", str(tmp_path / "brew"))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe))
    assert kind() == "cask"
    assert uc.upgrade_command() == "brew upgrade --cask aglaia"

    # The cask is installed, but the copy that runs is another one.
    kind.cache_clear()
    monkeypatch.setattr(sys, "executable", str(_bundle(tmp_path / "Desktop")))
    assert kind() == "app"
    assert uc.upgrade_command() is None


@pytest.mark.parametrize("prefix, marker, origin, expected", [
    ("Cellar/aglaia-cli/1.0.1/libexec/venv", None, {"dir_info": {}}, "formula"),
    ("uv/tools/aglaia", "uv-receipt.toml", None, "uv"),
    ("pipx/venvs/aglaia", "pipx_metadata.json", None, "pipx"),
    ("venv", None, None, "pip"),
    ("venv", None, {"vcs_info": {}}, "source"),
    ("venv", None, {"dir_info": {}}, "source"),
])
def test_python_installs(kind, monkeypatch, tmp_path, prefix, marker, origin,
                         expected):
    import importlib.metadata as md
    where = tmp_path / prefix
    where.mkdir(parents=True)
    if marker:
        (where / marker).touch()

    class Dist:
        def read_text(self, name):
            return json.dumps(origin) if origin is not None else None

    monkeypatch.setattr(md, "distribution", lambda name: Dist())
    monkeypatch.setattr(uc, "__file__", str(where / "lib/aglaia/update_check.py"))
    monkeypatch.setattr(sys, "prefix", str(where))
    assert kind() == expected
    assert (uc.upgrade_command() is None) == (expected == "source")


# ── the GUI only ─────────────────────────────────────────────────────

def test_only_the_gui_can_check():
    """`run`, `ocr` and `server` make no request on their own."""
    users = set()
    for f in (ROOT / "aglaia").rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [a.name for a in node.names]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            if any(n.split(".")[-1] in ("update_check", "UpdateNotice")
                   for n in names):
                users.add(f.relative_to(ROOT / "aglaia").as_posix())
    assert users == {"app.py", "gui/BugReportDialog.py", "gui/SettingsTab.py",
                     "gui/StartupWindow.py", "gui/StatusBarWidget.py",
                     "gui/UpdateNotice.py"}


def test_linux_sends_only_the_kernel_series(monkeypatch):
    """The full release names the distribution, or a self-built kernel."""
    monkeypatch.setattr(uc.platform, "system", lambda: "Linux")
    monkeypatch.setattr(uc.platform, "release", lambda: "7.3.6-17-custom")
    monkeypatch.setattr(uc.platform, "machine", lambda: "x86_64")
    assert uc.user_agent().endswith("(Linux 7.3; x86_64)")
