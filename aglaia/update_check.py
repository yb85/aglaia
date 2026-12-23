# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Is a newer Aglaïa version available? The only place that asks (#370).

Qt-free, but for the GUI only: `run`, `ocr` and `server` must never import it,
because they make no network request on their own
(`tests/test_update_check.py` holds that rule).

The answer comes from the project's own endpoint, which returns the latest
final release on GitHub. The app asks at most once a day. What it learned is
kept in the config DB, so the notice is there at the next start without a new
request. A failed check counts as the check of that day, and does not erase a
version already known.

The answer is untrusted. Only a plain `1.2.3` version is accepted from it, and
the page that opens is always `RELEASES_URL`, never an address it contains.
"""

from __future__ import annotations

import json
import os
import platform
import re
import sys
import threading
import time
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Optional

from aglaia import net
from aglaia.app_data import db as cfg
from aglaia.version import get_version

RELEASES_URL = "https://github.com/yb85/aglaia/releases/latest"
UPDATE_ENDPOINT = "https://aglaia.bibli.cc/api/latest"

CHECK_INTERVAL_S = 24 * 3600

_FINAL = re.compile(r"\d{1,4}(\.\d{1,4}){1,3}", re.ASCII)
_ANY = re.compile(r"v?(\d+(?:\.\d+)*)(.*)", re.ASCII)
_PRE = re.compile(r"[-_.]?(a|b|c|rc|alpha|beta|pre|preview|dev)[-_.]?\d*",
                  re.ASCII | re.IGNORECASE)

_running = threading.Lock()


# ── versions ──────────────────────────────────────────────────────────

def final_version(text: object) -> Optional[str]:
    """`text` without its leading v if it is a plain final version, else None."""
    s = text.strip().removeprefix("v") if isinstance(text, str) else ""
    return s if _FINAL.fullmatch(s) else None


def is_newer(latest: str, current: str) -> bool:
    """Is the final version `latest` newer than `current`?

    `current` may be a pre-release, which comes before its final version. A
    build that does not know its own version ("0.0.0-dev") is never outdated."""
    new, cur = final_version(latest), _ANY.fullmatch(current.strip())
    if new is None or cur is None:
        return False

    def key(numbers: str) -> tuple[int, ...]:
        parts = [int(n) for n in numbers.split(".")]
        return tuple(parts + [0] * (4 - len(parts)))

    a, b = key(new), key(cur[1])
    if not any(b):
        return False
    return a > b or (a == b and bool(_PRE.match(cur[2])))


# ── how this copy was installed ───────────────────────────────────────

def _from_cask(app: Path) -> bool:
    """Did Homebrew put this .app here? It is the same .app as in the DMG, but
    Homebrew leaves a link to it in its Caskroom. With a Homebrew folder in an
    unusual place we do not find the link, and offer the download page."""
    for prefix in (os.environ.get("HOMEBREW_PREFIX"), "/opt/homebrew",
                   "/usr/local"):
        if prefix:
            for link in Path(prefix, "Caskroom", "aglaia").glob("*/" + app.name):
                if link.is_symlink() and link.resolve() == app.resolve():
                    return True
    return False


@lru_cache(maxsize=1)
def install_kind() -> str:
    """"app", "cask", "formula", "uv", "pipx", "pip" or "source"."""
    if getattr(sys, "frozen", False):
        app = next((p for p in Path(sys.executable).parents
                    if p.suffix == ".app"), None)
        return "cask" if app is not None and _from_cask(app) else "app"
    if (Path(__file__).resolve().parents[1] / "pyproject.toml").is_file():
        return "source"
    prefix = Path(sys.prefix).resolve()
    if "Cellar" in prefix.parts and "aglaia-cli" in prefix.parts:
        return "formula"
    try:
        from importlib.metadata import distribution
        origin = json.loads(
            distribution("aglaia").read_text("direct_url.json") or "{}")
    except Exception:
        origin = {}
    if "vcs_info" in origin or "dir_info" in origin:
        return "source"     # pip install git+https://… or from a folder
    if (prefix / "uv-receipt.toml").is_file():
        return "uv"
    if (prefix / "pipx_metadata.json").is_file():
        return "pipx"
    return "pip"


def upgrade_command() -> Optional[str]:
    """The command that upgrades this install, or None: use the download page."""
    return {
        "cask": "brew upgrade --cask aglaia",
        "formula": "brew upgrade aglaia-cli",
        "uv": "uv tool upgrade aglaia",
        "pipx": "pipx upgrade aglaia",
        "pip": "pip install --upgrade aglaia",
    }.get(install_kind())


# ── the request ───────────────────────────────────────────────────────

def user_agent() -> str:
    """All that the app sends: its version, the system and the processor type.

    Example: ``Aglaia/0.1.0 (macOS 14.5; arm64)``. No cookie, account or
    device id. The endpoint adds the country of the connection to it."""
    system = platform.system()
    name = {"Darwin": "macOS"}.get(system, system or "unknown")
    release = (platform.mac_ver()[0] if system == "Darwin" else "") \
        or platform.release()
    if system == "Linux":   # "7.3.6-17-custom" names the distribution, or more
        release = ".".join(re.findall(r"\d+", release)[:2])
    return (f"Aglaia/{get_version()} ({name} {release}; "
            f"{platform.machine() or 'unknown'})")


def fetch_latest_version(timeout: float = 3.0) -> Optional[str]:
    """Ask the endpoint. Raises when offline; None when it does not know."""
    req = urllib.request.Request(
        UPDATE_ENDPOINT,
        headers={"Accept": "application/json", "User-Agent": user_agent()})
    with net.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read(64 * 1024))
    return final_version(data.get("version")) if isinstance(data, dict) else None


# ── the check, and what it learned ────────────────────────────────────

def check() -> None:
    """Ask for the latest version, unless that is off, already done today,
    running in another thread, or pointless (source checkout). Blocks for the
    request; never raises."""
    if install_kind() == "source" or not _running.acquire(blocking=False):
        return
    try:
        with cfg.session() as conn:
            if not cfg.get(conn, cfg.KEY_UPDATE_CHECK, True):
                return
            age = time.time() - float(cfg.get(conn, cfg.KEY_UPDATE_CHECKED_AT, 0))
        if 0 <= age < CHECK_INTERVAL_S:     # negative: the clock was set back
            return
        try:
            latest = fetch_latest_version()
        except Exception:
            latest = None
        with cfg.session() as conn:
            cfg.set(conn, cfg.KEY_UPDATE_CHECKED_AT, time.time())
            if latest:
                cfg.set(conn, cfg.KEY_UPDATE_LATEST, latest)
    except Exception as e:
        print(f"[update-check] {type(e).__name__}: {e}", file=sys.stderr)
    finally:
        _running.release()


def available_version(*, include_hidden: bool = False) -> Optional[str]:
    """The newer version already known, or None. Makes no request."""
    if install_kind() == "source":
        return None
    try:
        with cfg.session() as conn:
            if not cfg.get(conn, cfg.KEY_UPDATE_CHECK, True):
                return None
            latest = final_version(cfg.get(conn, cfg.KEY_UPDATE_LATEST, ""))
            hidden = cfg.get(conn, cfg.KEY_UPDATE_HIDDEN, "")
    except Exception:
        return None
    if latest is None or not is_newer(latest, get_version()):
        return None
    return None if latest == hidden and not include_hidden else latest


def hide(version: str) -> None:
    """Do not announce `version` again. A later one is announced."""
    try:
        with cfg.session() as conn:
            cfg.set(conn, cfg.KEY_UPDATE_HIDDEN, version)
    except Exception as e:
        print(f"[update-check] {type(e).__name__}: {e}", file=sys.stderr)
