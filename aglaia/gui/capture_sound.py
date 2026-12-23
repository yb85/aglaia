# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The optional sound of a capture. Each system plays it with what it already
has: the app ships without Qt's multimedia library."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading

from aglaia.assets import asset_path

_LINUX_PLAYERS = (["pw-play"], ["paplay"], ["aplay", "-q"])


def _command(path: str) -> list[str] | None:
    if sys.platform == "darwin":
        return ["afplay", path]
    for player in _LINUX_PLAYERS:
        if shutil.which(player[0]):
            return [*player, path]
    return None


def _system_env() -> dict[str, str]:
    """The packaged app points LD_LIBRARY_PATH at its own libraries, which the
    system's player must not load."""
    env = dict(os.environ)
    if getattr(sys, "frozen", False):
        original = env.pop("LD_LIBRARY_PATH_ORIG", None)
        env.pop("LD_LIBRARY_PATH", None)
        if original:
            env["LD_LIBRARY_PATH"] = original
    return env


def _run(command: list[str]) -> None:
    try:
        subprocess.run(command, env=_system_env(), stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=5)
    except (OSError, subprocess.SubprocessError):
        pass        # no sound is never a reason to disturb a capture


def play() -> None:
    """Play the sound and return at once."""
    path = str(asset_path("sounds", "capture.wav"))
    if sys.platform == "win32":
        import winsound
        try:
            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC
                               | winsound.SND_NODEFAULT)
        except RuntimeError:
            pass
        return
    command = _command(path)
    if command:
        threading.Thread(target=_run, args=(command,), daemon=True).start()


def play_if_enabled() -> None:
    from aglaia.app_data import db as cfg
    try:
        with cfg.session() as conn:
            on = bool(cfg.get(conn, cfg.KEY_CAPTURE_SOUND, False))
    except Exception:
        return
    if on:
        play()
