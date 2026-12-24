# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Release gate: does the packaged app hold every library its features load?

Most heavy libraries are imported inside a function, under a ``try``: one that
PyInstaller left out does not crash the app, it silently switches a feature
off (local OCR and ``aglaia server`` in the 1.0.0 app). ``Aglaia
--check-bundle`` imports them all for real and exits 1 if one fails."""

from __future__ import annotations

import importlib
import sys

#: feature → modules, on every platform.
COMMON: dict[str, tuple[str, ...]] = {
    "window": ("PySide6.QtWidgets", "PySide6.QtSvg", "PySide6.QtSvgWidgets",
               "qdarktheme", "darkdetect"),
    "page processing": ("cv2", "scipy.optimize", "scipy.interpolate", "doxapy",
                        "page_dewarp.dewarp"),
    "pdf": ("pikepdf", "pypdfium2", "PIL.TiffImagePlugin"),
    # The compiled part by name: without it the export quietly uses G4.
    "jbig2": ("aglaia_jbig2._native",),
    "cloud ocr": ("mistralai", "httpx"),
    "ocr text": ("html2text", "regex", "langcodes", "language_data"),
    "secrets": ("keyring", "cryptography.x509"),
    "phone bridge": ("segno", "cryptography.hazmat.primitives.asymmetric.ec"),
    "voice": ("vosk", "sounddevice"),
    "server": ("fastapi", "uvicorn", "uvicorn.loops.auto",
               "uvicorn.protocols.http.auto", "python_multipart",
               "aglaia.server.app", "aglaia.server.processor"),
    "terminal": ("typer", "rich.console", "questionary"),
}

MACOS: dict[str, tuple[str, ...]] = {
    "apple frameworks": ("AppKit", "Foundation", "Vision", "AVFoundation",
                         "Speech"),
    "mlx": ("mlx.core",),
    # The architectures are loaded by name, from the weights' config.json.
    "local ocr": ("mlx_vlm.server", "mlx_vlm.models.glm_ocr",
                  "mlx_vlm.models.qwen3_5", "llguidance"),
    "secrets": ("keyring.backends.macOS", "onepassword_keyring",
                "bitwarden_keyring"),
}


def missing() -> list[str]:
    """One line per module that does not import, with the reason."""
    groups = list(COMMON.items())
    if sys.platform == "darwin":
        groups += MACOS.items()
    out = []
    for feature, modules in groups:
        for name in modules:
            try:
                importlib.import_module(name)
            except Exception as e:  # noqa: BLE001 — a broken import is a finding
                out.append(f"{feature}: {name}: {type(e).__name__}: {e}")
    return out


def main() -> int:
    lost = missing()
    for line in lost:
        print(f"MISSING {line}")
    print("bundle check:", f"{len(lost)} missing" if lost else "ok")
    return 1 if lost else 0
