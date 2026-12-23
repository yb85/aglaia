# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/
"""The packaged app must hold what its features load (glm, 1.0.0)."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

from aglaia import bundle_check
from aglaia.app_data.downloads import DownloadTarget

ROOT = Path(__file__).resolve().parents[1]


def test_a_library_that_does_not_import_is_reported(monkeypatch, capsys):
    monkeypatch.setattr(bundle_check, "COMMON",
                        {"x": ("json", "no_such_module_here")})
    monkeypatch.setattr(bundle_check, "MACOS", {})
    assert bundle_check.main() == 1
    out = capsys.readouterr().out
    assert "no_such_module_here" in out and "json:" not in out


def test_nothing_missing_is_ok(monkeypatch):
    monkeypatch.setattr(bundle_check, "COMMON", {"x": ("json",)})
    monkeypatch.setattr(bundle_check, "MACOS", {})
    assert bundle_check.main() == 0


def test_jbig2_is_checked_on_every_system():
    """The Windows and Linux apps quietly wrote G4 (#360)."""
    assert "aglaia_jbig2._native" in bundle_check.COMMON["jbig2"]


def test_opencv_is_installed_once():
    """`opencv-python` writes into the same cv2/ as the headless one (#361)."""
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    edges = [d for p in lock["package"]
             for deps in (p.get("dependencies", []),
                          *p.get("optional-dependencies", {}).values())
             for d in deps
             if d["name"] == "opencv-python"]
    assert all(d.get("marker") == "sys_platform == 'never'" for d in edges), edges


def _target(platform: str) -> DownloadTarget:
    return DownloadTarget(key="k", title="t", filename="f", url="u",
                          approx_size_mb=1, kind="file", platform=platform)


def test_only_usable_model_files_are_offered(monkeypatch):
    from aglaia.app_data import downloads
    monkeypatch.setattr(downloads._platform, "machine", lambda: "arm64")
    monkeypatch.setattr(sys, "platform", "darwin")
    assert _target("any").runs_here()
    assert _target("darwin-arm64").runs_here()
    assert not _target("cuda").runs_here()
    monkeypatch.setattr(sys, "platform", "linux")
    assert _target("cuda").runs_here()
    assert not _target("darwin-arm64").runs_here()


def test_local_ocr_capability_follows_the_backend(monkeypatch):
    from types import SimpleNamespace

    from aglaia.workers import Initializer
    from aglaia.workers.vlm import backends
    for backend, ok in ((SimpleNamespace(name="mlx"), True), (None, False)):
        monkeypatch.setattr(backends, "pick_backend", lambda b=backend: b)
        caps = {n: (o, d) for n, o, d in Initializer.probe_capabilities()}
        assert caps["local ocr"][0] is ok
        assert "llama" not in caps["local ocr"][1]
