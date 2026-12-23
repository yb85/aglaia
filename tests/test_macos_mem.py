"""The macOS footprint reading must go through libproc, not `vmmap`.

A rename once turned `lib.proc_pid_rusage` into `aglaia.proc_pid_rusage`. The
loader swallowed the NameError, so every watchdog and sampler tick shelled out
to `vmmap` instead: about a full core of CPU while the app sat idle.
"""

import ctypes
import os
import sys
import types

import pytest

from aglaia.workers import macos_mem


def test_loader_resolves_the_libproc_symbol(monkeypatch):
    """Runs on every platform: the loader swallows its own errors."""
    fake = types.SimpleNamespace(proc_pid_rusage=types.SimpleNamespace())
    monkeypatch.setattr(ctypes, "CDLL", lambda *a, **k: fake)
    assert macos_mem._load_proc_pid_rusage() is fake.proc_pid_rusage


@pytest.mark.skipif(sys.platform != "darwin", reason="libproc is macOS only")
def test_footprint_is_read_without_vmmap(monkeypatch):
    def no_subprocess(*args, **kwargs):
        raise AssertionError(f"fell back to a subprocess: {args}")

    monkeypatch.setattr(macos_mem.subprocess, "run", no_subprocess)

    assert macos_mem._PROC_PID_RUSAGE is not None
    assert macos_mem._rusage_footprint_mb(os.getpid()) > 0
    assert macos_mem.phys_footprint_mb(os.getpid()) > 0
