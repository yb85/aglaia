# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Keeps the user's copies of the shipped pipelines up to date (#368).

A copy whose content is a version that Aglaïa shipped, now or earlier, was
not changed by the user: it follows the app. Any other content is the user's
work and is never written over.

Two sources of knowledge:

* ``aglaia/config/pipelines_shipped.json``: the hash of every version ever
  shipped, per file name. `scripts/update_pipeline_hashes.py` writes it and
  `tests/test_pipeline_copies.py` fails when a shipped file is not in it.
* ``<APP_DATA>/pipelines/.shipped.json``: the shipped version each copy came
  from. It serves the message only: it tells a copy changed from the current
  version from one changed from an older version.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any, Literal

HASHES_FILE = Path(__file__).resolve().parents[1] / "config" / "pipelines_shipped.json"
_BASES = ".shipped.json"


def content_hash(data: bytes) -> str:
    """SHA-256 with LF line ends: a Windows checkout has CRLF ones."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def shipped_hashes() -> dict[str, list[str]]:
    """File name → hashes of its shipped versions. Empty when the list cannot
    be read: then no copy is replaced."""
    return _read_json(HASHES_FILE)


def _write_atomic(path: Path, data: bytes) -> None:
    """Several processes may start at once: each writes its own temporary
    file, and a reader sees the old content or the new one, never a part."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def refresh(bundled: Path, user: Path, *, force: bool = False) -> None:
    """Bring the copies in `user` up to date with `bundled`: a missing copy is
    created, an unchanged one is replaced, a changed one is kept. `force`
    replaces them all. A file that is not in `bundled` is left alone, and so
    is a symbolic link: the user manages it."""
    known = shipped_hashes()
    bases = _read_json(user / _BASES)
    before = dict(bases)
    for src in sorted(bundled.glob("*.yaml")):
        target = user / src.name
        try:
            data = src.read_bytes()
            current = content_hash(data)
            if not force and target.is_symlink():
                continue
            if force or not target.exists():
                _write_atomic(target, data)
            else:
                mine = content_hash(target.read_bytes())
                if mine != current:
                    if mine not in known.get(src.name, ()):
                        continue
                    _write_atomic(target, data)
        except OSError:
            continue  # best effort: the next start tries again
        bases[src.name] = current
    if bases != before:
        try:
            _write_atomic(user / _BASES,
                          json.dumps(bases, indent=2, sort_keys=True).encode())
        except OSError:
            pass


def _same_pipeline(a: bytes, b: bytes) -> bool:
    """True when both files hold the same settings (the editor drops the
    comments when it saves)."""
    import yaml
    try:
        return bool(yaml.safe_load(a) == yaml.safe_load(b))
    except (yaml.YAMLError, UnicodeDecodeError):
        return False


def changed_copies(bundled: Path, user: Path) -> list[Path]:
    """The copies in `user` whose settings differ from the shipped ones."""
    out = []
    for src in sorted(bundled.glob("*.yaml")):
        copy = user / src.name
        try:
            if copy.exists() and not _same_pipeline(copy.read_bytes(), src.read_bytes()):
                out.append(copy)
        except OSError:
            continue
    return out


def restore_shipped(bundled: Path, user: Path) -> Path | None:
    """Put the shipped version of every changed copy back. The changed files
    go to a dated folder in `user`, which is returned. Pipelines that the user
    created are not touched."""
    from datetime import datetime
    changed = changed_copies(bundled, user)
    if not changed:
        return None
    kept = user / f"replaced-{datetime.now():%Y%m%d-%H%M%S}"
    kept.mkdir()
    for copy in changed:
        _write_atomic(kept / copy.name, copy.read_bytes())
        copy.unlink()       # `refresh` creates the missing copy again
    refresh(bundled, user)
    return kept


def newer_shipped(copy: Path) -> Literal["newer", "maybe"] | None:
    """Does the app ship a newer version of this changed copy?

    "newer": yes. "maybe": the shipped version differs, but the copy was made
    before Aglaïa recorded its origin. None: no, or not a shipped pipeline."""
    from aglaia.app_data import bundled_pipelines_dir
    try:
        shipped = (bundled_pipelines_dir() / copy.name).read_bytes()
        mine = copy.read_bytes()
    except OSError:
        return None
    current = content_hash(shipped)
    if content_hash(mine) == current or _same_pipeline(mine, shipped):
        return None
    base = _read_json(copy.parent / _BASES).get(copy.name)
    if base is None:
        return "maybe"
    # A base this app does not know came from a later version of Aglaïa.
    if base == current or base not in shipped_hashes().get(copy.name, ()):
        return None
    return "newer"
