# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Add the current shipped pipelines, and every version in the git history
(all refs), to `aglaia/config/pipelines_shipped.json`.

Run it after a change to `aglaia/config/pipelines/*.yaml`. It only adds: a
version that shipped once stays in the list. See docs/pipeline.md.

    uv run python scripts/update_pipeline_hashes.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aglaia.app_data.pipeline_copies import (  # noqa: E402
    HASHES_FILE, content_hash, shipped_hashes,
)

# The pipelines were at the repository root before the package existed.
PATHS = ("aglaia/config/pipelines", "config/pipelines")


def _git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                          capture_output=True).stdout


def main() -> None:
    hashes = {name: set(known) for name, known in shipped_hashes().items()}

    def add(name: str, data: bytes) -> None:
        hashes.setdefault(name, set()).add(content_hash(data))

    objects = _git("rev-list", "--all", "--full-history", "--objects",
                   "--", *PATHS).decode()
    for line in objects.splitlines():
        blob, _, path = line.partition(" ")
        if path.endswith(".yaml"):
            add(Path(path).name, _git("cat-file", "blob", blob))
    for path in (ROOT / PATHS[0]).glob("*.yaml"):
        add(path.name, path.read_bytes())

    HASHES_FILE.write_text(
        json.dumps({k: sorted(v) for k, v in sorted(hashes.items())}, indent=2)
        + "\n", encoding="utf-8", newline="\n")
    print(f"{HASHES_FILE.relative_to(ROOT)}: "
          f"{sum(map(len, hashes.values()))} versions of {len(hashes)} pipelines")


if __name__ == "__main__":
    main()
