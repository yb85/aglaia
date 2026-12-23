# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""What a project changed in its pipeline: each step against the same step of
the saved pipeline of that name."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Optional

from aglaia.processors import registry


def _saved_steps(name: str, folders: Optional[list[Path]] = None) -> list[dict]:
    """The steps of the saved pipeline `name`: the user's copy, else the
    shipped one. Empty when there is none."""
    from aglaia.app_data import bundled_pipelines_dir, pipelines_dir
    from aglaia.gui.PipelineEditorWidget import parse_yaml
    for folder in folders or [pipelines_dir(), bundled_pipelines_dir()]:
        by_name = {}
        for path in sorted(folder.glob("*.yaml")):
            try:
                doc = parse_yaml(path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001 — a broken file is no reference
                continue
            by_name.setdefault(str(doc.get("name") or path.stem), doc)
        if name in by_name:
            return [s for s in by_name[name].get("pipeline") or []
                    if isinstance(s, dict)]
    return []


def default_steps(doc: dict, folders: Optional[list[Path]] = None
                  ) -> list[Optional[dict]]:
    """For each step of `doc`, the same step of the saved pipeline (same name
    and processor), or None for a step the saved pipeline does not have."""
    def keyed(steps):       # the nth of the steps that share a name
        seen: Counter = Counter()
        for step in steps:
            key = (step.get("name"), step.get("processor"))
            seen[key] += 1
            yield (*key, seen[key]), step
    saved = dict(keyed(_saved_steps(str(doc.get("name") or ""), folders)))
    return [saved.get(key) for key, _ in keyed(doc.get("pipeline") or [])]


def differences(step: dict, default: Optional[dict]) -> dict[str, tuple[Any, Any]]:
    """`{option: (value, saved value)}` of the options that differ. An option
    left out has the processor's own default."""
    if default is None:
        return {}
    specs = registry.option_specs().get(str(step.get("processor") or ""), {})
    mine, theirs = step.get("options") or {}, default.get("options") or {}

    def value(options, key):
        v = options.get(key)
        return specs[key].default if v is None else v
    return {k: (value(mine, k), value(theirs, k)) for k in specs
            if value(mine, k) != value(theirs, k)}
