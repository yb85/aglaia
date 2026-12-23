# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""What the GUI calls a processing block and a pipeline step.

A block has a plain name and a one-line description, declared on its processor
class (`LABEL`, `SUMMARY`) and translated here. Files, logs and the CLI keep the
technical names (`SkewFinder`, `pages_deskew`)."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Optional

from PySide6.QtCore import QCoreApplication

from aglaia.tr_noop import QT_TRANSLATE_NOOP

_CONTEXT = "ProcessingBlock"

#: The final pass and the photo itself are not processors.
_EXTRA = {
    "Replay": (
        QT_TRANSLATE_NOOP("ProcessingBlock", "Sharp final image"),
        QT_TRANSLATE_NOOP(
            "ProcessingBlock",
            "Applies all corrections at once, to keep the text sharp.")),
    "source": (QT_TRANSLATE_NOOP("ProcessingBlock", "Original photo"), ""),
}


def _texts(processor: Optional[str]) -> tuple[str, str]:
    if processor in _EXTRA:
        return _EXTRA[processor]
    from aglaia.processors import registry
    info = registry.get_processor(processor) if processor else None
    if info is None:
        return "", ""
    return getattr(info.processor_cls, "LABEL", ""), info.summary or ""


#: Values of an option, as `tr_block_text` shows them.
_VALUES = (QT_TRANSLATE_NOOP("ProcessingBlock", "on"),
           QT_TRANSLATE_NOOP("ProcessingBlock", "off"))


def tr_block_text(text: str) -> str:
    """Translate a text that a processor class declares."""
    return QCoreApplication.translate(_CONTEXT, text) if text else ""


def block_name(processor: Optional[str]) -> str:
    """"Straighten" for `SkewFinder`; the class name when it declares none."""
    return tr_block_text(_texts(processor)[0]) or str(processor or "")


def block_description(processor: Optional[str]) -> str:
    return tr_block_text(_texts(processor)[1])


@lru_cache(maxsize=1)
def _shipped_steps() -> dict[str, str]:
    """`{step name: processor}` for the names nobody chose: those of the
    shipped pipelines, and the class name a step gets when it is added."""
    from slugify import slugify

    from aglaia.app_data import bundled_pipelines_dir
    from aglaia.gui.PipelineEditorWidget import parse_yaml
    from aglaia.processors import registry
    out: dict[str, str] = {}
    for proc in registry.processor_classes():
        out[proc] = out[slugify(proc, separator="_")] = proc
    for path in bundled_pipelines_dir().glob("*.yaml"):
        for step in parse_yaml(path.read_text(encoding="utf-8")).get(
                "pipeline") or []:
            if step.get("name") and step.get("processor"):
                out[step["name"]] = step["processor"]
    out["replay"] = "Replay"
    return out


def step_title(step: dict) -> str:
    """A pipeline step's title: the name the user gave it, else its block's."""
    name, processor = step.get("name"), step.get("processor")
    if name and _shipped_steps().get(name) != (processor or name):
        return str(name)
    return block_name(processor or name)


def stored_step_title(step_name: str) -> str:
    """The title of a stored step, `03_pages_2ppf` → "03 Find pages"."""
    m = re.fullmatch(r"(\d+)_(.+)", step_name or "")
    if m is None:
        return block_name("source") if step_name == "raw" else str(step_name)
    processor = _shipped_steps().get(m[2])
    return f"{m[1]} {block_name(processor) if processor else m[2]}"


def frame_title(key: str) -> str:
    """A preview frame's title, `07_PageRectifier · A` → "07 Flatten page · A"."""
    m = re.fullmatch(r"(\d+)_(\S+)(.*)", key)
    if m is None:
        return key
    processor = "Replay" if m[2] == "replay" else m[2]
    return f"{m[1]} {block_name(processor)}{m[3]}"
