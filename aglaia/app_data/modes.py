# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Curated, beginner-friendly capture "modes".

Each mode is a friendly name + icon + one-line "good for" blurb bound to a
shipped pipeline yaml (seeded into `<APP_DATA>/pipelines`). The startup
new-project picker shows these as cards; advanced users edit the underlying
pipeline (or pick any other yaml) via the pipeline editor. Strings are
English for now — i18n later.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from aglaia.assets import asset_path as _asset_path

from aglaia.tr_noop import QT_TRANSLATE_NOOP
_ICON_DIR = _asset_path("modes")


@dataclass(frozen=True)
class PipelineMode:
    key: str
    name: str
    description: str
    pipeline: str  # yaml filename, resolved under app_data.pipelines_dir()
    icon: str      # basename in assets/modes/ (no extension)
    note: str = ""      # short remark under the name
    more: bool = False  # listed only after "More"

    def icon_path(self, *, prefer_svg: bool = True) -> Optional[Path]:
        exts = ("svg", "png") if prefer_svg else ("png", "svg")
        for ext in exts:
            p = _ICON_DIR / f"{self.icon}.{ext}"
            if p.is_file():
                return p
        return None


# Order = display order in the picker.
MODES: tuple[PipelineMode, ...] = (
    PipelineMode(
        key="book_curved_joint",
        name=QT_TRANSLATE_NOOP("PipelineMode", "Open book"),
        description=QT_TRANSLATE_NOOP(
            "PipelineMode",
            "Two pages per photo. Corrects the perspective, and the "
            "curve of the pages near the spine. The best choice for "
            "most books."),
        pipeline="book_curved_joint.yaml",
        icon="book_curved_x2",
        note=QT_TRANSLATE_NOOP("PipelineMode", "Recommended"),
    ),
    PipelineMode(
        key="book_flat_x2",
        name=QT_TRANSLATE_NOOP("PipelineMode", "Open book, pressed flat"),
        description=QT_TRANSLATE_NOOP(
            "PipelineMode",
            "Two pages per photo, held flat, for example under glass. "
            "Corrects the perspective only."),
        pipeline="book_flat_x2.yaml",
        icon="book_flat_x2",
    ),
    PipelineMode(
        key="book_flat_x1",
        name=QT_TRANSLATE_NOOP("PipelineMode", "Book, one page per photo"),
        description=QT_TRANSLATE_NOOP(
            "PipelineMode",
            "One flat page at a time. Text from the facing page is "
            "removed."),
        pipeline="book_flat_x1.yaml",
        icon="book_flat_x1_reject",
    ),
    PipelineMode(
        key="sheet_flat_x1",
        name=QT_TRANSLATE_NOOP("PipelineMode", "Loose sheets"),
        description=QT_TRANSLATE_NOOP(
            "PipelineMode",
            "One sheet per photo: letters, printouts, handouts."),
        pipeline="sheet_flat_x1.yaml",
        icon="sheet_flat_x1",
    ),
    PipelineMode(
        key="book_curved_x2",
        name=QT_TRANSLATE_NOOP("PipelineMode", "Open book (older method)"),
        description=QT_TRANSLATE_NOOP(
            "PipelineMode",
            "The previous method for curved pages. Try it if the "
            "recommended one gives a poor result on your book."),
        pipeline="book_curved_x2.yaml",
        icon="book_curved_x2",
        more=True,
    ),
)


def modes() -> list[PipelineMode]:
    return list(MODES)


def mode_for_pipeline(filename: str) -> Optional[PipelineMode]:
    """Map a pipeline yaml filename back to its curated mode, if any."""
    name = Path(filename).name
    for m in MODES:
        if m.pipeline == name:
            return m
    return None
