# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""One debug-view contract for built-ins and plugins (#141).

The debug view reads a stage's CLASS — `EDITABLE` and `render_debug` — and no
table keyed by processor name. The acceptance case: a plugin declaring
`EDITABLE` gets handles and "Clear override" with no host change.
"""
import os
from typing import ClassVar

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication                       # noqa: E402

from aglaia.gui import DebugViewerTab as dv                      # noqa: E402
from aglaia.meta_schema import MetaKind                          # noqa: E402
from aglaia.processors.abstraction import AbstractImageProcessor # noqa: E402

SQ = [[10.0, 10.0], [40.0, 10.0], [40.0, 40.0], [10.0, 40.0]]


class Marks(AbstractImageProcessor):
    """A plugin stage that lets the user edit a set of regions of its own."""
    EDITABLE: ClassVar[dict] = {"zz_marks": MetaKind.POLYGONS}

    def process(self, buffer):
        return buffer


class Line(AbstractImageProcessor):
    EDITABLE: ClassVar[dict] = {"zz_line": MetaKind.POLYGON}

    def process(self, buffer):
        return buffer


class OldStyle(AbstractImageProcessor):
    """A plugin from before EDITABLE: its pane offers `erase`."""
    def process(self, buffer):
        return buffer


@pytest.fixture()
def classes(monkeypatch):
    table = {"Marks": Marks, "Line": Line, "OldStyle": OldStyle}
    real = dv._processor_cls
    monkeypatch.setattr(dv, "_processor_cls",
                        lambda name: table.get(name) or real(name))


def test_a_plugin_polygons_field_gets_the_region_editor(classes):
    plan = dv._editor_plan("Marks", {"zz_marks": [SQ]})
    assert plan["field"] == "zz_marks" and plan["kind"] is MetaKind.POLYGONS
    assert dv._owned_fields("Marks", {}) == ("zz_marks", "zz_marks_frame_wh")


def test_a_plugin_polygon_field_gets_vertex_handles(classes):
    plan = dv._editor_plan("Line", {"zz_line": SQ})
    assert plan == {"field": "zz_line", "kind": MetaKind.POLYGON,
                    "insert": True, "rotation": False}
    assert dv._owned_fields("Line", {}) == ("zz_line", "frame_wh")


def test_a_pane_offering_erase_still_owns_it(classes):
    plan = dv._editor_plan("OldStyle", {"erase": [SQ]})
    assert plan["field"] == "erase"
    assert dv._owned_fields("OldStyle", {"erase": [SQ]}) == ("erase", "erase_frame_wh")
    assert dv._owned_fields("OldStyle", {}) == ()


def test_the_builtins_declare_what_the_name_tables_used_to_say():
    """Parity with the deleted `_STAGE_FIELDS` and `if processor ==` ladder."""
    assert dv._owned_fields("SkewFinder", {}) == ("skew_deg",)
    assert dv._owned_fields("PageDetector", {}) == (
        "roi", "frame_wh", "layouts", "layouts_frame_wh")
    assert dv._owned_fields("TrapezoidalCorrection", {}) == ("quad", "frame_wh")
    assert dv._owned_fields("PageDewarper", {}) == (
        "curl", "force", "binding_side", "lines", "residual")
    assert dv._owned_fields("Binarizer", {}) == ()
    assert dv._editor_plan("PageDetector", {"layouts": [SQ]})["field"] == "layouts"
    assert dv._editor_plan("PageDetector", {"roi": SQ})["insert"] is True
    assert dv._editor_plan("LayoutDetector", {"roi": SQ})["field"] == "roi"  # alias
    quad = dv._editor_plan("TrapezoidalCorrection", {"quad": SQ})
    assert quad["field"] == "quad" and quad["insert"] is False
    assert dv._editor_plan("SkewFinder", {})["rotation"] is True
    assert dv._editor_plan("PageDewarper", {})["field"] is None


def test_register_debug_renderer_sets_the_class_render_debug():
    from aglaia.plugin_api import DEBUG_RENDERER_REGISTRY, register_debug_renderer
    seen = []

    def fn(img, parent, meta):
        seen.append(meta)
        return [{"url": "", "label": "marks"}]

    register_debug_renderer("Marks", fn)
    try:
        panes = Marks.render_debug(np.zeros((4, 4), np.uint8), None, {"a": 1})
    finally:
        DEBUG_RENDERER_REGISTRY.pop("Marks", None)
    assert panes == [{"url": "", "label": "marks"}] and seen == [{"a": 1}]
    assert [p["label"] for p in Marks.render_debug(
        np.zeros((4, 4), np.uint8), None, {})] == ["output"]


def test_clear_override_drops_exactly_the_plugin_fields(classes, tmp_path):
    """End to end against a project DB: Clear on the plugin's row removes its
    field and frame, and leaves another stage's correction alone."""
    from aglaia.storage.db import db_session, open_db
    from aglaia.storage.repo import (ManualOverrideRepo, PipelineRepo,
                                     ProjectRepo, ScanRepo)
    QApplication.instance() or QApplication([])
    path = str(tmp_path / "p.agl")
    conn = open_db(path)
    ProjectRepo(conn).init("T", "t")
    pid = PipelineRepo(conn).upsert("name: s\npipeline: []\n", "s", step_count=0)
    sid = ScanRepo(conn).create("import", pid)
    ManualOverrideRepo(conn).set(sid, "A", {
        "zz_marks": [SQ], "zz_marks_frame_wh": [100, 100], "skew_deg": 2.0})
    conn.commit()
    conn.close()

    v = dv.DebugViewerWidget.__new__(dv.DebugViewerWidget)
    v.db_path = path
    v._row_keys = [(sid, "A", "Marks")]
    v._overlay_geom = [{"zz_marks": [SQ], "frame_wh": [100, 100]}]
    v.strip = type("Strip", (), {"currentRow": lambda _s: 0})()
    v._configure_editor = lambda row: None
    v._reprocess_if_auto = lambda: None
    assert set(v._stage_stored(0)) == {"zz_marks", "zz_marks_frame_wh"}
    v._clear_override()
    with db_session(path) as c:
        left = ManualOverrideRepo(c).get(sid, "A")
    assert left == {"skew_deg": 2.0}


# ── summary captions: coloured by status, translated ─────────────────

def _captions(monkeypatch, processor, meta):
    from PySide6.QtGui import QPixmap
    QApplication.instance() or QApplication([])
    got = []
    monkeypatch.setattr(dv, "_draw_caption",
                        lambda p, x, y, text, color, **kw: got.append((text, color)))
    pix = QPixmap(64, 64)
    pix.fill()
    dv._draw_overlay(pix, processor, meta)
    return got


def test_a_success_summary_is_not_drawn_as_a_warning(monkeypatch):
    from aglaia.Status import Status
    meta = {"trapezoid_success": True, "column_edge_source": "lines",
            "n_baselines": 12, "status": int(Status.SUCCESS)}
    [(text, color)] = _captions(monkeypatch, "TrapezoidalCorrection", meta)
    assert text.startswith("edges=lines")
    assert color == dv.COLOR_SUCCESS and color != dv.COLOR_WARNING


def test_a_fallback_summary_is_a_warning_and_translated(monkeypatch):
    from aglaia.Status import Status
    monkeypatch.setattr(dv.QCoreApplication, "translate",
                        staticmethod(lambda ctx, s: f"<{ctx}>{s}"))
    meta = {"success": False, "status": int(Status.WARNING),
            "fallback_reason": "too few spans", "oob_forced": True}
    [(text, color)] = _captions(monkeypatch, "PageDewarper", meta)
    assert color == dv.COLOR_WARNING
    assert text == "<DebugViewer>fallback: too few spans · <DebugViewer>OOB forced"
