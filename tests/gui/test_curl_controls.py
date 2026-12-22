# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The dewarp's manual curl controls in the debug view (milestone "Manual
dewarp controls").

The preview half: what the γ slider draws on a page whose automatic fit chose
the plain cubic (#271). Offscreen — the viewer is built without a project, with
stand-ins for the strip row and the canvas.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt                                     # noqa: E402

from aglaia.gui.DebugViewerTab import DebugViewerWidget          # noqa: E402

STAMPS = (Path(__file__).resolve().parents[1]
          / "fixtures" / "geometry" / "replay_stamps.json")


def _plain_cubic_stamp() -> dict:
    """A real dewarp stamp whose fit chose no spine term."""
    for st in json.loads(STAMPS.read_text()):
        if st["processor"] == "PageDewarper" and not st["params"].get("spine"):
            return dict(st["params"])
    raise AssertionError("the fixture has no plain-cubic dewarp stamp")


class _Item:
    def __init__(self, meta):
        self._meta = meta

    def data(self, role):
        return self._meta if role == Qt.ItemDataRole.UserRole + 1 else None


class _Strip:
    def __init__(self, meta):
        self._item = _Item(meta)

    def currentRow(self):
        return 0

    def item(self, _row):
        return self._item


class _Canvas:
    def __init__(self):
        self.lines = None

    def set_preview(self, lines):
        self.lines = lines


def _viewer(meta):
    v = DebugViewerWidget.__new__(DebugViewerWidget)
    v.strip = _Strip(meta)
    v.canvas = _Canvas()
    return v


def _preview(meta, curl) -> np.ndarray:
    v = _viewer(meta)
    v._preview_curl(curl)
    assert v.canvas.lines, "no preview was drawn"
    return np.asarray([pt for line in v.canvas.lines for pt in line],
                      dtype=np.float64)


def _curl(rp, gamma):
    return {"alpha": rp["params"][6], "beta": rp["params"][7], "gamma": gamma}


@pytest.mark.parametrize("meta_extra", [
    # what the step stamps since #271 ...
    lambda rp: {"dewarp_spine_axis": {"s_x": 0.15 * rp["model_dims"][0],
                                      "x0": 0.0}},
    # ... and a node from before it: derived from page_side
    lambda rp: {"page_side": "right"},
])
def test_gamma_moves_the_preview_on_a_plain_cubic_fit(meta_extra):
    """The plain cubic won, so the stamp has `spine = None`: the γ slider
    used to move and the preview not (the rerun did apply it)."""
    rp = _plain_cubic_stamp()
    meta = {"replay_params": rp, **meta_extra(rp)}
    flat = _preview(meta, _curl(rp, 0.0))
    curled = _preview(meta, _curl(rp, 0.08))
    assert np.abs(curled - flat).max() > 5.0


def test_gamma_does_not_move_the_preview_without_a_binding_side():
    """No binding side: the rerun ignores γ (#272), so the preview must too —
    a preview that moves when the result will not is the lie being fixed."""
    rp = _plain_cubic_stamp()
    meta = {"replay_params": rp, "dewarp_spine_axis": None}
    assert np.array_equal(_preview(meta, _curl(rp, 0.0)),
                          _preview(meta, _curl(rp, 0.08)))


def test_the_axis_follows_the_dewarper(monkeypatch):
    """The viewer's fallback derivation and the step's stamp agree."""
    from types import SimpleNamespace

    from aglaia.processors.PageDewarper import DewarpOption, PageDewarper
    pdw = PageDewarper.__new__(PageDewarper)
    pdw.spine_gamma_scale = DewarpOption.spine_gamma_scale
    for page_side, side in (("right", "left"), ("left", "right")):
        ctx = SimpleNamespace(binding_side=side, model_dims=(1.3, 1.9))
        meta = {"page_side": page_side,
                "replay_params": {"model_dims": [1.3, 1.9]}}
        assert DebugViewerWidget._spine_axis_of(meta) == pdw._spine_axis(ctx)
    assert pdw._spine_axis(SimpleNamespace(binding_side=None,
                                           model_dims=(1.3, 1.9))) is None
