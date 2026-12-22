# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

""""Straighten remaining bends" and drag-to-pin (#277).

The toggle and the pins are `manual_overrides.residual`; the dewarp honours
them (over its held-out gate), stamps the mesh and replay rebuilds it. The
GUI half runs offscreen with stand-ins — no window is ever shown.
"""
import os
import pickle
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QPointF, Qt                   # noqa: E402
from PySide6.QtGui import QMouseEvent, QPixmap                   # noqa: E402
from PySide6.QtWidgets import QApplication                       # noqa: E402

from aglaia.gui.DebugEditCanvas import EditCanvas                # noqa: E402
from aglaia.gui.DebugViewerTab import DebugViewerWidget          # noqa: E402
from aglaia.ImageBuffer import ImageBuffer                       # noqa: E402
from aglaia.processors import residual_mesh as rm                # noqa: E402
from aglaia.processors.PageDewarper import (                     # noqa: E402
    DewarpOption, PageDewarper)

FIX = Path(__file__).resolve().parents[1] / "processors" / "fixtures"
BASE = {"baseline_source": "bottom", "cubic_cost": 0.0, "focal_length": 1.3,
        "backend": "lm", "principal_point": True}


def _buf(residual=None):
    with open(FIX / "dewarp_input_0.pkl", "rb") as f:
        m = pickle.load(f)
    img = cv2.imdecode(np.frombuffer(m["buf_png"], np.uint8),
                       cv2.IMREAD_UNCHANGED)
    b = ImageBuffer(img.copy(), m["type"], dpi=m["dpi"], filestem=m["filestem"])
    b.branch_label = m["branch_label"]
    b.meta = dict(m["meta"])
    b.meta["page_side"] = "left"
    if residual is not None:
        b.meta["manual_overrides"] = {"residual": residual}
    return b


def _run(residual=None):
    return PageDewarper(DewarpOption(**BASE)).process(_buf(residual))


@pytest.fixture(scope="module")
def auto():
    return _run()


# ── the processor honours the override ───────────────────────────────────────
def test_off_never_applies_and_on_always_does(auto):
    off = _run({"on": False})
    assert "residual" not in off.meta["replay_params"]
    assert "residual" in off.meta["manual"]
    on = _run({"on": True})
    assert "residual" in on.meta["replay_params"]
    assert on.meta["dewarp_residual"]["applied"] is True
    # The override, not the gate, decided: whatever the gate said.
    assert on.meta["dewarp_residual"]["heldout_mm"] == \
        auto.meta["dewarp_residual"]["heldout_mm"]


def test_a_pin_moves_its_line_and_replays(auto):
    rp = auto.meta["replay_params"]
    rp = {k: v for k, v in rp.items() if k != "residual"}
    page_x, page_y = rm.output_axes(rp)
    out_wh = [len(page_x), len(page_y)]
    assert out_wh == [auto.buffer.shape[1], auto.buffer.shape[0]]
    u, v_from, v_to = 0.8 * out_wh[0], 0.6 * out_wh[1], 0.6 * out_wh[1] - 12
    out = _run({"on": True, "pins": [[u, v_from, v_to]], "out_wh": out_wh})
    stamp = out.meta["replay_params"]
    assert out.meta["dewarp_residual"]["pins"] == 1
    # Row v_to of the new output now shows what row v_from showed.
    assert rm.mesh_free_row(stamp, u, v_to) == pytest.approx(v_from, abs=1.5)
    # Replay rebuilds the same output from the stamp.
    pad = stamp["pad_px"]
    h, w = stamp["src_shape"]
    im_x, im_y, pad = PageDewarper._replay_sample_map((h - 2 * pad, w - 2 * pad),
                                                      stamp)
    src = cv2.copyMakeBorder(_buf().buffer, pad, pad, pad, pad,
                             cv2.BORDER_CONSTANT, value=255)
    again = cv2.remap(src, im_x, im_y, cv2.INTER_NEAREST, None,
                      cv2.BORDER_CONSTANT, 255)
    assert again.shape[:2] == out.buffer.shape[:2]
    assert np.mean(again != out.buffer) < 1e-3


def test_pins_from_another_output_are_dropped():
    out = _run({"on": True, "pins": [[10, 20, 30]], "out_wh": [7, 9]})
    assert "residual.pins" in out.meta["manual_dropped"]
    assert "pins" not in out.meta["dewarp_residual"]


# ── the canvas: a drag on the output picture ─────────────────────────────────
@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _ev(kind, pt):
    p = QPointF(pt)
    return QMouseEvent(kind, p, p, Qt.MouseButton.LeftButton,
                       Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)


def test_a_drag_on_the_output_emits_a_pin_in_output_pixels(app):
    c = EditCanvas()
    c.resize(400, 300)
    pix = QPixmap(200, 150)
    pix.fill()
    c.set_image(pix)
    c.set_editable(origin=(0, 30), frame_wh=(90, 120))
    c.set_pin_area([100, 30, 100, 120], [])
    got = []
    c.pin_dragged.connect(lambda *a: got.append(a))
    a = c._composite_to_view(150, 90)
    b = c._composite_to_view(152, 80)
    c.mousePressEvent(_ev(QEvent.Type.MouseButtonPress, a))
    assert c.is_editing()
    c.mouseMoveEvent(_ev(QEvent.Type.MouseMove, b))
    c.mouseReleaseEvent(_ev(QEvent.Type.MouseButtonRelease, b))
    assert len(got) == 1
    u, v0, v1 = got[0]
    assert u == pytest.approx(50, abs=1.5)      # x kept: the mesh is y-only
    assert v0 == pytest.approx(60, abs=1.5)
    assert v1 == pytest.approx(50, abs=1.5)
    # The source side is not the output: no pin there.
    c.mousePressEvent(_ev(QEvent.Type.MouseButtonPress,
                          c._composite_to_view(40, 90)))
    assert not c.is_editing()


# ── the viewer: toggle state, and a drag becomes a stored pin ────────────────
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


def _viewer(app, meta, stored):
    v = DebugViewerWidget.__new__(DebugViewerWidget)
    v.strip = _Strip(meta)
    v.canvas = EditCanvas()
    from PySide6.QtWidgets import QCheckBox, QLabel, QPushButton
    v.residual_chk = QCheckBox()
    v.clear_pins_btn = QPushButton()
    v._residual_note = QLabel()
    v._current_geom = {"output_rect": [100, 30, 100, 120]}
    v.saved = []
    v._row_key = lambda row: (1, "A", "PageDewarper")
    v._stored = lambda row: stored

    def store(fields):
        v.saved.append(fields)
        stored.update(fields)
    v._store = store
    return v


def test_the_toggle_shows_the_gate_until_the_user_decides(app, auto):
    meta = dict(auto.meta)
    meta["dewarp_residual"] = {"heldout_mm": [0.3, 0.1], "applied": True}
    v = _viewer(app, meta, {})
    v._sync_residual(0, {}, v._current_geom)
    assert v.residual_chk.isEnabled() and v.residual_chk.isChecked()
    assert "auto" in v._residual_note.text()
    v._sync_residual(0, {"residual": {"on": False}}, v._current_geom)
    assert not v.residual_chk.isChecked()
    v.residual_chk.toggled.connect(v._on_residual_toggled)
    v.residual_chk.setChecked(True)
    assert v.saved[-1] == {"residual": {"on": True}}


def test_a_drag_is_stored_as_a_pin_and_turns_the_mesh_on(app, auto):
    meta = dict(auto.meta)
    rp = dict(meta["replay_params"])
    if "residual" in rp:
        # The drag is read through the stamped mesh: the pin is stored in
        # the frame of the mesh-free output.
        v = _viewer(app, meta, {})
        v._on_pin_dragged(300.0, 500.0, 488.0)
        assert v.saved[-1]["residual"]["pins"][0][1] == pytest.approx(
            rm.mesh_free_row(rp, 300.0, 500.0), abs=0.01)
        rp.pop("residual")
    meta["replay_params"] = rp
    stored = {}
    v = _viewer(app, meta, stored)
    v._on_pin_dragged(300.0, 500.0, 488.0)
    res = v.saved[-1]["residual"]
    assert res["on"] is True
    assert res["out_wh"] == [auto.buffer.shape[1], auto.buffer.shape[0]]
    # No stamped mesh: the mesh-free row is the row dragged from.
    assert res["pins"] == [[300.0, 500.0, 488.0]]
    v._on_pin_dragged(100.0, 200.0, 205.0)
    assert len(stored["residual"]["pins"]) == 2
    assert v.canvas._pins == [[300.0, 488.0], [100.0, 205.0]]
    v._clear_pins()
    assert stored["residual"] == {"on": True}
