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

from PySide6.QtCore import Qt

from aglaia.gui.DebugViewerTab import DebugViewerWidget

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


# ── the binding side (#272) ───────────────────────────────────────────

@pytest.fixture()
def viewer(tmp_path):
    """A real viewer on an empty project, with one dewarp row added by hand:
    the editor, the sliders and the store are the real ones."""
    from PySide6.QtWidgets import QApplication, QListWidgetItem

    from aglaia.storage.db import open_db
    from aglaia.storage.repo import PipelineRepo, ProjectRepo, ScanRepo
    QApplication.instance() or QApplication([])
    path = str(tmp_path / "p.agl")
    conn = open_db(path)
    ProjectRepo(conn).init("T", "t")
    pid = PipelineRepo(conn).upsert("name: s\npipeline: []\n", "s", step_count=0)
    sid = ScanRepo(conn).create("import", pid)
    conn.commit()
    conn.close()
    v = DebugViewerWidget(path, 10 ** 9)
    v._overlay_job.wait(5000)
    v.auto_chk.setChecked(False)          # store, never rerun

    def add_row(meta):
        item = QListWidgetItem()
        item.setData(Qt.ItemDataRole.UserRole + 1, meta)
        item.setData(Qt.ItemDataRole.UserRole + 2, "PageDewarper")
        v._row_keys.append((sid, "A", "PageDewarper"))
        v._row_steps.append(4)
        prm = meta["replay_params"]["params"]
        v._overlay_geom.append({"curl": {"alpha": prm[6], "beta": prm[7],
                                         "gamma": 0.0}})
        v.strip.addItem(item)
        v.strip.setCurrentRow(v.strip.count() - 1)
        v._on_row_changed(v.strip.currentRow())
    v.add_row = add_row
    return v


def _single_page_meta():
    return {"replay_params": _plain_cubic_stamp(), "dewarp_spine_axis": None}


def test_gamma_is_disabled_with_a_reason_on_a_single_page(viewer):
    viewer.add_row(_single_page_meta())
    sl = viewer._sliders["gamma"]
    assert not sl.isEnabled()
    assert "binding" in sl.toolTip().lower()
    assert viewer._binding_note.text() == "not found"
    assert viewer._sliders["arch"].isEnabled()      # the cubic stays tunable


def test_setting_the_binding_side_stores_it_and_enables_gamma(viewer):
    from aglaia.storage.db import db_session
    from aglaia.storage.repo import ManualOverrideRepo
    viewer.add_row(_single_page_meta())
    viewer.binding_combo.setCurrentIndex(viewer.binding_combo.findData("left"))
    sid = viewer._row_keys[0][0]
    with db_session(viewer.db_path) as c:
        assert ManualOverrideRepo(c).get(sid, "A") == {"binding_side": "left"}
    assert viewer._sliders["gamma"].isEnabled()
    # ... and the preview now puts γ on the left edge.
    rp = _plain_cubic_stamp()
    lines = []
    viewer.canvas.set_preview = lines.append
    viewer._preview_curl(_curl(rp, 0.0))
    viewer._preview_curl(_curl(rp, 0.08))
    a, b = (np.asarray([p for ln in L for p in ln]) for L in lines)
    assert np.abs(a - b).max() > 5.0
    # "auto" removes the override again.
    viewer.binding_combo.setCurrentIndex(0)
    with db_session(viewer.db_path) as c:
        assert ManualOverrideRepo(c).get(sid, "A") == {}
    assert not viewer._sliders["gamma"].isEnabled()


def test_a_spread_page_reports_the_side_it_found(viewer):
    rp = _plain_cubic_stamp()
    viewer.add_row({"replay_params": rp,
                    "dewarp_spine_axis": {"s_x": 0.2, "x0": 0.0}})
    assert viewer._sliders["gamma"].isEnabled()
    assert viewer._binding_note.text() == "found: left edge"


# ── the live result (#273) ────────────────────────────────────────────

def _wait(pred, timeout_s=20.0):
    import time

    from PySide6.QtWidgets import QApplication
    t0 = time.monotonic()
    while not pred():
        QApplication.processEvents()
        if time.monotonic() - t0 > timeout_s:
            raise AssertionError("timed out")
        time.sleep(0.005)


@pytest.fixture()
def project_viewer(tmp_path):
    from PySide6.QtWidgets import QApplication

    from tests.dewarp_page import dewarp_project
    QApplication.instance() or QApplication([])
    path = str(tmp_path / "p.agl")
    ids = dewarp_project(path)
    v = DebugViewerWidget(path, ids["pages_dewarp"])
    v.auto_chk.setChecked(False)
    _wait(lambda: not v._overlay_job.isRunning())
    _wait(lambda: v._overlay_geom and v._overlay_geom[-1])   # composites in
    row = next(i for i, k in enumerate(v._row_keys) if k[2] == "PageDewarper")
    v.strip.setCurrentRow(row)
    _wait(lambda: v._tuner is not None or v._tuner_failed)
    assert v._tuner is not None, v._tuner_failed
    yield v
    _wait(lambda: v._solve_job is None)


def test_a_slider_move_shows_the_real_result_off_the_gui_thread(project_viewer):
    import time

    from aglaia.storage.debug_renderers import dewarp_grid_lattice
    v = project_viewer
    sl = v._sliders["tilt"]
    t0 = time.perf_counter()
    sl.setValue(sl.value() + 50)                # tilt +0.05
    dt = time.perf_counter() - t0
    # The handler only queues: no solve, no remap on the GUI thread.
    assert dt < 0.02, f"slider handler blocked {dt * 1000:.0f} ms"
    assert v.canvas._preview_image is None
    curl = v._pending_slider["curl"]
    _wait(lambda: v.canvas._preview_image is not None)
    _wait(lambda: v._solve_job is None)
    # The grid drawn is the rerun's: the same frozen-curl solve.
    want = dewarp_grid_lattice(v._tuner.solve(curl).replay_params, 18, 28)
    got = np.asarray([p for ln in v.canvas._preview[:want.shape[0]]
                      for p in ln])
    assert np.abs(got - want.reshape(-1, 2)).max() < 1e-3
    image, rect = v.canvas._preview_image
    assert rect == [float(x) for x in v._current_geom["output_rect"]]
    assert max(image.width(), image.height()) <= v.LIVE_MAX_SIDE
    assert "live result" in v._live_note.text()


def test_a_drag_never_queues_more_than_one_solve(project_viewer):
    v = project_viewer
    v.SLIDER_COMMIT_MS = 60_000     # a slow machine must not commit mid-test
    sl = v._sliders["arch"]
    started = []
    real = v._submit_live

    def spy():
        before = v._solve_job
        real()
        if v._solve_job is not None and v._solve_job is not before:
            started.append(1)
    v._submit_live = spy
    v._live_timer.timeout.disconnect()
    v._live_timer.timeout.connect(spy)
    for i in range(40):                          # a fast drag, no event loop
        sl.setValue(sl.value() + 1)
    _wait(lambda: v._solve_job is None and v._live_pending is None
          and not v._live_timer.isActive())
    assert 1 <= len(started) <= 3
    # ...and the last thing shown is the LAST position.
    assert v._from_curl(v._pending_slider["curl"],
                        v._soft_clip())["arch"] == pytest.approx(
        v._value_of("arch", sl.value()))


def test_the_hint_no_longer_claims_a_small_shift(project_viewer):
    page = project_viewer._editor_stack.widget(
        project_viewer._field_pages["curl"])
    texts = " ".join(w.text() for w in page.findChildren(type(
        project_viewer._live_note)))
    assert "shifts a little" not in texts


# ── "Find a better fit" (#274) ────────────────────────────────────────

def test_find_a_better_fit_offers_results_and_stores_the_pick(project_viewer):
    from PySide6.QtWidgets import QToolButton

    from aglaia.storage.db import db_session
    from aglaia.storage.repo import ManualOverrideRepo
    v = project_viewer
    v.find_btn.click()
    assert not v.find_btn.isEnabled()                  # searching, off-thread
    _wait(lambda: v.find_btn.isEnabled(), timeout_s=60)
    buttons = v._gallery.findChildren(QToolButton)
    assert 1 <= len(buttons) <= 4
    assert v._gallery.isVisible() or not v.isVisible()
    assert all("cost ×" in b.text() for b in buttons)
    buttons[0].click()
    _wait(lambda: v._solve_job is None and v._live_pending is None)
    sid = v._row_keys[0][0]
    with db_session(v.db_path) as c:
        stored = ManualOverrideRepo(c).get(sid, "A")["curl"]
    got = v._from_curl(stored, v._soft_clip())
    assert got["tilt"] == pytest.approx(
        v._value_of("tilt", v._sliders["tilt"].value()), abs=1e-3)
    assert v.canvas._preview_image is not None


def test_the_candidates_are_frozen_fits_a_stored_curl_reproduces():
    """No storage change: a candidate IS a `manual_overrides.curl`."""
    from aglaia.processors.curl_tuner import CurlTuner
    from tests.dewarp_page import dewarp_input, dewarper
    tuner = CurlTuner(dewarper(), dewarp_input())
    cands = tuner.candidates(3)
    assert cands and [c.cost for c in cands] == sorted(c.cost for c in cands)
    real = dewarper().run(dewarp_input(overrides={"curl": cands[0].curl}))
    assert real.meta["replay_params"] == cands[0].replay_params


# ── ranges, scale, dead zone, label (#281) ────────────────────────────

def test_the_curl_scale_is_fine_near_zero_and_round_trips():
    W = DebugViewerWidget
    for key in ("arch", "tilt", "gamma"):
        n = W._slider_max(key)
        mid = n // 2
        assert W._value_of(key, mid) == pytest.approx(0.0, abs=1e-12)
        lo, hi, _ = W._RANGES[key]
        assert W._value_of(key, 0) == pytest.approx(lo)
        assert W._value_of(key, n) == pytest.approx(hi)
        near = W._value_of(key, mid + 1) - W._value_of(key, mid)
        far = W._value_of(key, n) - W._value_of(key, n - 1)
        assert near < 0.5 * (hi - lo) / n < far       # finer than linear at 0
        assert near <= 0.0005                         # sub-thousandth steps
        for raw in (0, 1, mid - 7, mid, mid + 13, n - 1, n):
            assert W._raw_of(key, W._value_of(key, raw)) == raw
        assert W._raw_of(key, 10.0) == n and W._raw_of(key, -10.0) == 0


def test_skew_stays_linear():
    W = DebugViewerWidget
    assert W._value_of("skew_deg", W._raw_of("skew_deg", 2.35)) == \
        pytest.approx(2.35)


def test_a_dead_zone_is_shaded_and_flagged(viewer):
    rp = _plain_cubic_stamp()
    viewer.add_row({"replay_params": rp, "dewarp_spine_axis": None})
    for k, v in (("tilt", 0.30), ("arch", 0.0)):
        viewer._sliders[k].setValue(viewer._raw_of(k, v))
    arch = viewer._sliders["arch"]
    dead = arch.dead_ranges()
    assert len(dead) == 2                             # both ends, |arch| > 0.2
    assert viewer._value_of("arch", dead[0][1]) == pytest.approx(-0.2, abs=2e-3)
    assert viewer._value_of("arch", dead[1][0]) == pytest.approx(0.2, abs=2e-3)
    arch.grab()                                       # paints offscreen
    assert viewer._slider_labels["arch"].toolTip() == ""
    arch.setValue(viewer._raw_of("arch", 0.3))
    assert "nothing" in viewer._slider_labels["arch"].toolTip()
    viewer._sliders["tilt"].setValue(viewer._raw_of("tilt", 0.0))
    assert viewer._sliders["arch"].dead_ranges() == []


def test_the_arch_tooltip_says_where_the_sheet_is_pinned(viewer):
    rp = dict(_plain_cubic_stamp(), model_dims=[1.94, 2.0])
    viewer.add_row({"replay_params": rp, "dewarp_spine_axis": None})
    tip = viewer._sliders["arch"].toolTip()
    assert "52 % of the page width" in tip
    assert "%" not in viewer._slider_labels["arch"].text()


# ── the spine handle (#278) ───────────────────────────────────────────

def _mouse(kind, pt):
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QMouseEvent
    p = QPointF(float(pt.x()), float(pt.y()))
    return QMouseEvent(getattr(QEvent.Type, kind), p, p,
                       Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                       Qt.KeyboardModifier.NoModifier)


def _drag_knob(canvas, i, dx_view):
    from PySide6.QtCore import QPoint
    k = canvas._to_view(*canvas._handles[i]["knob"]).toPoint()
    canvas.mousePressEvent(_mouse("MouseButtonPress", k))
    for t in range(1, 11):
        canvas.mouseMoveEvent(_mouse("MouseMove",
                                     k + QPoint(int(dx_view * t / 10), 0)))
    canvas.mouseReleaseEvent(_mouse("MouseButtonRelease",
                                    k + QPoint(int(dx_view), 0)))


def test_the_spine_handle_places_the_fold_and_stores_it(project_viewer):
    from aglaia.storage.db import db_session
    from aglaia.storage.repo import ManualOverrideRepo
    v = project_viewer
    v.resize(1400, 1000)
    names = [h["name"] for h in v.canvas._handles]
    assert names == ["x0", "s"]                  # a bound page: both lines
    _drag_knob(v.canvas, 0, 60)                  # the fold, inward
    _wait(lambda: v._solve_job is None and v._live_pending is None)
    sid = v._row_keys[0][0]
    with db_session(v.db_path) as c:
        curl = ManualOverrideRepo(c).get(sid, "A")["curl"]
    assert 0.0 < curl["x0"] < 0.5 and "s" not in curl
    for k in ("alpha", "beta", "gamma"):
        assert k in curl
    _drag_knob(v.canvas, 1, 40)                  # the width, wider
    _wait(lambda: v._solve_job is None and v._live_pending is None)
    with db_session(v.db_path) as c:
        curl2 = ManualOverrideRepo(c).get(sid, "A")["curl"]
    assert curl2["x0"] == curl["x0"] and curl2["s"] > 0.15
    # The live result is the rerun of that curl, spine included.
    w_m = v._tuner.ctx.model_dims[0]
    sp = v._tuner.solve(curl2).replay_params["spine"]
    assert sp is None or sp["x0"] == pytest.approx(curl2["x0"] * w_m)
    # A slider move keeps the placed spine.
    sl = v._sliders["arch"]
    sl.setValue(sl.value() + 5)
    assert v._pending_slider["curl"]["x0"] == curl2["x0"]
    assert v._pending_slider["curl"]["s"] == curl2["s"]
    _wait(lambda: v._solve_job is None and v._live_pending is None
          and not v._live_timer.isActive())


def test_no_spine_handle_without_a_binding(viewer):
    viewer.add_row(_single_page_meta())
    assert viewer.canvas._handles == []


def test_a_placed_spine_enables_gamma_on_a_single_page(viewer):
    from aglaia.storage.db import db_session
    from aglaia.storage.repo import ManualOverrideRepo
    rp = _plain_cubic_stamp()
    viewer.add_row(_single_page_meta())
    sid = viewer._row_keys[0][0]
    with db_session(viewer.db_path) as c:
        ManualOverrideRepo(c).set(sid, "A", {"curl": dict(
            _curl(rp, 0.05), x0=0.0)})
        c.commit()
    viewer._configure_editor(0)
    assert viewer._sliders["gamma"].isEnabled()
    assert [h["name"] for h in viewer.canvas._handles] == ["x0", "s"]


# ── traced evidence (#279) ────────────────────────────────────────────

def test_the_canvas_traces_one_line_per_drag():
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QApplication

    from aglaia.gui.DebugEditCanvas import EditCanvas
    QApplication.instance() or QApplication([])
    c = EditCanvas()
    c.resize(400, 300)
    pix = QPixmap(200, 150)
    pix.fill()
    c.set_image(pix)
    got, deleted = [], []
    c.traced.connect(lambda k, pts: got.append((k, pts)))
    c.trace_deleted.connect(deleted.append)
    a = c._to_view(20, 70).toPoint()
    c.mousePressEvent(_mouse("MouseButtonPress", a))   # not in trace mode
    c.mouseReleaseEvent(_mouse("MouseButtonRelease", a))
    assert got == []
    c.set_trace_mode("text")
    c.mousePressEvent(_mouse("MouseButtonPress", a))
    for t in range(1, 21):
        c.mouseMoveEvent(_mouse("MouseMove", a + QPoint(8 * t, t // 4)))
    c.mouseReleaseEvent(_mouse("MouseButtonRelease", a + QPoint(160, 5)))
    assert len(got) == 1 and got[0][0] == "text"
    pts = np.asarray(got[0][1])
    assert len(pts) > 5 and pts[0][0] == pytest.approx(20, abs=1)
    assert pts[-1][0] > 90                                 # stage coords
    assert c._trace_kind is None                           # one stroke
    c.set_traces([{"kind": "text", "pts": got[0][1]}])
    mid = got[0][1][len(got[0][1]) // 2]
    c.mousePressEvent(_mouse("MouseButtonPress", c._to_view(*mid).toPoint()))
    assert deleted == [0]


def test_a_traced_line_is_stored_with_its_frame_and_cleared(viewer):
    from aglaia.storage.db import db_session
    from aglaia.storage.repo import ManualOverrideRepo
    viewer.add_row(_single_page_meta())
    viewer._current_geom = dict(viewer._current_geom or {},
                                frame_wh=[200, 150])
    btn = viewer._trace_btns["text"]
    btn.click()
    assert viewer.canvas._trace_kind == "text"
    viewer.canvas.traced.emit("text", [[10.0, 50.0], [100.0, 52.0]])
    assert not btn.isChecked()
    sid = viewer._row_keys[0][0]
    with db_session(viewer.db_path) as c:
        lines = ManualOverrideRepo(c).get(sid, "A")["lines"]
    assert lines == [{"kind": "text", "pts": [[10.0, 50.0], [100.0, 52.0]],
                      "frame_wh": [200, 150]}]
    assert len(viewer.canvas._traces) == 1
    viewer.canvas.trace_deleted.emit(0)
    with db_session(viewer.db_path) as c:
        assert "lines" not in ManualOverrideRepo(c).get(sid, "A")
    viewer.canvas.traced.emit("text", [[10.0, 50.0], [100.0, 52.0]])
    viewer._clear_override()
    with db_session(viewer.db_path) as c:
        assert ManualOverrideRepo(c).get(sid, "A") == {}


def test_an_edge_is_traced_as_a_vertical_line(viewer):
    """#280: the second trace button stores kind "vertical"; one trace mode
    at a time."""
    from aglaia.storage.db import db_session
    from aglaia.storage.repo import ManualOverrideRepo
    viewer.add_row(_single_page_meta())
    viewer._trace_btns["text"].click()
    viewer._trace_btns["vertical"].click()
    assert not viewer._trace_btns["text"].isChecked()
    assert viewer.canvas._trace_kind == "vertical"
    viewer.canvas.traced.emit("vertical", [[20.0, 10.0], [22.0, 140.0]])
    sid = viewer._row_keys[0][0]
    with db_session(viewer.db_path) as c:
        lines = ManualOverrideRepo(c).get(sid, "A")["lines"]
    assert [ln["kind"] for ln in lines] == ["vertical"]


# ── slopes past the soft bound ────────────────────────────────────────

def test_the_sliders_reach_the_slope_bound():
    from aglaia.processors.sheet_models import CURL_CLIP
    for key in ("arch", "tilt"):
        lo, hi, _ = DebugViewerWidget._RANGES[key]
        assert (lo, hi) == (-CURL_CLIP, CURL_CLIP)


def _saturated_meta():
    """A joint fit whose left slope sits on its bound: the raw value the
    solver leaves there is arbitrary, only its soft clip (−0.5) is real."""
    rp = _plain_cubic_stamp()
    rp["params"] = list(rp["params"])
    rp["params"][6:8] = [-273.0, 0.359]
    rp["soft_clip"] = True
    return {"replay_params": rp, "dewarp_spine_axis": {"s_x": 0.2, "x0": 0.0}}


def test_sliders_show_the_effective_slopes(viewer):
    viewer.add_row(_saturated_meta())
    beta = 0.5 * np.tanh(0.359 / 0.5)
    assert float(viewer._slider_labels["arch"].text()) == pytest.approx(
        (-0.5 - beta) / 2, abs=2e-3)
    assert float(viewer._slider_labels["tilt"].text()) == pytest.approx(
        (-0.5 + beta) / 2, abs=2e-3)


@pytest.mark.parametrize("key", ["tilt", "gamma"])
def test_the_first_slider_step_does_not_throw_the_page(viewer, key):
    from aglaia.processors.sheet_models import curl_slopes
    meta = _saturated_meta()
    viewer.add_row(meta)
    sl = viewer._sliders[key]
    sl.setValue(sl.value() + 1)
    curl = viewer._pending_slider["curl"]
    before = curl_slopes(*meta["replay_params"]["params"][6:8], soft_clip=True)
    after = curl_slopes(curl["alpha"], curl["beta"], soft_clip=True)
    assert np.allclose(before, after, atol=5e-3)


def test_raw_slopes_invert_the_soft_clip():
    from aglaia.processors.sheet_models import curl_slopes, raw_curl_slopes
    for a, b in ((0.0, 0.2), (-0.45, 0.31), (0.49, -0.49)):
        assert curl_slopes(*raw_curl_slopes(a, b), soft_clip=True) == \
            pytest.approx((a, b), abs=1e-9)
    assert np.all(np.isfinite(raw_curl_slopes(0.5, -7.0)))
