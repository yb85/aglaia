# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""PageRectifier as the default step (#322): hand edits on both of its
models, what a refused page costs, and which project gets the new default."""
import copy
import functools
import os
import sqlite3

import numpy as np
import pytest

from tests.dewarp_page import harness

W_JOINT = {"alpha": 0.1, "beta": -0.05, "gamma": 0.03, "mode": "joint"}
W_PAIR = {"alpha": 0.1, "beta": -0.05, "gamma": 0.03}


@functools.cache
def _built():
    gh = harness()
    sc = gh.Scene("rect_manual", lift_mm=14, pitch_deg=4, yaw_deg=2,
                  binding="right", page_w=100.0, page_h=150.0, dpi=200.0,
                  font_pt=10.0, offset_mm=(-50.0, 0.0))
    rend = gh.render(sc)
    steps = gh.pipeline_steps("book_curved_joint")
    buf, _ = gh.run_steps(rend.image, rend.dpi, sc.page_side, steps,
                          names=("pages_bw", "pages_deskew"))
    for k in ("replay_kind", "replay_params"):
        buf.meta.pop(k, None)
    return buf, next(s for s in steps if s["processor"] == "PageRectifier")


def _input(**overrides):
    buf = copy.deepcopy(_built()[0])
    if overrides:
        buf.meta["manual_overrides"] = overrides
    return buf


def _step(**options):
    step = copy.deepcopy(_built()[1])
    step["options"].update(options)
    return harness().build_processor(step)


def _quad():
    h, w = _built()[0].buffer.shape[:2]
    return {"quad": [[.1 * w, .1 * h], [.9 * w, .11 * h],
                     [.9 * w, .9 * h], [.1 * w, .9 * h]], "frame_wh": [w, h]}


# ── which model an edit runs on ──────────────────────────────────────────

def test_a_hand_set_curl_keeps_the_camera_evidence():
    """The sheet is the user's, the camera is still fitted: a joint page
    stays joint, at a fitted focal, with the pitch its margins ask for."""
    auto, hand = _step().run(_input()), _step().run(_input(curl=W_JOINT))
    assert auto.meta["rectify_mode"] == hand.meta["rectify_mode"] == "joint"
    p = hand.meta["replay_params"]
    assert p["params"][6:8] == pytest.approx([0.1, -0.05])
    assert p["spine"]["gamma"] == pytest.approx(0.03)
    prior = _step()
    prior._in_joint = True
    ctx, _ = prior._build_dewarp_problem(_input())
    assert abs(np.log(p["focal_length"] / ctx.focal)) > 0.01


@pytest.mark.parametrize("edit", [
    {"curl": W_PAIR},
    {"lines": [{"kind": "text", "pts": [[50, 300], [600, 305]]}]},
])
def test_an_edit_made_behind_the_keystone_runs_the_pair(edit):
    """From the pair's own row, or from a trap + dewarp pipeline."""
    out = _step().run(_input(**edit))
    assert out.meta["rectify_fallback"] == "manual_pair"
    assert not out.meta.get("review_reasons")


def test_a_curl_of_the_other_frame_is_dropped_not_misread():
    plain = _step().run(_input(**_quad())).meta["replay_params"]["dewarp"]
    out = _step().run(_input(curl=W_JOINT, **_quad()))
    assert out.meta["rectify_fallback"] == "manual_quad"
    assert out.meta["replay_params"]["dewarp"]["params"] == plain["params"]


# ── a refused page stops early ───────────────────────────────────────────

@pytest.mark.parametrize("limits, reason", [
    ({"focal_max_ratio": 1.0001}, "focal"),
    ({"margin_max_rms_char": 1e-6}, "margins"),
    ({"max_tilt_deg": 0.001}, "pose"),
])
def test_an_implausible_fit_never_reaches_the_remap(monkeypatch, limits, reason):
    from aglaia.processors.PageRectifier import PageRectifier
    monkeypatch.setattr(PageRectifier, "_finish_dewarp",
                        lambda *a, **k: pytest.fail("remapped"))
    out = _step(**limits).run(_input())
    assert out.meta["rectify_fallback"] == reason
    assert f"rectify:{reason}" in out.meta["review_reasons"]


def test_the_tilt_is_the_pages_not_the_gauges():
    """A slope of the sheet undone by a turn of the camera is a flat page
    seen straight on, whatever the model's z = 0 plane does."""
    from aglaia.processors.PageRectifier import PageRectifier
    # z = 0.5·x near x = 0 (α = 0.5, small support): the page plane turned 26.6°
    a = np.arctan(0.5)
    p = np.array([0.0, a, 0.0, 0, 0, 3, 0.5, 0.0])
    sup = (0.0, 0.02)
    tilt = PageRectifier._tilt_deg(p, spine=None, x_support=sup, page_w=1.0)
    assert tilt < 1.5
    p[1] = -a
    assert PageRectifier._tilt_deg(p, spine=None, x_support=sup,
                                   page_w=1.0) > 50


# ── the live preview and the debug view ──────────────────────────────────

def _project(path, **overrides):
    from aglaia.assets import config_path
    from aglaia.storage.db import open_db
    from aglaia.storage.persister import encode_image
    from aglaia.storage.repo import (
        ImageRepo,
        ManualOverrideRepo,
        NodeRepo,
        PipelineRepo,
        ProjectRepo,
        ScanRepo,
    )
    names = [s["name"] for s in harness().pipeline_steps("book_curved_joint")]
    i = names.index("pages_rectify") + 1
    conn = open_db(str(path))
    ProjectRepo(conn).init("T", "t")
    pid = PipelineRepo(conn).upsert(
        config_path("pipelines", "book_curved_joint.yaml").read_text(),
        "book_curved_joint", step_count=len(names))
    sid = ScanRepo(conn).create("import", pid)
    parent = None
    for idx, name, proc, b in (
            (i - 1, "pages_deskew", "SkewFinder", _input()),
            (i, "pages_rectify", "PageRectifier",
             _step().run(_input(**overrides)))):
        blob, fmt, w, h = encode_image(b.buffer, b.type.name)
        iid = ImageRepo(conn).insert(blob, fmt, b.type.name, w, h, b.dpi)
        parent = NodeRepo(conn).insert(
            scan_id=sid, parent_id=parent, pipeline_version_id=pid,
            step_idx=idx, step_name=f"{idx:02d}_{name}", processor_name=proc,
            branch_label="A", depth=idx, filestem="p", image_id=iid,
            meta={k: v for k, v in b.meta.items() if k != "manual_overrides"})
    if overrides:
        ManualOverrideRepo(conn).set(sid, "A", overrides)
    conn.commit()
    return conn, parent


@pytest.mark.parametrize("first, curl", [({}, W_JOINT), (_quad, W_PAIR)],
                         ids=["joint", "pair"])
def test_the_live_preview_is_the_rerun(tmp_path, first, curl):
    from aglaia.processors.curl_tuner import tuner_for_node
    first = first() if callable(first) else first
    conn, node = _project(tmp_path / "p.agl", **first)
    tuner = tuner_for_node(conn, node, overrides=first)
    conn.close()
    tuner.solve({**curl, "alpha": -0.2})        # an earlier drag leaves no trace
    fit = tuner.solve(curl)
    rp = _step().run(_input(curl=curl, **first)).meta["replay_params"]
    rp = rp.get("dewarp") or rp
    assert fit.replay_params["params"] == pytest.approx(rp["params"], abs=1e-5)
    assert fit.replay_params["focal_length"] == pytest.approx(rp["focal_length"])
    assert fit.replay_params["page_dims"] == pytest.approx(rp["page_dims"], abs=1e-4)


@pytest.mark.parametrize("mode", ["joint", "pair"])
def test_the_debug_view_shows_a_quad_row_and_a_curl_row(tmp_path, mode):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from aglaia.gui import DebugViewerTab as D
    app = QApplication.instance() or QApplication([])
    path = tmp_path / "p.agl"
    conn, node = _project(path, **(_quad() if mode == "pair" else {}))
    conn.close()
    view = D.DebugViewerWidget(str(path), node)
    try:
        assert view._overlay_job.wait(60_000)
        app.processEvents()
        n = view.strip.count()
        assert n == 3                       # deskew, keystone, sheet
        view.strip.setCurrentRow(n - 2)
        assert set(view._row_editable(n - 2)) == {"quad"}
        assert len(view._overlay_geom[n - 2]["quad"]) == 4
        assert view._live_key(n - 2) is None
        view.strip.setCurrentRow(n - 1)
        assert "curl" in view._row_editable(n - 1)
        assert "quad" not in view._row_editable(n - 1)
        assert view._live_key(n - 1) is not None
        assert "curl" in view._overlay_geom[n - 1]
        # an edit is stored in the frame of the row's model …
        view.auto_chk.setChecked(False)
        view._store({"curl": dict(W_PAIR)})
        view._on_traced("text", [(50, 300), (600, 305)])
        want = "joint" if mode == "joint" else None
        assert view._stored(n - 1)["curl"].get("mode") == want
        assert view._stored(n - 1)["lines"][0].get("mode") == want
        # … and one of the other frame is neither shown nor lost
        other = None if want else "joint"
        view._edit_mode = lambda _row: other
        assert "curl" not in view._stored(n - 1)
        view._store_lines(n - 1, [])
        assert len(view._stored_all(n - 1)["lines"]) == 1
    finally:
        while D._LIVE_JOBS:                 # a finished job may start the next
            for job in list(D._LIVE_JOBS):
                job.wait(60_000)
            app.processEvents()
        view.deleteLater()


def test_two_threads_can_silence_the_output_at_once():
    import sys
    import threading

    from aglaia.processors.PageDewarper import SuppressOutput
    before = (sys.stdout, sys.stderr)
    first, second = SuppressOutput(), SuppressOutput()
    first.__enter__()
    t = threading.Thread(target=second.__enter__)
    t.start()
    t.join()
    first.__exit__(None, None, None)            # out of order
    print("still silent")
    second.__exit__(None, None, None)
    assert (sys.stdout, sys.stderr) == before
    assert not sys.stdout.closed


# ── which pipeline a project runs ────────────────────────────────────────

def test_an_existing_project_keeps_its_pipeline(tmp_path):
    from aglaia.workers.headless import _project_pipeline
    path = tmp_path / "old.agl"
    assert _project_pipeline(path, "old") is None       # new: the default
    conn = sqlite3.connect(path)
    conn.execute("create table pipeline_versions "
                 "(id integer primary key, yaml_text, step_count, is_active)")
    conn.execute("insert into pipeline_versions values (1, 'name: mine', 8, 1)")
    conn.execute("insert into pipeline_versions values (2, 'name: later', 8, 0)")
    conn.commit()
    assert _project_pipeline(path, "old").read_text() == "name: mine"
    conn.execute("update pipeline_versions set step_count = 0")
    conn.commit()
    conn.close()
    assert _project_pipeline(path, "old") is None       # `aglaia ocr` only


def test_the_default_is_joint_and_the_pair_stays_selectable():
    from aglaia.app_data.modes import MODES
    from aglaia.assets import DEFAULT_PIPELINE, config_path
    assert DEFAULT_PIPELINE == "book_curved_joint"
    assert config_path("pipelines", f"{DEFAULT_PIPELINE}.yaml").is_file()
    assert MODES[0].pipeline == f"{DEFAULT_PIPELINE}.yaml"
    assert "book_curved_x2.yaml" in {m.pipeline for m in MODES}
