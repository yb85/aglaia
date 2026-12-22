# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The manual curl on PageDewarper (milestone "Manual dewarp controls").

A hand-set γ is a lift AT the binding. On a single-page capture nothing
upstream says which edge is bound, so γ used to be dropped without a word
(#272); a per-page `binding_side` override now gives it somewhere to go.
"""
import numpy as np
import pytest

from tests.dewarp_page import dewarp_input, dewarper

CURL = {"alpha": 0.05, "beta": 0.05, "gamma": 0.08}


def _run(**kw):
    return dewarper().run(dewarp_input(**kw))


def test_a_single_page_has_no_spine_axis():
    out = _run(page_side=False, overrides={"curl": CURL})
    assert out.meta["dewarp_spine_axis"] is None
    assert out.meta["replay_params"]["spine"] is None      # γ had nowhere to go


def test_a_binding_side_override_lets_gamma_act():
    plain = _run(page_side=False, overrides={"curl": CURL})
    bound = _run(page_side=False,
                 overrides={"curl": CURL, "binding_side": "left"})
    spine = bound.meta["replay_params"]["spine"]
    assert spine is not None and spine["gamma"] == CURL["gamma"]
    assert spine["x0"] == 0.0                              # the LEFT edge
    assert bound.meta["dewarp_spine_axis"]["x0"] == 0.0
    assert "binding_side" in bound.meta["manual"]
    assert "binding_side" not in plain.meta.get("manual", [])
    assert (plain.buffer.shape != bound.buffer.shape
            or not np.array_equal(plain.buffer, bound.buffer))


def test_the_override_wins_over_the_page_layout():
    """The layout says right page (bound on the left); the user says right."""
    out = _run(overrides={"binding_side": "right"})
    axis = out.meta["dewarp_spine_axis"]
    assert axis["x0"] == out.meta["replay_params"]["model_dims"][0]


def test_no_override_reads_the_layout_as_before():
    out = _run()
    assert out.meta["dewarp_spine_axis"]["x0"] == 0.0      # right page: left edge
    assert "manual" not in out.meta or "binding_side" not in out.meta["manual"]


# ── the live preview is the rerun (#273) ──────────────────────────────

def test_the_tuner_is_the_rerun():
    """The old preview drew the new curl with the OLD pose; the rerun
    re-fits the pose (on D12, 6 px against 57 px for tilt +0.05). The tuner
    runs the rerun's own frozen-curl solve, so it must stamp exactly what the
    rerun stamps — the grid, the page size, the cost."""
    from aglaia.processors.curl_tuner import CurlTuner
    tuner = CurlTuner(dewarper(), dewarp_input(overrides={"force": True}))
    for curl in (CURL, {"alpha": -0.06, "beta": 0.10, "gamma": 0.0}):
        fit = tuner.solve(curl)
        real = dewarper().run(dewarp_input(overrides={"curl": curl,
                                                      "force": True}))
        assert fit.replay_params == real.meta["replay_params"]
        assert fit.cost == real.meta["dewarp_cost"]
        assert fit.out_wh == (real.buffer.shape[1], real.buffer.shape[0])
        small = tuner.render(fit, max_side=300)
        assert max(small.shape[:2]) <= 300


def test_the_tuner_ignores_a_stored_curl_but_keeps_the_binding_side():
    from aglaia.processors.curl_tuner import CurlTuner
    tuner = CurlTuner(dewarper(), dewarp_input(
        page_side=False,
        overrides={"curl": {"alpha": 0.3}, "binding_side": "left"}))
    fit = tuner.solve(CURL)
    assert fit.replay_params["params"][6] == pytest.approx(CURL["alpha"])
    assert fit.replay_params["spine"]["x0"] == 0.0


def test_a_tuner_from_the_stored_nodes_matches(tmp_path):
    """Rebuilt from the project — the input node decoded as a rerun decodes
    it, the step's options from the stored pipeline."""
    from aglaia.processors.curl_tuner import CurlTuner, tuner_for_node
    from aglaia.storage.db import open_db
    from tests.dewarp_page import dewarp_project
    ids = dewarp_project(str(tmp_path / "p.agl"))
    conn = open_db(str(tmp_path / "p.agl"))
    try:
        stored = tuner_for_node(conn, ids["pages_dewarp"])
    finally:
        conn.close()
    direct = CurlTuner(dewarper(), dewarp_input())
    assert (stored.solve(CURL).replay_params
            == direct.solve(CURL).replay_params)


def test_a_passthrough_page_cannot_be_tuned():

    from aglaia.processors.curl_tuner import CurlTuner, TunerUnavailable
    buf = dewarp_input()
    buf.buffer[:] = 255                         # no text, no spans
    with pytest.raises(TunerUnavailable):
        CurlTuner(dewarper(), buf)


# ── the spine handle (#278) ───────────────────────────────────────────

def test_a_placed_spine_is_the_one_fitted_and_stamped():
    """`x0` / `s` are in units of the model page width; the stamp carries the
    spine in model units, so replay needs nothing new."""
    curl = dict(CURL, x0=0.1, s=0.05)
    out = _run(overrides={"curl": curl})
    rp = out.meta["replay_params"]
    w_m = rp["model_dims"][0]
    assert rp["spine"]["x0"] == pytest.approx(0.1 * w_m)
    assert rp["spine"]["s_x"] == pytest.approx(0.05 * w_m)
    assert rp["spine"]["gamma"] == CURL["gamma"]
    assert out.meta["dewarp_spine_axis"] == {"x0": rp["spine"]["x0"],
                                             "s_x": rp["spine"]["s_x"]}
    plain = _run(overrides={"curl": CURL})
    assert plain.meta["replay_params"]["spine"]["s_x"] == pytest.approx(
        0.15 * w_m)                        # no keys: the default decay


def test_a_placed_spine_needs_no_binding_side():
    """A single page has no binding side, so γ alone is ignored (#272); a
    placed `x0` says where the binding is."""
    out = _run(page_side=False, overrides={"curl": dict(CURL, x0=0.0)})
    assert out.meta["replay_params"]["spine"]["x0"] == 0.0
    only_s = _run(page_side=False, overrides={"curl": dict(CURL, s=0.05)})
    assert only_s.meta["replay_params"]["spine"] is None


def test_the_spine_keys_round_trip_and_are_clamped(tmp_path):
    from aglaia.storage.db import db_session
    from aglaia.storage.repo import ManualOverrideRepo
    from tests.dewarp_page import dewarp_project
    curl = dict(CURL, x0=0.2, s=0.08)
    ids = dewarp_project(str(tmp_path / "p.agl"), overrides={"curl": curl})
    with db_session(str(tmp_path / "p.agl")) as c:
        assert ManualOverrideRepo(c).get(ids["scan_id"], "A")["curl"] == curl
    wild = _run(overrides={"curl": dict(CURL, x0=9.0, s=-1.0)})
    sp, w_m = (wild.meta["replay_params"]["spine"],
               wild.meta["replay_params"]["model_dims"][0])
    assert sp["x0"] == pytest.approx(1.25 * w_m)
    assert sp["s_x"] == pytest.approx(0.02 * w_m)


def test_the_tuner_is_the_rerun_with_a_placed_spine():
    from aglaia.processors.curl_tuner import CurlTuner
    tuner = CurlTuner(dewarper(), dewarp_input(overrides={"force": True}))
    curl = dict(CURL, x0=0.05, s=0.06)
    fit = tuner.solve(curl)
    real = dewarper().run(dewarp_input(overrides={"curl": curl,
                                                  "force": True}))
    assert fit.replay_params == real.meta["replay_params"]
    assert fit.cost == real.meta["dewarp_cost"]
