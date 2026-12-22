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
