# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Traced vertical edges (#280): a margin, a column rule or the page edge the
user traces (`manual_overrides.lines`, kind "vertical") becomes a margin
anchor (#254) on every text line that ends near it — the only vertical
evidence the fit can get, and the only control that reaches pitch / shear."""
import copy

import numpy as np
import pytest

from tests.dewarp_page import dewarp_input, dewarper


def _left_edge():
    """A polyline along the left ends of the synthetic page's lines."""
    from page_dewarp.normalisation import norm2pix
    pdw = dewarper()
    buf = dewarp_input()
    ctx, _ = pdw._build_dewarp_problem(copy.deepcopy(buf))
    s = ctx.img.shape[1] / ctx.small.shape[1]
    ends = np.asarray([norm2pix(ctx.small.shape, sp, False).reshape(-1, 2)[0]
                       for sp in ctx.span_points]) * s - ctx.pad_px
    h, w = buf.buffer.shape[:2]
    ends = ends[np.argsort(ends[:, 1])]
    flush = ends[ends[:, 0] < np.median(ends[:, 0]) + 6]   # not indented
    pts = [[float(x) - 12, float(y)] for x, y in flush]
    pts[0][1] -= 10
    pts[-1][1] += 10
    return {"kind": "vertical", "frame_wh": [w, h], "pts": pts}


def _run(overrides=None, **options):
    return dewarper(**options).run(dewarp_input(overrides=overrides))


def _ctx(overrides, **options):
    pdw = dewarper(**options)
    ctx, _ = pdw._build_dewarp_problem(dewarp_input(overrides=overrides))
    return pdw, ctx


def test_a_traced_edge_anchors_the_lines_that_end_on_it():
    pdw, ctx = _ctx({"lines": [_left_edge()]})
    a = ctx.anchors
    assert a is not None and a.n_margin == 1
    assert a.n >= 0.6 * len(ctx.span_points)         # the flush lines
    assert a.weight == pdw.trace_edge_weight
    plain = _run()
    out = _run({"lines": [_left_edge()]})
    assert "lines" in out.meta["manual"]
    assert out.meta["replay_params"] != plain.meta["replay_params"]
    # the stamp keeps the usual layout: replay needs nothing new
    assert len(out.meta["replay_params"]["params"]) == len(
        plain.meta["replay_params"]["params"])


def test_an_edge_through_the_lines_anchors_nothing():
    edge = _left_edge()
    mid = 0.5 * edge["frame_wh"][0]
    edge["pts"] = [[mid, p[1]] for p in edge["pts"]]   # cuts every line
    _, ctx = _ctx({"lines": [edge]})
    assert ctx.anchors is None
    assert (_run({"lines": [edge]}).meta["replay_params"]
            == _run().meta["replay_params"])


def test_a_traced_edge_steers_a_hand_set_curl_too():
    """Detected margins steer only the automatic fit; the user's edge is
    evidence for every fit — and the tuner poses the same problem."""
    from aglaia.processors.curl_tuner import CurlTuner
    curl = {"alpha": 0.05, "beta": 0.05, "gamma": 0.0}
    _, ctx = _ctx({"lines": [_left_edge()], "curl": curl})
    assert ctx.anchors is not None
    lines = [_left_edge()]
    tuner = CurlTuner(dewarper(), dewarp_input(
        overrides={"lines": lines, "force": True}))
    fit = tuner.solve(curl)
    real = _run({"lines": lines, "curl": curl, "force": True})
    assert fit.replay_params == real.meta["replay_params"]
    assert fit.cost == pytest.approx(real.meta["dewarp_cost"])
    free = _run({"curl": curl, "force": True})
    assert free.meta["replay_params"] != real.meta["replay_params"]


def test_traced_edges_join_the_detected_margins():
    pdw, auto = _ctx(None, margin_weight=64.0)
    if auto.anchors is None:
        pytest.skip("no detected margin on the synthetic page")
    _, both = _ctx({"lines": [_left_edge()]}, margin_weight=64.0)
    a = both.anchors
    assert a.n_margin == auto.anchors.n_margin + 1
    assert len(both.anchor_init) == a.n_margin
    w = np.broadcast_to(a.weight, (a.n,))
    assert set(np.unique(w)) <= {64.0, pdw.trace_edge_weight}
    out = _run({"lines": [_left_edge()]}, margin_weight=64.0)
    assert out.meta["replay_params"]["params"]
