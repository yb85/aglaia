# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Traced text lines (#279): a line the user draws along a row of text the
detector missed becomes one more span of the fit, weighted `trace_weight`.
`manual_overrides.lines = [{kind: "text", pts: [[x, y], …], frame_wh}]`, in
the dewarp's input frame."""
import copy

import numpy as np
import pytest

from tests.dewarp_page import dewarp_input, dewarper


def _row_px(k: int) -> np.ndarray:
    """Detected span `k` of the synthetic page, in input pixels."""
    from page_dewarp.normalisation import norm2pix
    pdw = dewarper()
    ctx, _ = pdw._build_dewarp_problem(dewarp_input())
    s = ctx.img.shape[1] / ctx.small.shape[1]
    pts = norm2pix(ctx.small.shape, ctx.span_points[k], False).reshape(-1, 2)
    return pts * s - ctx.pad_px


def _missing_row_input():
    """The page with one mid-page text row painted out, and that row."""
    buf = dewarp_input()
    pdw = dewarper()
    ctx, _ = pdw._build_dewarp_problem(copy.deepcopy(buf))
    k = len(ctx.span_points) // 2
    row = _row_px(k)
    h_px = max(4, int(round(0.012 * buf.buffer.shape[0])))
    for x, y in row.astype(int):
        buf.buffer[max(0, y - 3 * h_px):y + h_px, max(0, x - 12):x + 12] = 255
    return buf, row, len(ctx.span_points)


def _trace(row, buf, **kw):
    h, w = buf.buffer.shape[:2]
    return dict(kind="text", pts=row[::3].tolist(), frame_wh=[w, h], **kw)


def test_a_traced_line_joins_the_fit_with_its_weight():
    buf, row, _ = _missing_row_input()
    plain = dewarper().run(copy.deepcopy(buf))
    traced_buf = copy.deepcopy(buf)
    traced_buf.meta["manual_overrides"] = {"lines": [_trace(row, buf)]}
    pdw = dewarper()
    ctx, _ = pdw._build_dewarp_problem(copy.deepcopy(traced_buf))
    assert len(ctx.span_points) == plain.meta["dewarp_n_spans"] + 1
    n_tr = len(ctx.span_points[-1])
    assert np.all(ctx.weights[-n_tr:] >= pdw.trace_weight)
    out = dewarper().run(traced_buf)
    assert "lines" in out.meta["manual"]
    assert out.meta["replay_params"] != plain.meta["replay_params"]


def _output_rows(rp, pts, in_hw):
    """Output (x, y) of input points: the nearest pixel of the remap."""
    from aglaia.processors.PageDewarper import PageDewarper
    im_x, im_y, pad = PageDewarper._replay_sample_map(in_hw, rp)
    gx, gy = im_x.ravel() - pad, im_y.ravel() - pad
    out = []
    for x, y in pts:
        i = int(np.argmin((gx - x) ** 2 + (gy - y) ** 2))
        out.append(divmod(i, im_x.shape[1])[::-1])
    return np.asarray(out, dtype=float)


def test_a_traced_line_comes_out_straight():
    buf, row, _ = _missing_row_input()
    buf.meta["manual_overrides"] = {"lines": [_trace(row, buf)]}
    out = dewarper().run(buf)
    xy = _output_rows(out.meta["replay_params"], row[2:-2],
                      buf.buffer.shape[:2])
    assert np.ptp(xy[:, 1]) <= 2.0            # one output row, ±1 px


def test_a_line_drawn_on_another_frame_is_dropped():
    buf, row, _ = _missing_row_input()
    plain = dewarper().run(copy.deepcopy(buf))
    buf.meta["manual_overrides"] = {"lines": [dict(_trace(row, buf),
                                                   frame_wh=[10, 10])]}
    out = dewarper().run(buf)
    assert "lines" in out.meta["manual_dropped"]
    assert "lines" not in out.meta.get("manual", [])
    assert out.meta["replay_params"] == plain.meta["replay_params"]


def test_traced_lines_can_lift_the_span_guard():
    """The user traced the lines the detector could not find: a page under
    `min_spans` is fitted instead of passed through."""
    buf, row, _ = _missing_row_input()
    ctx, _ = dewarper()._build_dewarp_problem(copy.deepcopy(buf))
    need = len(ctx.span_points) + 1                  # one detected short
    assert dewarper(min_spans=need).run(
        copy.deepcopy(buf)).meta.get("fallback_reason")
    buf.meta["manual_overrides"] = {"lines": [_trace(row, buf)]}
    out = dewarper(min_spans=need).run(buf)
    assert out.meta["replay_params"]["params"]


def test_the_tuner_is_the_rerun_with_a_traced_line():
    from aglaia.processors.curl_tuner import CurlTuner
    buf, row, _ = _missing_row_input()
    lines = [_trace(row, buf)]
    tb = copy.deepcopy(buf)
    tb.meta["manual_overrides"] = {"lines": lines, "force": True}
    tuner = CurlTuner(dewarper(), tb)
    curl = {"alpha": 0.05, "beta": 0.05, "gamma": 0.0}
    fit = tuner.solve(curl)
    rb = copy.deepcopy(buf)
    rb.meta["manual_overrides"] = {"lines": lines, "force": True,
                                   "curl": curl}
    real = dewarper().run(rb)
    assert fit.replay_params == real.meta["replay_params"]
    assert fit.cost == pytest.approx(real.meta["dewarp_cost"])
