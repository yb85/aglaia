"""Evidence-scaled dewarp priors on sparse pages (issue #248).

A page with few or short text lines cannot identify the full camera + sheet:
left free, yaw trades against curl and the fit magnifies glyphs, squeezes a
column or arches a title at a remap the OOB gate passes. Such a page is WEAK
and is fitted under priors (no γ grid, no slope emphasis, a curl prior and a
yaw/roll prior; below `flat_below_spans` a flat sheet). A dense page must not
be touched at all.
"""
import numpy as np
import pytest

from aglaia.processors.PageDewarper import (DewarpOption, PageDewarper,
                                            _span_evidence)
from tests.processors.test_dewarp_lm_backend import BASE, _buf

OFF = dict(weak_min_spans=0, weak_min_cover=0.0)


def _lm(**kw):
    return PageDewarper(DewarpOption(**{**BASE, "backend": "lm",
                                        "spine_gammas": "0.02, 0.05, 0.10",
                                        "slope_emphasis": 1.0, **kw}))


def _sparse(n_lines, page_side="left"):
    """The fixture page with all but `n_lines` text lines whited out — a
    synthetic sparse page whose surviving lines are real, curled text."""
    b = _buf(page_side)
    img = b.buffer
    g = img if img.ndim == 2 else img.mean(axis=2)
    ink = (g < 128).sum(axis=1)
    rows = ink > 0.02 * g.shape[1]
    # Runs of inked rows = text lines.
    edges = np.flatnonzero(np.diff(np.r_[0, rows.astype(int), 0]))
    bands = [(a, e) for a, e in zip(edges[::2], edges[1::2]) if e - a >= 4]
    keep = bands[len(bands) // 4:len(bands) // 4 + n_lines]
    assert len(keep) == n_lines
    mask = np.zeros(g.shape[0], bool)
    for a, e in keep:
        mask[max(a - 3, 0):e + 3] = True
    img[~mask] = 255
    return b


def test_span_evidence_counts_spans_and_their_cover():
    # origin row, then two full-width spans and one half-width span
    dst = np.array([[0, 0], [0, 1], [1, 1], [0, 2], [1, 2], [0, 3], [0.5, 3]],
                   float)
    n, cover = _span_evidence(dst, [2, 2, 2])
    assert n == 3
    assert cover == pytest.approx((1 + 1 + 0.5) / 3)


def test_a_dense_page_is_not_weak_and_is_fitted_exactly_as_before():
    on = _lm().process(_buf("left"))
    off = _lm(**OFF).process(_buf("left"))
    assert on.meta["dewarp_weak"] is False
    assert on.meta["dewarp_n_spans"] >= 10
    assert on.meta["replay_params"]["params"] == off.meta["replay_params"]["params"]
    assert on.meta["replay_params"]["spine"] == off.meta["replay_params"]["spine"]
    assert on.meta["replay_params"]["slope_emphasis"] == 1.0


def test_a_very_sparse_page_stays_flat():
    out = _lm().process(_sparse(4))
    m, rp = out.meta, out.meta["replay_params"]
    assert m["success"] is True
    assert m["dewarp_weak"] is True and m["dewarp_n_spans"] < 6
    assert rp["params"][6] == 0.0 and rp["params"][7] == 0.0
    assert rp["spine"] is None
    assert rp["slope_emphasis"] == 0.0
    assert m["dewarp_cost"] is not None and m["dewarp_cost"] >= 0.0


def test_a_weak_page_is_fitted_under_the_priors():
    """6-9 spans: curl is still fitted, but without the γ grid and with yaw
    and roll pulled toward fronto-parallel."""
    d = _lm()
    ctx, early = d._build_dewarp_problem(_sparse(8))
    assert early is None
    assert ctx.weak and 6 <= ctx.n_spans < 10
    calls = []
    from aglaia.processors import lm_solver
    real = lm_solver.minimize

    def spy(obj, x0, **kw):
        calls.append((obj.cubic_cost, obj.yaw_roll_cost, obj.spine,
                      kw.get("freeze_curl", False)))
        return real(obj, x0, **kw)

    lm_solver.minimize = spy
    try:
        d._solve_lm(ctx)
    finally:
        lm_solver.minimize = real
    # One plain solve per deterministic curl seed (#250), each under the
    # priors; no γ grid (no spine candidate), curl not frozen.
    seeds = d._curl_seeds(ctx.params, ctx.binding_side)
    assert calls == [(2e-3, 40.0, None, False)] * len(seeds)
    assert ctx.spine is None and not ctx.flat
    assert ctx.slope_emphasis == 0.0


def test_the_rule_can_be_switched_off():
    ctx, _ = _lm(**OFF)._build_dewarp_problem(_sparse(4))
    assert not ctx.weak and ctx.slope_emphasis == 1.0
