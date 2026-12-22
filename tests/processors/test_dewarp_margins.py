"""Justified-margin constraints in the LM dewarp (issue #254).

Line ends that sit on a justified margin lie on one vertical line of the
page. The anchors tie them to a shared page-x (a new global of the solve);
the margin detection must find real margins and refuse centred or ragged
line ends; with the option off the fit is untouched.
"""
import dataclasses

import numpy as np

from aglaia.processors import lm_solver
from aglaia.processors.PageDewarper import DewarpOption, PageDewarper, _margin_members
from tests.processors.test_dewarp_lm_backend import BASE, _buf

ON = {"margin_weight": 64.0, "margin_min_lines": 4, "margin_min_full": 3}


def _lm(**kw):
    return PageDewarper(DewarpOption(**{**BASE, "backend": "lm", **kw}))


def _ends(lefts, rights, dy=30.0):
    return [(xl, i * dy, xr, i * dy) for i, (xl, xr) in enumerate(zip(lefts, rights))]


def _members(ends):
    return _margin_members(ends, tol=6.0, min_lines=4, min_full=3,
                           min_extent=100.0, min_frac=0.3)


def test_a_justified_block_has_a_left_and_a_right_margin():
    rng = np.random.default_rng(0)
    ends = _ends(100 + rng.normal(0, 1, 20), 900 + rng.normal(0, 1, 20))
    sides = sorted(side for side, _m in _members(ends))
    assert sides == [0, 1]


def test_paragraph_ends_and_indents_do_not_break_the_margin():
    lefts = [100.0] * 20
    rights = [900.0] * 20
    lefts[5] = lefts[12] = 160.0          # indents
    rights[4] = rights[11] = 500.0        # paragraph ends
    got = {side: m for side, m in _members(_ends(lefts, rights))}
    assert 5 not in got[0] and 4 not in got[1]
    assert len(got[0]) == 18 and len(got[1]) == 18


def test_centred_and_ragged_text_has_no_margin():
    rng = np.random.default_rng(1)
    w = rng.uniform(300, 800, 20)
    assert _members(_ends(500 - w / 2, 500 + w / 2)) == []          # centred
    assert _members(_ends([100.0] * 20, 100 + w)) == []              # ragged right


def test_two_columns_get_a_margin_pair_each():
    lefts = [100.0, 520.0] * 10
    rights = [480.0, 900.0] * 10
    ends = [(xl, (i // 2) * 30.0, xr, (i // 2) * 30.0)
            for i, (xl, xr) in enumerate(zip(lefts, rights))]
    assert sorted(side for side, _m in _members(ends)) == [0, 0, 1, 1]


def test_the_anchored_solve_recovers_an_exact_page():
    """Data generated from a known sheet: the LM with anchors must go back
    to zero cost (a wrong anchor Jacobian stalls far from it)."""
    d = _lm(**ON)
    ctx, _ = d._build_dewarp_problem(_buf("left"))
    assert ctx.anchors is not None and ctx.anchors.n_margin >= 2
    obj = lm_solver.Objective(ctx.span_counts, ctx.dstpoints, focal=ctx.focal,
                              n_cam=ctx.n_cam, anchors=ctx.anchors)
    p = lm_solver.minimize(obj, d._with_margins(ctx, ctx.params)).x
    ex, ey, _ = obj.residuals(p)
    ax, ay, _ = obj.anchor_residuals(p)
    dst = ctx.dstpoints.reshape(-1, 2).astype(np.float64) + np.stack([ex, ey], 1)
    anc = dataclasses.replace(ctx.anchors, dst=ctx.anchors.dst + np.stack([ax, ay], 1))
    exact = lm_solver.Objective(ctx.span_counts, dst, focal=ctx.focal,
                                n_cam=ctx.n_cam, anchors=anc)
    q0 = p.copy()
    q0[0:3] += 0.01
    q0[6] += 0.05
    q0[ctx.n_cam] += 0.02                 # a margin's page-x
    fit = lm_solver.minimize(exact, q0, max_iterations=100, cost_tolerance=1e-14)
    assert fit.fun < 1e-12


def test_off_by_default_and_the_stamp_layout_is_unchanged():
    off = _lm().process(_buf("left"))
    on = _lm(**ON).process(_buf("left"))
    assert len(on.meta["replay_params"]["params"]) == len(off.meta["replay_params"]["params"])
    assert on.meta["replay_params"]["params"] != off.meta["replay_params"]["params"]
    zero = _lm(margin_weight=0.0, margin_min_lines=4).process(_buf("left"))
    assert zero.meta["replay_params"]["params"] == off.meta["replay_params"]["params"]
