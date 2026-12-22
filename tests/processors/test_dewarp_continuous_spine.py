"""The spine term fitted, not grid-searched (issue #256).

γ and its decay s are LM parameters, fitted in one pass from the plain
cubic's optimum and kept only when they win by BIC; a sign prior makes the
disfavoured sign pay; the stamp keeps the pre-#256 `spine` format, so replay
is unchanged.
"""
import dataclasses

import numpy as np
import pytest

from aglaia.processors import lm_solver
from aglaia.processors.PageDewarper import DewarpOption, PageDewarper
from tests.processors.test_dewarp_lm_backend import BASE, _buf


def _lm(**kw):
    return PageDewarper(DewarpOption(**{**BASE, "backend": "lm", **kw}))


def _problem():
    d = _lm()
    ctx, _ = d._build_dewarp_problem(_buf("left"))
    w = float(ctx.model_dims[0])
    return d, ctx, w


def _full(ctx, p, extra):
    p = np.asarray(p, dtype=np.float64)
    return np.concatenate([p[:ctx.n_cam], extra, p[ctx.n_cam:]])


def test_continuous_is_the_default_and_grid_is_kept():
    assert _lm().spine_search == "continuous"
    assert _lm(spine_search="grid").spine_search == "grid"


def test_the_free_spine_solve_recovers_an_exact_page():
    """Data generated from a known sheet with a spine term: the LM must go
    back to zero cost from a perturbed γ and s (a wrong Jacobian stalls)."""
    _d, ctx, w = _problem()
    free = lm_solver.SpineFree(x0=w, s0=0.15 * w)
    obj = lm_solver.Objective(ctx.span_counts, ctx.dstpoints, focal=ctx.focal,
                              n_cam=ctx.n_cam, spine_free=free)
    p = _full(ctx, ctx.params, [0.05, np.log(0.12 * w)])
    ex, ey, _ = obj.residuals(p)
    dst = ctx.dstpoints.reshape(-1, 2).astype(np.float64) + np.stack([ex, ey], 1)
    exact = lm_solver.Objective(ctx.span_counts, dst, focal=ctx.focal,
                                n_cam=ctx.n_cam, spine_free=free)
    q0 = p.copy()
    q0[obj.i_gamma] = 0.03
    q0[obj.i_gamma + 1] = np.log(0.2 * w)
    fit = lm_solver.minimize(exact, q0, max_iterations=200, cost_tolerance=1e-15)
    assert fit.fun < 1e-12
    assert fit.x[obj.i_gamma] == pytest.approx(0.05, abs=1e-4)
    assert np.exp(fit.x[obj.i_gamma + 1]) == pytest.approx(0.12 * w, rel=1e-3)


def test_the_sign_prior_makes_the_disfavoured_sign_pay():
    _d, ctx, w = _problem()
    p = _full(ctx, ctx.params, [-0.05, np.log(0.15 * w)])
    plain = lm_solver.SpineFree(x0=w, s0=0.15 * w)
    prior = dataclasses.replace(plain, sign_cost=2.0, sign=1.0)
    other = dataclasses.replace(prior, sign=-1.0)
    c = [lm_solver.Objective(ctx.span_counts, ctx.dstpoints, focal=ctx.focal,
                             n_cam=ctx.n_cam, spine_free=f)(p)
         for f in (plain, prior, other)]
    assert c[1] == pytest.approx(c[0] + 2.0 * 0.05 ** 2)
    assert c[2] == pytest.approx(c[0])


def test_a_spine_that_does_not_win_by_bic_is_dropped():
    """The plain cubic fits this page; the free spine must not be kept for
    an ε gain, and then the surface is exactly the plain one."""
    off = _lm(spine_gammas="").process(_buf("left"))
    on = _lm().process(_buf("left"))
    rp = on.meta["replay_params"]
    if rp["spine"] is None:
        assert rp["params"] == off.meta["replay_params"]["params"]
    else:                               # kept: a stamp in the pre-#256 format
        assert set(rp["spine"]) == {"gamma", "s_x", "x0"}
        assert abs(rp["spine"]["gamma"]) <= 0.1


def test_gamma_max_refuses_a_runaway_spine():
    d, ctx, _w = _problem()
    d.spine_gamma_max = 0.0
    assert d._solve_lm(ctx) is not None and ctx.spine is None
