# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""PageDewarper's deterministic curl multi-start (#250).

It replaced a worker-local ring of recent same-side fits, which made a page's
curl depend on which worker had solved which pages before it, and in what
order. The acceptance criterion of the issue — same output with 1 vs 4
workers and in reverse page order — reduces to: the output of a page does not
depend on what the processor instance processed before. Each chain worker is
its own process holding its own instance, so "4 workers" is "a fresh
instance", and "reverse order" is "another history on the same instance"."""

from __future__ import annotations

import pickle
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from aglaia.ImageBuffer import ImageBuffer
from aglaia.processors.PageDewarper import DewarpOption, PageDewarper

FIX = Path(__file__).parent / "fixtures"
BASE = {"baseline_source": "bottom", "cubic_cost": 0.0, "focal_length": 1.3,
        "backend": "lm", "principal_point": True, "spine_weight_boost": 4.0}


def _buf(page_side, mirrored=False):
    with open(FIX / "dewarp_input_0.pkl", "rb") as f:
        m = pickle.load(f)
    img = cv2.imdecode(np.frombuffer(m["buf_png"], np.uint8),
                       cv2.IMREAD_UNCHANGED)
    if mirrored:                # a second, differently curled page
        img = cv2.flip(img, 1)
    b = ImageBuffer(img.copy(), m["type"], dpi=m["dpi"], filestem=m["filestem"])
    b.branch_label = m["branch_label"]
    b.meta = dict(m["meta"])
    b.meta["page_side"] = page_side
    return b


# Two pages × both sides: enough history for the old ring to have moved the
# seed (it seeded from the very first same-side fit).
PAGES = [("left", False), ("left", True), ("right", False), ("right", True)]


def _signature(out):
    rp = out.meta["replay_params"]
    return (np.asarray(rp["params"]).tobytes(),
            (rp.get("spine") or {}).get("gamma"),
            np.ascontiguousarray(out.buffer).tobytes())


def test_output_is_independent_of_worker_and_page_order():
    fresh = [_signature(PageDewarper(DewarpOption(**BASE)).process(_buf(*p)))
             for p in PAGES]

    one_worker = PageDewarper(DewarpOption(**BASE))
    in_order = [_signature(one_worker.process(_buf(*p))) for p in PAGES]

    reused = PageDewarper(DewarpOption(**BASE))
    reversed_ = [_signature(reused.process(_buf(*p)))
                 for p in reversed(PAGES)][::-1]

    assert in_order == fresh
    assert reversed_ == fresh


def _d(backend="lm"):
    return PageDewarper(DewarpOption(**{**BASE, "backend": backend}))


def test_seeds_are_flat_then_curled_toward_the_spine():
    p = np.arange(20, dtype=np.float32)
    p[6:8] = 0.0
    for side, curl in PageDewarper._CURL_SEEDS.items():
        flat, curled = _d()._curl_seeds(p, side)
        assert flat is p                                  # as built, first
        assert np.allclose(curled[6:8], curl)
        assert np.array_equal(np.delete(curled, [6, 7]),  # pose + keypoints
                              np.delete(p, [6, 7]))       # untouched
    assert np.array_equal(p[6:8], [0.0, 0.0])             # input not mutated


def test_unknown_binding_side_gets_the_flat_seed_only():
    p = np.zeros(20, dtype=np.float32)
    assert len(_d()._curl_seeds(p, None)) == 1


def test_lm_keeps_the_lowest_cost_start(monkeypatch):
    """Both seeds are solved and the cheaper one wins — the flat seed is not
    simply overwritten, as the single-start backends do."""
    from aglaia.processors import lm_solver
    real = lm_solver.minimize
    starts = []

    def spy(obj, x0, **kw):
        starts.append(np.asarray(x0)[6:8].copy())
        return real(obj, x0, **kw)

    monkeypatch.setattr(lm_solver, "minimize", spy)
    d = _d()
    d.spine_gammas = ()
    d.multistart_grid = False           # the seeds alone (grid: #275 below)
    ctx, early = d._build_dewarp_problem(_buf("left"))
    assert early is None
    assert np.array_equal(ctx.params[6:8], [0.0, 0.0])    # LM builds flat
    d._solve_lm(ctx)
    assert len(starts) == 2
    assert np.allclose(starts[0], [0.0, 0.0])
    assert np.allclose(starts[1], PageDewarper._CURL_SEEDS["right"])  # left page → gutter right


@pytest.mark.parametrize("side", ["left", "right"])
def test_single_start_backends_take_the_curled_seed(side):
    d = _d("powell")
    binding = {"left": "right", "right": "left"}[side]
    ctx, early = d._build_dewarp_problem(_buf(side))
    assert early is None
    assert np.allclose(ctx.params[6:8], PageDewarper._CURL_SEEDS[binding])


# ── #275: the candidate gallery's frozen-curl grid as extra starts ──────────
#
# The seeds leave some pages in a basin whose objective is 15-30x a point the
# sliders reach (D12, another page of the same book: 1.08e-2 → 3.7e-4 and
# 8.2e-3 → 4.6e-4, measured on the user's projects — private test). The
# fixture page has no such basin, so the logic is tested with a scripted
# solver, and the real solve only for "a good page is left alone".

def _scripted(frozen_costs, free_cost):
    """A stand-in for `_minimize`: frozen solves cost `frozen_costs[(α, β)]`
    (1.0 elsewhere), a free solve `free_cost`; x is returned as started."""
    calls = []

    def minimize(_obj, x0, freeze_curl=False, **_kw):
        x0 = np.asarray(x0, dtype=np.float64).copy()
        key = (round(float(x0[6]), 3), round(float(x0[7]), 3))
        calls.append((key, freeze_curl))
        fun = frozen_costs.get(key, 1.0) if freeze_curl else free_cost
        return SimpleNamespace(fun=fun, x=x0)
    return minimize, calls


def _grid_case(monkeypatch, frozen_costs, free_cost, dims_ok=True):
    d = _d()
    monkeypatch.setattr(d, "_grid_dims_ok", lambda ctx, p: dims_ok)
    p = np.zeros(20)
    ctx = SimpleNamespace(params=p)
    best = SimpleNamespace(fun=1e-2, x=p)
    minimize, calls = _scripted(frozen_costs, free_cost)
    fit, start = d._grid_start(ctx, best, "seed", lambda spine: None, minimize)
    return best, fit, start, calls


def test_grid_is_the_galleries_solved_frozen_then_the_cheapest_released(
        monkeypatch):
    from aglaia.processors.curl_tuner import CurlTuner
    best, fit, start, calls = _grid_case(
        monkeypatch, {(0.0, 0.1): 5e-4, (0.1, 0.0): 6e-4}, 4e-4)
    grid = [(a, b) for a in CurlTuner.CANDIDATE_SLOPES
            for b in CurlTuner.CANDIDATE_SLOPES]
    assert calls[:9] == [(ab, True) for ab in grid]
    assert calls[9:] == [((0.0, 0.1), False)]     # one release, the cheapest
    assert fit is not best and fit.fun == 4e-4
    assert tuple(start[6:8]) == (0.0, 0.1)        # the spine search starts here


def test_a_grid_fit_must_halve_the_objective(monkeypatch):
    """On a good page the objective is flat along the x-scale: a start from
    the grid ends at the same cost with another page width. A tie, or a
    small gain, keeps the seeds' fit."""
    best, fit, start, _ = _grid_case(monkeypatch, {(0.0, 0.1): 5e-3}, 6e-3)
    assert fit is best and start == "seed"


def test_a_grid_fit_that_changes_the_page_aspect_is_refused(monkeypatch):
    best, fit, start, _ = _grid_case(monkeypatch, {(0.0, 0.1): 5e-4}, 4e-4,
                                     dims_ok=False)
    assert fit is best and start == "seed"


def test_no_release_when_no_frozen_fit_beats_the_seeds(monkeypatch):
    best, fit, _, calls = _grid_case(monkeypatch, {}, 1e-9)
    assert len(calls) == 9 and all(frozen for _, frozen in calls)
    assert fit is best


@pytest.mark.parametrize("dims, ok", [
    ((1.0, 1.0), True),       # the rough page
    ((0.8, 0.85), True),      # smaller, same aspect
    ((1.0, 2.5), False),      # too tall
    ((1.4, 1.0), False),      # aspect 1.4 × the rough page's
    ((-1.0, 1.0), False)])
def test_grid_dims_gate(monkeypatch, dims, ok):
    from aglaia.processors import sheet_models
    d = _d()
    ctx, early = d._build_dewarp_problem(_buf("left"))
    assert early is None
    rw, rh = (float(v) for v in ctx.rough_dims)
    monkeypatch.setattr(sheet_models, "get_page_dims_model",
                        lambda *a, **k: np.array([dims[0] * rw, dims[1] * rh]))
    assert d._grid_dims_ok(ctx, ctx.params) is ok


def test_the_grid_leaves_a_good_page_alone():
    """The fixture page is solved well by the seeds: with the grid on, its
    output is bit-identical."""
    on = _signature(_d().process(_buf("left")))
    off = _signature(PageDewarper(DewarpOption(
        **{**BASE, "multistart_grid": False})).process(_buf("left")))
    assert _d().multistart_grid is True             # the default
    assert on == off


def test_the_grid_screens_only_a_poor_fit(monkeypatch):
    """Nine solves: spent on a fit that costs more than `_GRID_MIN_COST`
    noise variances a keypoint, not on one that explains its lines."""
    ran = []
    monkeypatch.setattr(PageDewarper, "_grid_start",
                        lambda self, ctx, best, seed, *a: ran.append(1) or (best, seed))
    _d().process(_buf("left"))
    assert not ran
    monkeypatch.setattr(PageDewarper, "_GRID_MIN_COST", 0.0)
    _d().process(_buf("left"))
    assert ran
