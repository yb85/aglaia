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
