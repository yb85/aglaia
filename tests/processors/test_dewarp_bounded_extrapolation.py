# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Bounded extrapolation of the dewarp sheet outside the text-line support (#252).

The cubic is fitted on the span keypoints only, but the remap samples it over
the whole crop. Outside the spans' page-x range it used to extrapolate freely:
a side column of short lines (dates — dropped by the span-width filter) was
squeezed. The remap now uses the profile only over the support and continues
it along its tangent beyond, which must be C0 + C1 at the boundary (no seam)
and must leave pre-#252 stamps (no `x_support` key) bit-identical on replay.
"""
import numpy as np
import pytest

from aglaia.processors.lm_solver import SpineCurl
from aglaia.processors.PageDewarper import PageDewarper
from aglaia.processors.sheet_models import arclength_x, cylindrical_dz, cylindrical_z

ALPHA, BETA = 0.36, 0.07                    # D08's fitted curl
SUPPORT = (0.46, 1.11)                      # D08's span x-range
SPINE = SpineCurl(gamma=-0.05, s_x=0.18, x0=1.25)


@pytest.mark.parametrize("spine", [None, SPINE])
def test_inside_the_support_the_sheet_is_the_fitted_one(spine):
    x = np.linspace(*SUPPORT, 101)
    assert np.array_equal(cylindrical_z(x, ALPHA, BETA, spine, SUPPORT),
                          cylindrical_z(x, ALPHA, BETA, spine))


@pytest.mark.parametrize("spine", [None, SPINE])
@pytest.mark.parametrize("edge", SUPPORT)
def test_continuation_is_c0_and_c1_at_the_boundary(spine, edge):
    """A jump in z or z′ at the support end would be a visible seam."""
    def z(x):
        return float(cylindrical_z(x, ALPHA, BETA, spine, SUPPORT))
    h = 1e-6
    # C0: no jump — the two sides differ by the slope's own 2h step only.
    assert z(edge + h) - z(edge - h) == pytest.approx(
        2 * h * float(cylindrical_dz(edge, ALPHA, BETA, spine)), abs=1e-10)
    left = (z(edge - h) - z(edge - 2 * h)) / h
    right = (z(edge + 2 * h) - z(edge + h)) / h
    assert left == pytest.approx(right, abs=1e-4)
    assert right == pytest.approx(
        float(cylindrical_dz(edge, ALPHA, BETA, spine)), abs=1e-4)


def test_outside_the_support_the_sheet_is_a_plane():
    x = np.linspace(0.0, SUPPORT[0], 50)
    z = cylindrical_z(x, ALPHA, BETA, None, SUPPORT)
    assert np.allclose(np.diff(z, 2), 0.0, atol=1e-12)
    # …whereas the free cubic keeps curling there.
    assert np.abs(np.diff(cylindrical_z(x, ALPHA, BETA), 2)).max() > 1e-5


def test_arclength_slope_is_held_outside_the_support():
    xs, s = arclength_x(np.r_[np.zeros(6), ALPHA, BETA], 1.3,
                        x_support=SUPPORT)
    ds = np.diff(s)[xs[1:] < SUPPORT[0] - 1e-3]
    assert np.allclose(ds, ds[0], rtol=1e-9)
    _xs0, s0 = arclength_x(np.r_[np.zeros(6), ALPHA, BETA], 1.3)
    inside = (xs >= SUPPORT[0]) & (xs <= SUPPORT[1])
    # Same metric inside: arc length differs by a constant offset only.
    d = (s - s0)[inside]
    assert np.allclose(d, d[0], atol=1e-6)


def _stamp(**extra):
    params = np.zeros(20)
    params[0:3] = [0.02, -0.03, 0.01]
    params[3:6] = [-0.6, -0.95, 1.9]
    params[6], params[7] = ALPHA, BETA
    return {"params": params.tolist(), "page_dims": [1.3, 1.9],
            "src_shape": [2400, 1600], "pad_px": 20, "zoom": 1.0,
            "decimate": 4, "sheet_model": "cylindrical", "focal_length": 1.3,
            "camera_np": 8, "spine": None, "slope_emphasis": 1.0, **extra}


def test_old_stamps_replay_bit_identical():
    """No `x_support` key → the unbounded cubic, and a support wider than the
    page is a no-op down to the last bit: inside the support nothing moved."""
    old = PageDewarper._replay_sample_map((2360, 1560), _stamp())
    none = PageDewarper._replay_sample_map((2360, 1560), _stamp(x_support=None))
    wide = PageDewarper._replay_sample_map((2360, 1560),
                                           _stamp(x_support=[-1e3, 1e3]))
    for a, b, c in zip(old[:2], none[:2], wide[:2]):
        assert np.array_equal(a, b) and np.array_equal(a, c)


def test_replay_applies_the_bounded_surface_in_the_side_column():
    """Left of the support the bounded sheet is a plane: its source-x step per
    output column only drifts one way (perspective). The free cubic curls
    there, so the step rises then falls — the squeeze of D08's date column."""
    def monotone_steps(rp):
        im_x, _im_y, _pad, _sx, _sy = PageDewarper._replay_sample_map(
            (2360, 1560), rp, coarse=True)
        row = im_x[im_x.shape[0] // 2].astype(np.float64)
        dd = np.diff(np.diff(row[: int(0.3 * row.size)]))
        return bool(np.all(dd >= -1e-3) or np.all(dd <= 1e-3))
    assert not monotone_steps(_stamp())
    assert monotone_steps(_stamp(x_support=list(SUPPORT)))


def _fixture_page():
    import pickle
    from pathlib import Path

    import cv2

    from aglaia.ImageBuffer import ImageBuffer
    with open(Path(__file__).parent / "fixtures" / "dewarp_input_0.pkl",
              "rb") as f:
        m = pickle.load(f)
    img = cv2.imdecode(np.frombuffer(m["buf_png"], np.uint8),
                       cv2.IMREAD_UNCHANGED)
    b = ImageBuffer(img.copy(), m["type"], dpi=m["dpi"], filestem=m["filestem"])
    b.branch_label = m["branch_label"]
    b.meta = {**m["meta"], "page_side": "left"}
    return b


def test_live_dewarp_stamps_the_span_support_and_the_option_turns_it_off():
    """The live remap stamps the spans' fitted x-range, so replay rebuilds the
    bounded surface; off → None, the pre-#252 unbounded remap."""
    from aglaia.processors.PageDewarper import DewarpOption

    def run(**kw):
        opt = DewarpOption(baseline_source="bottom", cubic_cost=0.0,
                           focal_length=1.3, backend="lm", **kw)
        return PageDewarper(opt).process(_fixture_page()).meta["replay_params"]
    rp = run()
    lo, hi = rp["x_support"]
    assert 0.0 <= lo < hi <= 1.05 * rp["page_dims"][0]
    assert run(bound_extrapolation=False)["x_support"] is None
