"""Small geometric fixes of issue #259.

- the cubic on u = x / W (`cubic_normalised`), stamped as `cubic_w`;
- a soft (tanh) bound on the cubic's slopes (`soft_clip`), stamped;
- the real principal point in the keystone's Zhang–He solve.

Stamps without the new keys must replay exactly the pre-#259 surface.
"""
import math

import numpy as np
import pytest

from aglaia.processors import lm_solver, sheet_models
from aglaia.processors.geometry import zhang_he_aspect_and_focal
from aglaia.processors.PageDewarper import DewarpOption, PageDewarper
from tests.processors.test_dewarp_lm_backend import BASE, _buf


def _lm(**kw):
    return PageDewarper(DewarpOption(**{**BASE, "backend": "lm", **kw}))


# ── defaults and stamps ────────────────────────────────────────────────────

def test_the_defaults():
    d = _lm()
    assert d.cubic_normalised is False
    # soft_clip: on by default (no harness or page change, see docs)
    assert d.soft_clip is True


def test_the_stamp_records_the_sheet_shape():
    rp = _lm(cubic_normalised=True).process(_buf("left")).meta["replay_params"]
    assert rp["cubic_w"] == pytest.approx(rp["model_dims"][0])
    assert rp["soft_clip"] is True
    rp = _lm(soft_clip=False).process(_buf("left")).meta["replay_params"]
    assert rp["cubic_w"] is None and rp["soft_clip"] is False


def _stamp():
    return _lm(soft_clip=False).process(_buf("left")).meta["replay_params"]


def test_a_stamp_without_the_new_keys_replays_the_old_surface():
    """Pre-#259 stamps carry neither key: their map must equal the one built
    with the keys explicitly off — the raw-x cubic under the hard clip."""
    rp = _stamp()
    old = {k: v for k, v in rp.items() if k not in ("cubic_w", "soft_clip")}
    hw = rp["src_shape"]
    ax, ay, _ = PageDewarper._replay_sample_map(hw, old)
    bx, by, _ = PageDewarper._replay_sample_map(hw, rp)
    np.testing.assert_array_equal(ax, bx)
    np.testing.assert_array_equal(ay, by)


def test_the_new_keys_change_the_replayed_surface():
    rp = _stamp()
    rp["params"] = list(rp["params"])
    rp["params"][6], rp["params"][7] = 0.3, -0.2
    hw = rp["src_shape"]
    base, _, _ = PageDewarper._replay_sample_map(hw, rp)
    cw, _, _ = PageDewarper._replay_sample_map(
        hw, {**rp, "cubic_w": rp["model_dims"][0]})
    assert not np.array_equal(base, cw)
    rp["params"][6] = 0.8        # past the bound: the two clips differ
    hard, _, _ = PageDewarper._replay_sample_map(hw, rp)
    soft, _, _ = PageDewarper._replay_sample_map(hw, {**rp, "soft_clip": True})
    assert not np.array_equal(hard, soft)


# ── the normalised cubic ───────────────────────────────────────────────────

def test_the_normalised_cubic_has_its_roots_at_the_page_edges():
    w = 1.3
    x = np.array([0.0, w])
    z = sheet_models.cylindrical_z(x, 0.2, -0.1, cubic_w=w)
    np.testing.assert_allclose(z, 0.0, atol=1e-12)
    zp = sheet_models.cylindrical_dz(x, 0.2, -0.1, cubic_w=w)
    np.testing.assert_allclose(zp, [0.2, -0.1], atol=1e-12)
    # the raw cubic's second root is x = 1, inside the page
    assert sheet_models.cylindrical_z(np.array([1.0]), 0.2, -0.1)[0] == pytest.approx(0.0)


@pytest.mark.parametrize("soft", [False, True])
def test_the_lm_recovers_an_exact_page_on_the_new_shape(soft):
    """Keypoints generated from a known sheet: the LM must go back to zero
    cost from a perturbed curl (a wrong Jacobian stalls)."""
    d = _lm()
    ctx, _ = d._build_dewarp_problem(_buf("left"))
    w = float(ctx.model_dims[0])
    kw = {"focal": ctx.focal, "n_cam": ctx.n_cam, "cubic_w": w, "soft_clip": soft}
    p = np.asarray(ctx.params, dtype=np.float64).copy()
    p[6], p[7] = 0.25, -0.15
    obj = lm_solver.Objective(ctx.span_counts, ctx.dstpoints, **kw)
    ex, ey, _ = obj.residuals(p)
    dst = ctx.dstpoints.reshape(-1, 2).astype(np.float64) + np.stack([ex, ey], 1)
    exact = lm_solver.Objective(ctx.span_counts, dst, **kw)
    q0 = p.copy()
    q0[6], q0[7] = 0.1, 0.0
    fit = lm_solver.minimize(exact, q0, max_iterations=200, cost_tolerance=1e-15)
    assert fit.fun < 1e-12
    eff = sheet_models.curl_slopes(fit.x[6], fit.x[7], soft)
    assert eff == pytest.approx(sheet_models.curl_slopes(0.25, -0.15, soft), abs=1e-4)


def test_the_soft_clip_keeps_a_gradient_past_the_bound():
    assert sheet_models.curl_slopes(0.8, -0.8) == (0.5, -0.5)
    a, b = sheet_models.curl_slopes(0.8, -0.8, soft_clip=True)
    assert 0.45 < a < 0.5 and -0.5 < b < -0.45
    a2, _ = sheet_models.curl_slopes(0.9, 0.0, soft_clip=True)
    assert a2 > a                  # still moves: the solver is not frozen
    assert sheet_models.curl_slopes(0.01, 0.0, soft_clip=True)[0] == pytest.approx(0.01, rel=1e-3)


def test_a_manual_curl_keeps_the_cubic_it_was_set_on():
    d = _lm(cubic_normalised=True)
    buf = _buf("left")
    buf.meta["manual"] = ["curl"]
    buf.meta["manual_overrides"] = {"curl": {"alpha": 0.1, "beta": 0.0}}
    ctx, _ = d._build_dewarp_problem(buf)
    if ctx.manual_curl is None:
        pytest.skip("manual curl not wired through this fixture")
    assert ctx.cubic_w is None
    buf = _buf("left")
    buf.meta["manual"] = ["curl"]
    buf.meta["manual_overrides"] = {"curl": {"alpha": 0.1, "beta": 0.0,
                                             "cubic_w": 1.2}}
    ctx, _ = d._build_dewarp_problem(buf)
    assert ctx.cubic_w == pytest.approx(float(ctx.model_dims[0]))


# ── Zhang–He principal point ───────────────────────────────────────────────

def _project(K, R, t, pts):
    cam = (R @ pts.T).T + t
    uv = (K @ cam.T).T
    return uv[:, :2] / uv[:, 2:3]


def test_zhang_he_recovers_the_aspect_with_the_real_principal_point():
    """A 0.7-aspect rectangle seen off-axis by a camera whose optical axis
    is far from the crop's centre (a page cut from a spread)."""
    f, W, H = 2800.0, 3840, 2160
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    ax, ay = math.radians(9), math.radians(-7)
    Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)],
                   [0, math.sin(ax), math.cos(ax)]])
    Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0],
                   [-math.sin(ay), 0, math.cos(ay)]])
    rect = np.array([[0, 0, 0], [0.7, 0, 0], [0.7, 1, 0], [0, 1, 0]], float)
    quad = _project(K, Rx @ Ry, np.array([0.25, -0.5, 3.0]), rect)
    # crop around the page, as PageDetector does
    x0, y0 = quad.min(0) - 40
    crop = quad - [x0, y0]
    cw, ch = (quad.max(0) + 40 - [x0, y0]).astype(int)
    pp = (W / 2 - x0, H / 2 - y0)
    a_real, f_real = zhang_he_aspect_and_focal(crop, (cw, ch), principal_point=pp)
    a_crop, _ = zhang_he_aspect_and_focal(crop, (cw, ch))
    assert a_real == pytest.approx(0.7, rel=1e-6)
    assert f_real == pytest.approx(f, rel=1e-6)
    assert a_crop is None or abs(a_crop - 0.7) > 1e-3


def test_zhang_he_defaults_to_the_image_centre():
    q = np.array([[100, 120], [900, 100], [950, 1300], [60, 1280]], float)
    a, fl = zhang_he_aspect_and_focal(q, (1000, 1400))
    b, fb = zhang_he_aspect_and_focal(q, (1000, 1400), principal_point=(500, 700))
    assert (a, fl) == (b, fb)
