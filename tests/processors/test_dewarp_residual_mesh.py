# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The residual straightening mesh (#276).

A smooth y-only field D(x, Y) fitted to what the sheet leaves bent, applied
only when it straightens lines it was not fitted to, stamped as
`replay_params["residual"]`. A stamp without the key — every stamp before
#276 and every page the gate refused — must replay exactly as before.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import cv2
import numpy as np
import pytest

from aglaia.ImageBuffer import ImageBuffer
from aglaia.processors import residual_mesh as rm
from aglaia.processors.PageDewarper import DewarpOption, PageDewarper
from aglaia.storage.debug_renderers import dewarp_grid_lattice

FIX = Path(__file__).parent / "fixtures"
BASE = {"baseline_source": "bottom", "cubic_cost": 0.0, "focal_length": 1.3,
        "backend": "lm", "principal_point": True}


def _lines(n_lines=16, per=30, bump=0.0, noise=0.0, seed=0):
    """Keypoints of `n_lines` straight lines on a 1 × 1.5 page, page-y
    offset by a corner bump (`bump` high at the bottom-right corner) plus
    per-line noise of no spatial structure."""
    rng = np.random.default_rng(seed)
    x = np.tile(np.linspace(0.1, 0.9, per), n_lines)
    Yi = np.linspace(0.1, 1.4, n_lines)
    sid = np.repeat(np.arange(n_lines), per)
    Y = Yi[sid]
    y = (Y + bump * np.exp(-((x - 0.9) ** 2 + (Y - 1.4) ** 2) / 0.15)
         + noise * rng.standard_normal(len(x)))
    return x, y, sid


# ── the field ────────────────────────────────────────────────────────────────
def test_the_mesh_recovers_a_smooth_bend():
    x, y, sid = _lines(bump=0.01)
    mesh = rm.fit_residual(x, y, sid)
    before = rm._dev_rms(y, sid)
    after = rm._dev_rms(mesh.rows(x, y), sid)
    assert after < 0.2 * before


def test_grid_and_points_agree_and_extrapolation_is_constant():
    x, y, sid = _lines(bump=0.01)
    mesh = rm.fit_residual(x, y, sid)
    xs, ys = np.linspace(-0.2, 1.2, 9), np.linspace(-0.3, 1.8, 11)
    gx, gy = np.meshgrid(xs, ys)
    assert np.allclose(mesh.grid(xs, ys), mesh(gx, gy).reshape(gx.shape))
    _x0, x1, _y0, y1 = mesh.box
    # Outside the lines' box the field holds its edge value.
    assert mesh(np.array([x1 + 0.5]), np.array([y1 + 0.5]))[0] == \
        pytest.approx(mesh(np.array([x1]), np.array([y1]))[0])


def test_the_stamp_round_trips_and_an_unknown_version_is_ignored():
    x, y, sid = _lines(bump=0.01)
    mesh = rm.fit_residual(x, y, sid)
    back = rm.ResidualMesh.from_dict(mesh.as_dict())
    xs, ys = np.linspace(0, 1, 7), np.linspace(0, 1.5, 9)
    assert np.array_equal(back.grid(xs, ys), mesh.grid(xs, ys))
    assert rm.ResidualMesh.from_dict(None) is None
    assert rm.ResidualMesh.from_dict({**mesh.as_dict(), "version": 99}) is None


# ── the gate ─────────────────────────────────────────────────────────────────
def test_the_gate_passes_a_bend_and_refuses_noise():
    before, after = rm.gate(*_lines(bump=0.01, noise=2e-4))
    assert after < 0.5 * before
    # No spatial structure: what the mesh learns on one half does not carry
    # to the other (the multi-column index case).
    before, after = rm.gate(*_lines(noise=2e-3))
    assert after > 0.9 * before


def test_the_gate_needs_lines():
    assert rm.gate(*_lines(n_lines=5, bump=0.01), min_spans=8) is None


# ── replay ───────────────────────────────────────────────────────────────────
def _stamp(**over):
    params = np.zeros(20, dtype=np.float64)
    params[0:3] = [0.02, -0.03, 0.01]
    params[3:6] = [-0.6, -0.45, 1.9]
    params[6], params[7] = 0.25, -0.10
    params[8], params[9] = 0.08, -0.05
    rp = {"params": params.tolist(), "page_dims": [1.30, 2.05],
          "src_shape": [2400, 1600], "pad_px": 60, "focal_length": 1.3,
          "decimate": 4, "zoom": 1.0, "camera_np": 10,
          "sheet_model": "cylindrical",
          "spine": {"gamma": 0.10, "s_x": 0.16, "x0": 1.07},
          "slope_emphasis": 1.0}
    rp.update(over)
    return rp


def _mesh_stamp(scale=1.0):
    x = np.tile(np.linspace(0.1, 1.2, 20), 12)
    Y = np.repeat(np.linspace(0.1, 1.9, 12), 20)
    d = scale * 0.01 * np.exp(-((x - 1.2) ** 2 + (Y - 1.9) ** 2) / 0.2)
    return rm.ResidualMesh.fit(x, Y, d, box=(0.1, 1.2, 0.1, 1.9)).as_dict()


def _map(rp):
    return PageDewarper._replay_sample_map((2280, 1480), rp)


def test_a_stamp_without_a_mesh_replays_as_before():
    """Pre-#276 stamps carry no key; an explicit None is the same thing."""
    a, b = _map(_stamp()), _map(_stamp(residual=None))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_a_stamped_mesh_moves_the_map_vertically():
    a, b = _map(_stamp()), _map(_stamp(residual=_mesh_stamp()))
    assert a[0].shape == b[0].shape          # the output size is the sheet's
    assert np.abs(b[1] - a[1]).max() > 5.0   # rows move…
    # …and only where the bend is: the opposite corner stays put.
    assert np.abs(b[1] - a[1])[:50, :50].max() < 0.5


def test_the_overlay_grid_follows_the_mesh():
    """`dewarp_grid_lattice` must mirror `_sample_grid` term for term."""
    rp = _stamp(residual=_mesh_stamp())
    lat = dewarp_grid_lattice(rp, 18, 28)
    plain = dewarp_grid_lattice(_stamp(), 18, 28)
    im_x, im_y, pad = _map(rp)
    corner = np.array([im_x[-1, -1], im_y[-1, -1]]) - pad
    assert np.abs(lat[-1, -1] - corner).max() < 6.0
    assert np.abs(lat - plain).max() > 5.0


# ── the processor ────────────────────────────────────────────────────────────
def _buf(lift_px=0.0):
    """The fixture page, its bottom-outer corner optionally lifted: rows
    there pushed up by a smooth bump the sheet model cannot represent."""
    with open(FIX / "dewarp_input_0.pkl", "rb") as f:
        m = pickle.load(f)
    img = cv2.imdecode(np.frombuffer(m["buf_png"], np.uint8),
                       cv2.IMREAD_UNCHANGED)
    if lift_px:
        h, w = img.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r2 = ((xx - w) / (0.45 * w)) ** 2 + ((yy - h) / (0.45 * h)) ** 2
        my = yy + np.float32(lift_px) * np.exp(-r2).astype(np.float32)
        img = cv2.remap(img, xx, my, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
    b = ImageBuffer(img.copy(), m["type"], dpi=m["dpi"], filestem=m["filestem"])
    b.branch_label = m["branch_label"]
    b.meta = dict(m["meta"])
    b.meta["page_side"] = "left"
    return b


@pytest.fixture(scope="module")
def lifted():
    on = PageDewarper(DewarpOption(**BASE)).process(_buf(lift_px=40.0))
    off = PageDewarper(DewarpOption(**BASE, residual_mesh=False)).process(
        _buf(lift_px=40.0))
    return on, off


def test_a_lifted_corner_gets_the_mesh(lifted):
    on, off = lifted
    rec = on.meta["dewarp_residual"]
    assert rec["applied"] is True
    before, after = rec["heldout_mm"]
    assert after < 0.75 * before
    assert "residual" in on.meta["replay_params"]
    # Off, or refused: the stamp is exactly the pre-#276 one.
    assert "residual" not in off.meta["replay_params"]
    assert "dewarp_residual" not in off.meta
    rp_on = dict(on.meta["replay_params"])
    rp_on.pop("residual")
    assert rp_on == off.meta["replay_params"]


def test_replay_rebuilds_the_meshed_output(lifted):
    on, _off = lifted
    rp = on.meta["replay_params"]
    src_h, src_w = rp["src_shape"]
    pad = rp["pad_px"]
    im_x, _im_y, pad = PageDewarper._replay_sample_map(
        (src_h - 2 * pad, src_w - 2 * pad), rp)
    assert im_x.shape == on.buffer.shape[:2]


def test_a_manual_curl_is_left_alone():
    b = _buf(lift_px=40.0)
    b.meta["manual_overrides"] = {"curl": {"alpha": 0.0, "beta": 0.1,
                                           "gamma": 0.0}}
    out = PageDewarper(DewarpOption(**BASE)).process(b)
    assert "residual" not in out.meta["replay_params"]
