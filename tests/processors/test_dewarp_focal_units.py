"""The dewarp's focal length and the calibration (issue #255).

`focal_length` is in pix2norm units of the padded analysis crop (2 / max(h, w)).
A calibrated focal of the capture frame must be converted with the CROP's size
and the resampling since the frame — not with the frame size, which made it
≈ 2.7× too short. The converted focal is opt-in (`focal_from_calibration`),
because the dewarp runs after the keystone homography, where the tuned 1.3
measured better; by default a calibration no longer changes the fit.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from aglaia.processors.PageDewarper import DewarpOption, PageDewarper
from tests.processors.test_dewarp_lm_backend import BASE, _buf

#: A 4K webcam: f ≈ 2900 px at 3840×2160.
K = np.array([[2900.0, 0, 1920], [0, 2900.0, 1080], [0, 0, 1]])
RES = (2160, 3840)


def _lm(**kw):
    return PageDewarper(DewarpOption(**{**BASE, "backend": "lm", **kw}))


def test_crop_focal_is_the_frame_focal_at_the_crop_scale():
    # A frame at 200 dpi, a crop analysed at 150 dpi whose padded longer side
    # is 1300 px: the focal is 2900 · 150/200 = 2175 crop px, i.e.
    # 2 · 2175 / 1300 in pix2norm units.
    f = PageDewarper.crop_focal(2900.0, 200.0, 150.0, (1300, 800))
    assert f == pytest.approx(2 * 2175 / 1300)
    # Same physical crop at another analysis DPI: same focal.
    assert PageDewarper.crop_focal(2900.0, 200.0, 300.0, (2600, 1600)) == pytest.approx(f)
    # The pre-#255 conversion, 2 · f / max(frame), was ≈ 2.2× shorter here.
    assert f / (2 * 2900 / 3840) > 2.0


def test_inject_passes_the_capture_dpi_only_when_it_is_a_number():
    args = SimpleNamespace(options={"calibration": {"camera_matrix": K,
                                                    "camera_matrix_resolution": RES},
                                    "general": {"input_dpi": 200.0}})
    assert PageDewarper.inject_step_options({}, args)["camera_dpi"] == 200.0
    args.options["general"]["input_dpi"] = "auto"
    assert PageDewarper.inject_step_options({}, args)["camera_dpi"] is None
    args.options.pop("general")
    assert PageDewarper.inject_step_options({}, args)["camera_dpi"] is None


def test_a_calibration_does_not_change_the_default_fit():
    plain = _lm().process(_buf("left"))
    calib = _lm(camera_matrix=K, camera_matrix_resolution=RES,
                camera_dpi=200.0).process(_buf("left"))
    assert calib.meta["replay_params"]["focal_length"] == 1.3
    assert calib.meta["replay_params"]["params"] == plain.meta["replay_params"]["params"]


def test_focal_from_calibration_uses_the_crop_units_and_stamps_them():
    d = _lm(camera_matrix=K, camera_matrix_resolution=RES, camera_dpi=200.0,
            focal_from_calibration=True)
    buf = _buf("left")
    dpi = buf.dpi
    ctx, early = d._build_dewarp_problem(buf)
    assert early is None
    analysis_dpi = dpi * ctx.small.shape[1] / ctx.img.shape[1]
    want = PageDewarper.crop_focal(2900.0, 200.0, analysis_dpi, ctx.small.shape[:2])
    assert ctx.focal == pytest.approx(want)
    out = _lm(camera_matrix=K, camera_matrix_resolution=RES, camera_dpi=200.0,
              focal_from_calibration=True).process(_buf("left"))
    rp = out.meta["replay_params"]
    assert rp["focal_length"] == pytest.approx(want)
    # Replay rebuilds the map from the stamped focal, so the stamp is enough.
    pad = rp["pad_px"]
    in_hw = (rp["src_shape"][0] - 2 * pad, rp["src_shape"][1] - 2 * pad)
    im_x, _im_y, _pad = PageDewarper._replay_sample_map(in_hw, rp)
    assert np.isfinite(im_x).all()


def test_without_a_capture_dpi_the_calibration_is_ignored():
    out = _lm(camera_matrix=K, camera_matrix_resolution=RES,
              focal_from_calibration=True).process(_buf("left"))
    assert out.meta["replay_params"]["focal_length"] == 1.3
