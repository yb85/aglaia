"""The camera thread orients the small preview on every frame, and the
full-size frame only when a capture asks for it."""
import cv2
import numpy as np
import pytest

pytest.importorskip("PySide6")

from aglaia.gui.WebcamThread import WebcamThread  # noqa: E402


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    small = rng.integers(0, 255, (15, 20, 3), np.uint8)
    return cv2.resize(small, (1920, 1440), interpolation=cv2.INTER_CUBIC)


def _before(img, rotation, mirror, flip):
    img = np.rot90(img, -rotation // 90)
    img = img[:, ::-1] if mirror else img
    return img[::-1] if flip else img


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("mirror, flip", [
    (False, False), (True, False), (False, True), (True, True)])
def test_capture_and_preview_show_the_same_view(frame, rotation, mirror, flip):
    w = WebcamThread()
    w.rotation, w.mirror, w.flip = rotation, mirror, flip
    shown = []
    w._emit_preview = shown.append
    w._publish(frame)
    full = w.get_frame()
    assert np.array_equal(full, _before(frame, rotation, mirror, flip))
    assert max(shown[0].shape) == w.preview_max
    small = cv2.resize(full, shown[0].shape[1::-1], interpolation=cv2.INTER_AREA)
    assert np.abs(small.astype(int) - shown[0]).max() <= 2


def test_the_caller_owns_the_frame(frame):
    w = WebcamThread()
    assert w.get_frame() is None
    w._emit_preview = lambda _img: None
    w._publish(frame)
    w.get_frame()[:] = 0
    assert np.array_equal(w.get_frame(), frame)


def test_a_view_change_applies_from_the_next_frame(frame):
    """A capture shows what the preview showed."""
    w = WebcamThread()
    w._emit_preview = lambda _img: None
    w._publish(frame)
    w.rotate()
    assert w.get_frame().shape == frame.shape
    w._publish(frame)
    assert w.get_frame().shape == (1920, 1440, 3)
