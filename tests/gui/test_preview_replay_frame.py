"""The pipeline editor's preview ends on the page's FINAL output (#326): the
same replay engine as a real run, on the trail the preview just computed."""
import copy

import cv2
import numpy as np
import pytest

pytest.importorskip("PySide6")

from aglaia.gui.PipelinePreviewPanel import _PreviewWorker  # noqa: E402
from tests.dewarp_page import harness  # noqa: E402


def _render(**view):
    gh = harness()
    return gh.render(gh.Scene(
        "preview", lift_mm=14, binding="left", page_w=100.0, page_h=150.0,
        font_pt=10.0, offset_mm=(50.0, 0.0), **view))


@pytest.fixture(scope="module")
def page():
    """The joint fit refuses this one and hands it to the pair."""
    return _render(pitch_deg=4, yaw_deg=2, dpi=150.0)


@pytest.fixture(scope="module")
def tilted_page():
    """The joint fit accepts this one."""
    return _render(pitch_deg=10, yaw_deg=5, dpi=200.0)


def _doc(pipeline):
    """A shipped pipeline from the binarizer on (no layout model needed)."""
    steps = copy.deepcopy(harness().pipeline_steps(pipeline))
    first = next(i for i, s in enumerate(steps) if s["processor"] == "Binarizer")
    return {"pipeline": steps[first:]}


def _preview(page, doc):
    w = _PreviewWorker(page.image, page.dpi, doc)
    return w, w._run()


@pytest.mark.parametrize("pipeline, which, mode, kinds", [
    ("book_curved_joint", "tilted_page", "joint", ["rotate", "dewarp"]),
    ("book_curved_joint", "page", "pair", ["rotate", "rectify"]),
    ("book_curved_x2", "page", None, ["rotate", "perspective", "dewarp"]),
])
def test_the_last_frame_is_the_final_output(request, monkeypatch, pipeline,
                                            which, mode, kinds):
    from aglaia.workers import Replay
    seen = []
    real = Replay.replay_trail

    def spy(nodes, *a, **k):
        image, summary = real(nodes, *a, **k)
        seen.append((nodes, summary))
        return image, summary
    monkeypatch.setattr(Replay, "replay_trail", spy)
    doc = _doc(pipeline)
    w, frames = _preview(request.getfixturevalue(which), doc)
    assert w.replay_error == ""
    n = len(doc["pipeline"])
    key = f"{n + 1:02d}_replay ★"
    assert key in frames and sorted(frames)[-1] == key
    (nodes, summary), = seen
    applied = [a["kind"] for a in summary["replay_applied"]]
    assert [k for k in applied if k not in ("margin", "binarize")] == kinds
    assert applied.count("binarize") == 1
    assert next((x["meta"]["rectify_mode"] for x in nodes
                 if "rectify_mode" in x["meta"]), None) == mode
    # The last step's text, found again in the final output. Not the same
    # pixels (one interpolation instead of one per step), nor the same outer
    # size: the margin is measured again, and this scene has no page crop.
    last = next(v for k, v in frames.items() if k.startswith(f"{n:02d}_"))
    h, w_ = last.shape[:2]
    text = last[h // 6:h * 3 // 4, w_ // 6:w_ * 5 // 6]
    blur = [cv2.GaussianBlur(x, (0, 0), 1.5) for x in (frames[key], text)]
    assert cv2.matchTemplate(*blur, cv2.TM_CCOEFF_NORMED).max() > 0.9


def test_no_replay_frame_when_there_is_nothing_to_replay(page):
    """A flat pipeline is not a failure; `replay: false` asks for none."""
    off = dict(_doc("book_curved_joint"), replay=False)
    for doc in ({"pipeline": [{"processor": "StampRemover"}]}, off):
        w, frames = _preview(page, doc)
        assert len(frames) == 1 + len(doc["pipeline"])
        assert w.replay_error == "" and not any("replay" in k for k in frames)


def test_a_failed_replay_is_reported_and_keeps_the_other_frames(
        page, monkeypatch):
    from aglaia.workers import Replay

    def broken(*_a, **_k):
        raise RuntimeError("boom")
    monkeypatch.setattr(Replay, "replay_trail", broken)
    w, frames = _preview(page, _doc("book_curved_joint"))
    assert "boom" in w.replay_error
    assert any(k.startswith("01_") for k in frames)
    assert not any("replay" in k for k in frames)


def test_the_steps_see_rgb_and_the_canvas_gets_bgr(monkeypatch):
    """The chain works in RGB; the preview's source is OpenCV's BGR."""
    from aglaia.processors.SkewFinder import SkewFinder
    seen = []
    real = SkewFinder.process
    monkeypatch.setattr(SkewFinder, "process", lambda self, b: (
        seen.append(tuple(b.buffer[60, 45])), real(self, b))[1])
    red_bgr = np.full((120, 90, 3), (40, 30, 200), np.uint8)
    w = _PreviewWorker(red_bgr, 300.0, {"pipeline": [
        {"processor": "SkewFinder"}]})
    frames = w._run()
    assert seen == [(200, 30, 40)]
    assert all(tuple(f[60, 45]) == (40, 30, 200) for f in frames.values())
