"""The joint camera + page-surface step, PageRectifier (issue #257).

The solver part: a free focal (ln f) and a principal point held where the
caller put it. The step: on a justified page the joint fit runs and beats
the shipped trap → dewarp pair against ground truth; a page it cannot carry
(no justified margin) gets exactly the pair, unflagged; an implausible joint
fit gets the pair AND a review reason; a manual quad goes to the pair; and a
pair stamp replays as the two steps would.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from aglaia.ImageBuffer import ImageBuffer, ImageType
from aglaia.processors import lm_solver
from aglaia.Status import Status

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "geometry_harness.py"
_spec = importlib.util.spec_from_file_location("geometry_harness", _PATH)
gh = sys.modules.get("geometry_harness")
if gh is None:
    gh = importlib.util.module_from_spec(_spec)
    sys.modules["geometry_harness"] = gh
    _spec.loader.exec_module(gh)


# ── the solver: free focal, held principal point ─────────────────────────

def _synthetic_problem(f=3.5, pp=(0.3, 0.05)):
    """Keypoints of a curled sheet seen by a pinhole with focal `f` and
    principal point `pp`, plus margin anchors at x = 0.1 and 1.1."""
    rvec = np.array([0.15, -0.06, 0.01])
    tvec = np.array([-0.6, -0.8, 3.0])
    alpha, beta = 0.12, -0.05
    R = lm_solver._rodrigues(rvec)

    def proj(x, y):
        z = ((alpha + beta) * x - 2 * alpha - beta) * x * x + alpha * x
        P = np.stack([x, y, z], -1) @ R.T + tvec
        return f * P[:, :2] / P[:, 2:3] + np.asarray(pp)

    ys = np.linspace(0.1, 1.5, 20)
    xs = np.linspace(0.1, 1.1, 30)
    dst = [proj(np.zeros(1), np.zeros(1))]
    for y in ys:
        dst.append(proj(xs, np.full_like(xs, y)))
    dst = np.vstack(dst)
    ends = np.vstack([proj(np.array([0.1, 1.1]), np.array([y, y])) for y in ys])
    anchors = lm_solver.MarginAnchors(
        span=np.repeat(np.arange(20), 2), margin=np.tile([0, 1], 20),
        dst=ends, n_margin=2, weight=64.0)
    truth = np.concatenate([rvec, tvec, [alpha, beta], pp])
    return dst, anchors, truth, ys, xs


def test_a_free_focal_is_recovered_and_a_known_principal_point_held():
    f = 3.5
    dst, anchors, truth, ys, xs = _synthetic_problem(f=f)
    f0 = 0.8 * f
    obj = lm_solver.Objective(
        [30] * 20, dst, focal=f0, n_cam=10, anchors=anchors, fixed_pp=True,
        focal_free=lm_solver.FocalFree(f0, 1e-9))
    start = truth.copy()
    start[0:3] += (0.03, -0.02, 0.0)
    start[6:8] = 0.0
    x0 = np.concatenate([start, [0.1, 1.1], [np.log(f0)], ys,
                         np.tile(xs, 20)])
    fit = lm_solver.minimize(obj, x0, max_iterations=200)
    assert obj.focal_of(fit.x) == pytest.approx(f, rel=0.02)
    # held exactly where the caller put it
    assert np.array_equal(fit.x[8:10], truth[8:10])
    assert fit.x[6] == pytest.approx(truth[6], abs=0.02)


def test_the_focal_prior_pulls_toward_f0():
    """With no information about f in the data (prior only), it stays put."""
    dst, anchors, truth, ys, xs = _synthetic_problem()
    obj = lm_solver.Objective(
        [30] * 20, dst, focal=3.0, n_cam=10, anchors=anchors, fixed_pp=True,
        focal_free=lm_solver.FocalFree(3.0, 1e6))
    x0 = np.concatenate([truth, [0.1, 1.1], [np.log(3.0)], ys, np.tile(xs, 20)])
    fit = lm_solver.minimize(obj, x0, max_iterations=50)
    assert obj.focal_of(fit.x) == pytest.approx(3.0, rel=1e-3)


# ── letter sizes as evidence (#321) ──────────────────────────────────────

def _glyphs(truth, f, xs, ys):
    """Letter sizes a camera + sheet predicts on a grid of page points, with
    an arbitrary constant for the lower half: a block of smaller type."""
    X, Y = (a.ravel() for a in np.meshgrid(np.linspace(xs[0], xs[-1], 7),
                                           np.linspace(ys[0], ys[-1], 6)))
    k = len(X)
    low = Y > np.median(Y)
    same = (low[:, None] == low[None]).astype(float)
    np.fill_diagonal(same, 0.0)
    val, vec = np.linalg.eigh(np.diag(same.sum(1)) - same)   # pairs of one block
    root = 1e2 * np.sqrt(np.maximum(val, 0))[:, None] * vec.T
    R = lm_solver._rodrigues(truth[0:3])
    a, b = truth[6:8]
    z = ((a + b) * X - 2 * a - b) * X * X + a * X
    P = np.stack([X, Y, z], -1) @ R.T + truth[3:6]
    pts = f * P[:, :2] / P[:, 2:3] + truth[8:10]
    blank = lm_solver.GlyphScale(pts, np.zeros(k), np.zeros(k), np.eye(k), np.eye(k))
    obj = lm_solver.Objective([1], np.zeros((2, 2)), focal=f, n_cam=10,
                              fixed_pp=True, glyphs=blank)
    sizes = obj.glyph_residuals(np.r_[truth, 0.0, 0.0])
    step = -0.2 * low
    return lm_solver.GlyphScale(pts, sizes[:k] + step, sizes[k:] + step, root, root)


def test_letter_sizes_give_the_pitch_without_margins():
    """Under keypoint noise (~0.7 analysis px) the lines leave the pitch
    loose; letter sizes pin it, through a font-size step."""
    f = 3.5
    dst, _anchors, truth, ys, xs = _synthetic_problem(f=f)
    dst[1:] += np.random.default_rng(3).normal(0, 1.5e-3, dst[1:].shape)
    start = truth.copy()
    start[0:2] = 0.0
    x0 = np.concatenate([start, ys, np.tile(xs, 20)])

    def solve(glyphs):
        obj = lm_solver.Objective([30] * 20, dst, focal=f, n_cam=10,
                                  fixed_pp=True, glyphs=glyphs)
        return lm_solver.minimize(obj, x0, max_iterations=300).x

    err = np.abs(solve(_glyphs(truth, f, xs, ys))[0] - truth[0])
    alone = np.abs(solve(None)[0] - truth[0])
    print(f"pitch error, rad: {err:.4f} with letters, {alone:.4f} without")
    assert err < 0.01
    assert err < 0.5 * alone


def test_glyph_jacobian_matches_central_differences():
    f = 3.5
    _dst, _anchors, truth, ys, xs = _synthetic_problem(f=f)
    obj = lm_solver.Objective(
        [1], np.zeros((2, 2)), focal=f, n_cam=10, fixed_pp=True,
        glyphs=_glyphs(truth, f, xs, ys), focal_free=lm_solver.FocalFree(f),
        spine_free=lm_solver.SpineFree(x0=0.0, s0=0.2))
    p = np.r_[truth, 0.03, np.log(0.2), np.log(f), 0.0, 0.0]
    p[:3] += 0.02
    r, J = obj.glyph_jacobian(p)
    assert np.allclose(r, obj.glyph_residuals(p))
    for c in range(obj.n_glob):
        if c in (8, 9):                         # the held principal point
            assert not J[c].any()
            continue
        d = np.zeros_like(p)
        d[c] = 1e-5
        ref = (obj.glyph_residuals(p + d) - obj.glyph_residuals(p - d)) / 2e-5
        assert np.allclose(J[c], ref, atol=1e-2 + 1e-3 * np.abs(ref).max())


# ── the step ──────────────────────────────────────────────────────────────

#: A page of the harness at the analysis resolution, small enough to keep
#: each run around a second: the binding on the left, curl, pitch and yaw.
SCENE = dict(page_w=100.0, page_h=150.0, dpi=200.0, font_pt=10.0,
             offset_mm=(55.0, 0.0), distance_mm=300.0)


def _steps(pipeline, **over):
    return gh.pipeline_steps(pipeline, over)


def _run(rend, sc, pipeline, **over):
    return gh.run_steps(rend.image, rend.dpi, sc.page_side, _steps(pipeline, **over),
                        pp=rend.pp)


@pytest.fixture(scope="module")
def curled():
    sc = gh.Scene("rect", lift_mm=14, pitch_deg=8, yaw_deg=3, **SCENE)
    return sc, gh.render(sc)


def test_the_joint_fit_beats_the_pair_on_a_justified_page(curled):
    sc, rend = curled
    buf, recs = _run(rend, sc, "book_curved_joint")
    m = recs[-1].meta
    assert m["rectify_mode"] == "joint"
    assert m["replay_kind"] == "dewarp"
    assert m["status"] == int(Status.SUCCESS)
    joint = gh.score_geometry(rend, recs, buf.buffer.shape[:2])["all"]["rms"]
    pbuf, precs = _run(rend, sc, "book_curved_x2")
    pair = gh.score_geometry(rend, precs, pbuf.buffer.shape[:2])["all"]["rms"]
    assert joint < 0.5 * pair


def test_without_margins_or_letters_a_page_gets_exactly_the_pair_and_no_flag():
    sc = gh.Scene("centred", lift_mm=10, pitch_deg=4, yaw_deg=2,
                  layout="centred", **SCENE)
    rend = gh.render(sc)
    buf, recs = _run(rend, sc, "book_curved_joint", **{"PageRectifier.glyph_weight": 0.0})
    m = recs[-1].meta
    assert m["rectify_mode"] == "pair"
    assert m["rectify_fallback"] == "no_margins"
    assert not any(str(r).startswith("rectify:") for r in m.get("review_reasons") or [])
    pbuf, _ = _run(rend, sc, "book_curved_x2")
    assert np.array_equal(buf.buffer, pbuf.buffer)


@pytest.mark.parametrize("notes", [None, 0.9, 0.8])
def test_letter_sizes_carry_a_page_without_margins(monkeypatch, notes):
    """A centred page, all of it in one size or its lower part in smaller
    type: the joint fit holds, and a size step is not read as a tilt."""
    sc = gh.Scene("centred", lift_mm=10, pitch_deg=8, yaw_deg=2,
                  layout="centred", **{**SCENE, "dpi": 300.0})
    whole = gh._text_texture

    def two_sizes(sc, flat_w, px):
        page, box = whole(sc, flat_w, px)
        small, _ = whole(dataclasses.replace(sc, font_pt=sc.font_pt * notes, seed=5),
                         flat_w, px)
        lead = sc.font_pt * 1.25 / 72 * 25.4
        cut = box[1] + round(0.6 * (box[3] - box[1]) / lead) * lead
        a, top, gap = int(cut * px), int(box[1] * px), int(3 * px)
        n = int((box[3] - cut) * px) - gap
        page = page.copy()
        page[a:] = 238
        page[a + gap:a + gap + n] = small[top:top + n]
        return page, box

    if notes:
        monkeypatch.setattr(gh, "_text_texture", two_sizes)
    rend = gh.render(sc)
    buf, recs = _run(rend, sc, "book_curved_joint")
    assert recs[-1].meta["rectify_mode"] == "joint"
    joint = gh.score_geometry(rend, recs, buf.buffer.shape[:2])["all"]["rms"]
    pbuf, precs = _run(rend, sc, "book_curved_x2")
    pair = gh.score_geometry(rend, precs, pbuf.buffer.shape[:2])["all"]["rms"]
    assert joint < 0.4 * pair


def test_an_implausible_joint_fit_falls_back_flagged_and_replays_as_the_pair(curled):
    """`max_tilt_deg` below the scene's 8° pitch makes the joint pose
    implausible: the pair runs, the page is flagged, and the pair stamp
    replays as TrapezoidalCorrection then PageDewarper fused by the engine."""
    from aglaia.processors.PageDewarper import PageDewarper
    from aglaia.processors.PageRectifier import PageRectifier
    from aglaia.processors.TrapezoidalCorrection import TrapezoidalCorrection
    from aglaia.workers.Replay import _run_coordinate_group

    sc, rend = curled
    buf, recs = _run(rend, sc, "book_curved_joint", **{"PageRectifier.max_tilt_deg": 2.0})
    m = recs[-1].meta
    assert m["rectify_mode"] == "pair" and m["rectify_fallback"] == "pose"
    assert "rectify:pose" in m["review_reasons"]
    assert m["status"] == int(Status.REVIEW)
    rp = m["replay_params"]
    assert m["replay_kind"] == "rectify" and rp["trap"] and rp["dewarp"]

    src = recs[-1]
    img = np.full((src.in_wh[1], src.in_wh[0]), 128, np.uint8)
    img[::17] = 0
    img[:, ::23] = 255
    mask = np.full(img.shape, 255, np.uint8)
    one, _ = _run_coordinate_group(img, mask, [(PageRectifier, rp)])
    two, _ = _run_coordinate_group(img, mask, [(TrapezoidalCorrection, rp["trap"]),
                                               (PageDewarper, rp["dewarp"])])
    assert one.shape == two.shape
    assert np.mean(one != two) < 0.002
    # the forward pass moved the pixels the same way (output size)
    assert one.shape == buf.buffer.shape[:2]


def test_a_manual_quad_sends_the_page_to_the_pair(curled):
    from aglaia.processors.PageRectifier import PageRectifier

    sc, rend = curled
    step = next(s for s in _steps("book_curved_joint") if s["processor"] == "PageRectifier")
    proc = gh.build_processor(step)
    assert isinstance(proc, PageRectifier)
    h, w = rend.image.shape
    quad = [[0.1 * w, 0.1 * h], [0.9 * w, 0.1 * h], [0.9 * w, 0.9 * h], [0.1 * w, 0.9 * h]]
    buf = ImageBuffer(rend.image.copy(), ImageType.GRAY, dpi=rend.dpi)
    buf.meta = {"page_side": sc.page_side,
                "principal_point": [list(rend.pp)],
                "manual_overrides": {"quad": quad, "frame_wh": [w, h]}}
    out = proc.run(buf)
    assert out.meta["rectify_mode"] == "pair"
    assert out.meta["rectify_fallback"] == "manual_quad"
    assert "quad" in out.meta.get("manual", [])


def test_the_distance_of_the_capture_sets_the_focal_prior():
    """#391: measured → tight prior at that distance, before the chessboard's
    focal; remembered from an earlier session → same start, loose prior."""
    from aglaia.processors.PageRectifier import PageRectifier
    step = PageRectifier.__new__(PageRectifier)
    step.opt = type("O", (), {"camera_distance_mm": 300.0})()
    step._calib_focal_px = None
    step._capture_mm, step._measured = None, False
    default = step._page_focal(150.0, (1200, 800))
    step._capture_mm = 450.0
    assert step._page_focal(150.0, (1200, 800)) == pytest.approx(1.5 * default)
    step._calib_focal_px, step._measured = 1.0, True      # chessboard: ignored
    assert step._page_focal(150.0, (1200, 800)) == pytest.approx(1.5 * default)


def test_the_distance_reaches_the_fit_through_the_meta(curled):
    sc, rend = curled
    seen = []
    for meta in ({}, {"camera_distance_mm": 420.0, "camera_distance_measured": True},
                 {"camera_distance_mm": 420.0, "camera_distance_measured": False}):
        proc = gh.build_processor(next(
            s for s in _steps("book_curved_joint") if s["processor"] == "PageRectifier"))
        buf = ImageBuffer(rend.image, ImageType.COLOR, dpi=rend.dpi)
        buf.meta.update(meta)
        proc._build_dewarp_problem(buf)
        seen.append((proc._capture_mm, proc._measured))
    assert seen == [(None, False), (420.0, True), (420.0, False)]
