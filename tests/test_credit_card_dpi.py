# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""ID-1 card DPI detection on synthetic frames (no Qt).

Frames come from `tests/fixtures/card_synth.py`: a card projected through a
pinhole camera, with ground-truth sharp-corner quad and DPI.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

import aglaia.workers.CreditCardDPI as card_dpi
from aglaia.workers.CreditCardDPI import (
    MAX_AREA_FRAC,
    MAX_DISAGREEMENT,
    MIN_CONTINUITY,
    MIN_ROUNDNESS,
    _card_evidence,
    _order_quad,
    detect_card,
    detect_card_dpi,
    measure_quad,
    refine_and_measure,
)
from tests.fixtures.card_synth import iou, render, render_empty


def _rel(a: float, b: float) -> float:
    return abs(a - b) / b


# ── ranking: shape, not size ───────────────────────────────────────────────

def test_card_beside_a_paperback_page_wins_over_the_page():
    """A paperback page (aspect 1.62, near ID-1's 1.586) is several times
    the card's area. Ranked by size it won; ranked by shape the card does."""
    f = render(seed=3, bg="dark", card="colour", dpi=90, u=0.25,
               paperback_at=(0.72, 0.5))
    dpi, quad = detect_card_dpi(f.bgr)
    assert quad is not None
    assert iou(quad, f.quad) > 0.9
    assert _rel(dpi, f.dpi) < 0.02


@pytest.mark.parametrize("rot", [0, 15, 30, 45, 60, 75, 90])
def test_rotation_sweep(rot):
    """Any in-plane rotation, 45° included (where corner ordering by x+y /
    y−x is degenerate)."""
    f = render(seed=10 + rot, bg="grey", card="dark", rot=rot, dpi=130)
    _dpi, quad = detect_card_dpi(f.bgr)
    assert quad is not None
    assert iou(quad, f.quad) > 0.9
    rdpi, rq = refine_and_measure(f.bgr, quad)
    assert _rel(rdpi, f.dpi) < 0.01
    assert len({tuple(np.round(p, 3)) for p in rq}) == 4


def test_order_quad_at_45_degrees_keeps_four_corners():
    a, b = 100.0, 63.0
    u, v = np.array([1, 1]) / np.sqrt(2), np.array([-1, 1]) / np.sqrt(2)
    pts = np.array([a * u + b * v, a * u - b * v, -a * u - b * v, -a * u + b * v]) + 500
    q = _order_quad(pts)
    assert len({tuple(p) for p in q.round(3)}) == 4
    # Clockwise on screen (y down): positive shoelace area.
    x, y = q[:, 0], q[:, 1]
    assert 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) > 0


def test_without_approxpolyn_the_approxpolydp_fallback_still_finds_the_card(monkeypatch):
    """`approxPolyN` is OpenCV ≥ 4.11; the base requirement allows older."""
    monkeypatch.delattr(cv2, "approxPolyN", raising=False)
    f = render(seed=4, bg="grey", card="dark", rot=8, dpi=130)
    _dpi, quad = detect_card_dpi(f.bgr)
    assert quad is not None and iou(quad, f.quad) > 0.9


# ── a card lying on a page (inside the page's outline) ─────────────────────

@pytest.mark.parametrize("dpi", [80, 110, 130])
def test_card_on_a_text_page_square_on(dpi):
    """The normal use on a book scanner. With RETR_EXTERNAL only the page's
    outline was examined, never the card inside it. (130 dpi on this
    1280 × 720 frame: the card covers 13 %, near MAX_AREA_FRAC — the frame
    is 141 mm tall, smaller than most book pages.)"""
    f = render(seed=dpi, bg="page", card="dark", dpi=dpi)
    _dpi, quad = detect_card_dpi(f.bgr)
    assert quad is not None
    assert iou(quad, f.quad) > 0.9
    rdpi, _rq = refine_and_measure(f.bgr, quad)
    assert _rel(rdpi, f.dpi) < 0.01


def test_negatives_find_at_most_one_card():
    frames = [render_empty(seed=s, bg=bg) for s, bg in
              enumerate(("blank", "page", "wood", "blank", "page", "wood"))]
    found = [detect_card_dpi(f.bgr)[1] is not None for f in frames]
    assert sum(found) <= 1, found


# ── a coloured card: chroma mask ───────────────────────────────────────────

@pytest.mark.parametrize("bg,seed", [("grey", 25), ("page", 7), ("page", 8)])
def test_coloured_card_found_by_chroma(bg, seed):
    """A coloured card at the grey level of the desk, or on a page whose
    text merges with it in every grey-level mask."""
    f = render(seed=seed, bg=bg, card="colour", rot=15, dpi=120)
    _dpi, quad = detect_card_dpi(f.bgr)
    assert quad is not None
    assert iou(quad, f.quad) > 0.9


# ── rounded corners: a card, not a card-shaped page ────────────────────────

def _vision_returns(monkeypatch, *quads):
    """Stand-in for Apple Vision (macOS): it returns `quads` (None: nothing),
    with full confidence — so the test runs the same on every platform."""
    def fake(bgr):
        out = []
        for quad in quads:
            if quad is None:
                continue
            q = _order_quad(np.asarray(quad, np.float32))
            long_px = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0]))
            out.append((1.0, q, float(long_px)))
        return out
    monkeypatch.setattr(card_dpi, "_vision_candidates", fake)


@pytest.mark.parametrize("vision", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_a_lone_paperback_page_is_not_a_card(monkeypatch, seed, vision):
    """Aspect 1.62, a clean outline, but sharp corners. With `vision`, Apple
    Vision returns the page's exact outline: it has no contour, and used to
    skip the rounded-corner check."""
    f = render_empty(seed=seed, bg="paperback", dpi=90)
    _vision_returns(monkeypatch, f.page if vision else None)
    assert detect_card_dpi(f.bgr)[1] is None


def _frac(quad: np.ndarray, bgr: np.ndarray) -> float:
    return cv2.contourArea(np.asarray(quad, np.float32)) / (bgr.shape[0] * bgr.shape[1])


@pytest.mark.parametrize("dpi", [95, 110, 123])
@pytest.mark.parametrize("seed", range(2))
def test_a_whole_page_with_card_like_corners_is_not_a_card(monkeypatch, seed, dpi):
    """Apple Vision returns a whole paperback page whose curl passes for
    rounded corners: it shows full card evidence, but covers 30–50 % of the
    frame, where a card in the capture plane covers at most MAX_AREA_FRAC."""
    f = render_empty(seed=seed, bg="paperback_curl", dpi=dpi)
    assert 0.29 < _frac(f.page, f.bgr) < 0.51
    roundness, continuity = _card_evidence(f.bgr, f.page)
    assert roundness >= MIN_ROUNDNESS and continuity >= MIN_CONTINUITY
    _vision_returns(monkeypatch, f.page)
    assert detect_card_dpi(f.bgr)[1] is None


@pytest.mark.parametrize("seed", range(3))
def test_a_card_next_to_a_whole_page_is_found(monkeypatch, seed):
    """Vision returns both the page (card-like corners, a third of the
    frame) and the card: the card, at its real size, is the one kept."""
    f = render(seed=seed, bg="dark", card="colour", dpi=100, u=0.2, rot=5 * seed,
               paperback_at=(0.7, 0.5), curl=True)
    assert _frac(f.page, f.bgr) > 0.3 and _frac(f.quad, f.bgr) < MAX_AREA_FRAC
    _vision_returns(monkeypatch, f.page, f.quad)
    res = detect_card(f.bgr)
    assert res is not None and iou(res.quad, f.quad) > 0.95


@pytest.mark.parametrize("seed", range(4))
def test_a_card_shaped_block_of_text_is_not_a_card(monkeypatch, seed):
    """A block of text lines, cut to the card's aspect, given as a Vision
    rectangle: its outline is broken between lines and words."""
    f = render_empty(seed=seed, bg="page", dpi=(90, 120, 150, 180)[seed])
    _vision_returns(monkeypatch, f.text)
    assert detect_card_dpi(f.bgr)[1] is None


def test_a_vision_card_is_accepted_and_says_so(monkeypatch):
    f = render(seed=6, bg="page", card="dark", dpi=130, rot=10)
    _vision_returns(monkeypatch, f.quad)
    res = detect_card(f.bgr)
    assert res is not None and res.source == "vision"
    assert iou(res.quad, f.quad) > 0.99


def test_card_source(monkeypatch):
    f = render(seed=1, bg="page", card="dark", dpi=130)
    _vision_returns(monkeypatch, None)
    res = detect_card(f.bgr)
    assert res is not None and res.source == "classical"
    assert measure_quad(res.quad).source == "manual"


@pytest.mark.parametrize("seed", range(4))
def test_card_evidence_without_a_contour(seed):
    """The evidence needs the quad and the image only: rounded corners and
    an unbroken outline on a card; sharp corners on a page; a broken
    outline on a block of text."""
    dpi = (80, 110, 140, 170)[seed]
    f = render(seed=seed, bg=("page", "grey")[seed % 2], card="dark", dpi=dpi, rot=7 * seed)
    roundness, continuity = _card_evidence(f.bgr, f.quad)
    assert roundness >= MIN_ROUNDNESS and continuity >= MIN_CONTINUITY
    page = render_empty(seed=seed, bg="paperback", dpi=90)
    assert _card_evidence(page.bgr, page.page)[0] < MIN_ROUNDNESS
    text = render_empty(seed=seed, bg="page", dpi=dpi)
    assert _card_evidence(text.bgr, text.text)[1] < MIN_CONTINUITY


def test_heavy_blur_keeps_the_rounded_corner_signature():
    f = render(seed=5, bg="grey", card="dark", dpi=100, blur=2.5, noise=6)
    _dpi, quad = detect_card_dpi(f.bgr)
    assert quad is not None and iou(quad, f.quad) > 0.9


# ── edge refinement on a text page ─────────────────────────────────────────

@pytest.mark.parametrize("seed", range(4))
def test_refine_from_noisy_corners_on_a_text_page(seed):
    """Seeded with the true corners ± 5 px. The strongest gradient near a
    card edge is often a parallel text line or a word end: the old
    single-maximum refine put short-edge corners up to ~13 px off."""
    f = render(seed=100 + seed, bg="page", card="dark",
               dpi=(90, 130, 170, 200)[seed], rot=5)
    noisy = f.quad + np.random.default_rng(seed).uniform(-5, 5, (4, 2))
    _dpi, q = refine_and_measure(f.bgr, noisy)
    gt = _order_quad(f.quad)

    def long_side(p):
        return (np.linalg.norm(p[1] - p[0]) + np.linalg.norm(p[2] - p[3])) / 2

    assert _rel(long_side(q), long_side(gt)) < 0.005
    assert np.max(np.linalg.norm(q - gt, axis=1)) < 3.0


# ── measured in the capture's undistorted geometry ─────────────────────────

def _distort(ideal: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """What the lens would show: each distorted pixel takes the ideal
    pinhole pixel it comes from."""
    h, w = ideal.shape[:2]
    grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).reshape(-1, 1, 2)
    src = cv2.undistortPoints(grid.astype(np.float32), K, dist, P=K).reshape(h, w, 2)
    return cv2.remap(ideal, src[..., 0], src[..., 1], cv2.INTER_LINEAR)


def test_card_measured_in_the_capture_geometry():
    """With a camera calibration, captures are undistorted with
    getOptimalNewCameraMatrix(alpha=1), which also rescales them. The card
    must be measured in that geometry, or the DPI is off by f/f_new."""
    from aglaia.workers.Calibrator import CaptureUndistorter

    f = render(seed=2, bg="page", card="dark", dpi=140, rot=4)
    dist = np.array([-0.1, 0.02, 0.0, 0.0, 0.0])
    raw = _distort(f.bgr, f.K, dist)
    und = CaptureUndistorter(f.K, dist)
    frame = und(raw)
    assert np.array_equal(frame, cv2.undistort(raw, f.K, dist, None, und.new_mtx))
    capture_dpi = f.dpi * und.new_mtx[0, 0] / f.K[0, 0]

    _d, quad = detect_card_dpi(frame)
    assert quad is not None
    dpi, _q = refine_and_measure(frame, quad)
    assert _rel(dpi, capture_dpi) < 0.005
    # On the raw frame the same card reads several % high.
    _d, rq = detect_card_dpi(raw)
    assert _rel(refine_and_measure(raw, rq)[0], capture_dpi) > 0.03


# ── confidence: long vs short side ─────────────────────────────────────────

@pytest.mark.parametrize("seed", range(3))
def test_a_tilt_about_the_short_axis_is_flagged(seed):
    """20° about the short axis costs ~5.5 % on the long side; the opposite
    sides stay nearly equal (no trapezoid), but long and short disagree."""
    f = render(seed=seed, bg="grey", card="colour", tilt_y=20, dpi=130)
    res = detect_card(f.bgr)
    assert res is not None and not res.confident
    _dpi, q = refine_and_measure(f.bgr, res.quad)
    assert measure_quad(q).disagreement > MAX_DISAGREEMENT


def test_a_flat_card_is_confident():
    f = render(seed=1, bg="page", card="dark", dpi=130)
    res = detect_card(f.bgr)
    assert res is not None and res.confident
    assert detect_card_dpi(f.bgr)[0] == pytest.approx(res.dpi)
