# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Camera distance from two cards at two heights: `CardDistance` (#391).

The photographs are rendered with a known pinhole camera: a table card and a
raised card, the camera tilted, fingers on the raised card, then blur, noise
and JPEG.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

import aglaia.workers.CardDistance as cd
from tests.fixtures.card_synth import PXMM, _card_mask, _card_texture

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "card_distance.py"
_spec = importlib.util.spec_from_file_location("card_distance", _PATH)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

SIZE = (2400, 1800)


def _photo(seed: int, cards: list[tuple[np.ndarray, float, str]], cam, focal: float,
           fingers=()):
    """Photograph of `cards` = (pose as in `card_points`, height, colour).
    `fingers` = (side, place along it, mm inside the card, width in mm) on the
    last card."""
    rng = np.random.default_rng(seed)
    w, h = SIZE
    img = np.full((h, w, 3), (120, 140, 150), np.float32)
    img += cv2.GaussianBlur(rng.normal(0, 12, (h, w)).astype(np.float32), (0, 0), 2)[..., None]
    tw, th = round(cd.L * PXMM), round(cd.S * PXMM)
    src = np.array([[0, 0], [tw, 0], [tw, th], [0, th]], np.float32) - 0.5
    quads = []
    for pose, height, colour in cards:
        p = cd.card_points(cam, pose, height)
        q = focal * p[:, :2] / p[:, 2:] + np.array(SIZE) / 2.0
        quads.append(q)
        Hm = cv2.getPerspectiveTransform(src, q.astype(np.float32))
        tex = cv2.warpPerspective(_card_texture(rng, colour), Hm, SIZE, flags=cv2.INTER_AREA)
        m = cv2.warpPerspective(_card_mask().astype(np.float32) / 255, Hm, SIZE)
        # A raised card throws a wider, softer shadow, farther away.
        d = 4 + int(height / 2)
        sh = np.roll(cv2.GaussianBlur(m, (0, 0), d), (d, d), (0, 1))
        img *= (1 - 0.3 * sh * (1 - m))[..., None]
        img = img * (1 - m[..., None]) + tex * m[..., None]
    for side, place, inside, width in fingers:
        q = quads[-1]
        ppm = np.linalg.norm(q[1] - q[0]) / cd.L
        a, b = q[side], q[(side + 1) % 4]
        at = a + place * (b - a)
        out = at - q.mean(axis=0)
        out -= (b - a) * (out @ (b - a)) / ((b - a) @ (b - a))
        out /= np.linalg.norm(out)
        out = out + 0.3 * (b - a) / np.linalg.norm(b - a)     # not square to the side
        tip = at - out * (inside - width / 2) * ppm
        ends = [tuple(np.round(p).astype(int).tolist()) for p in (tip, tip + out * 3000)]
        cv2.line(img, *ends, (105, 130, 180), round(width * ppm), cv2.LINE_AA)
        cv2.line(img, *ends, (140, 165, 215), round(0.6 * width * ppm), cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 1.0) + rng.normal(0, 3, img.shape)
    _ok, buf = cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8),
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), quads


def _scene(seed: int, distance: float, height: float):
    rng = np.random.default_rng(1000 + seed)
    focal = distance * 170 / 25.4
    cam = np.r_[distance, np.radians(rng.normal(0, 4, 2))]
    table = np.r_[rng.uniform(-75, -60), rng.uniform(-30, 30), rng.normal(0, 0.15), 0, 0]
    raised = np.r_[rng.uniform(50, 65), rng.uniform(-30, 30), rng.normal(0, 0.15),
                   np.radians(rng.normal(0, 1.5, 2))]
    return focal, cam, (table, 0.0, "dark"), (raised, height, "colour")


@pytest.mark.parametrize("seed,distance,height", [(0, 400, 53.98), (1, 400, 85.6),
                                                  (2, 300, 53.98), (3, 550, 85.6)])
def test_one_photograph_gives_the_distance(seed, distance, height):
    focal, cam, table, raised = _scene(seed, distance, height)
    img, _ = _photo(seed, [table, raised], cam, focal)
    r, _, _ = cd.measure([img], height)
    assert r.focal_px == pytest.approx(focal, rel=0.08)
    assert r.dpi == pytest.approx(170, rel=0.04)
    assert r.rms_px < 1.5


def test_the_shadow_of_the_raised_card_is_not_its_edge():
    focal, cam, table, raised = _scene(131, 400, 85.6)
    img, quads = _photo(31, [table, raised], cam, focal)
    _, _, got = cd.measure([img], 85.6)
    assert np.abs(got.quad - quads[1]).max() < 3.0


#: Ways to hold the raised card: see `_photo`.
HOLDS = {
    "thumb and finger on the short sides": [(1, 0.5, 14, 18), (3, 0.5, 14, 18)],
    "one corner": [(0, 0.93, 16, 20)],
    "two fingers on a long side": [(2, 0.35, 12, 17), (2, 0.62, 10, 17)],
    "a whole short side": [(1, 0.2, 12, 20), (1, 0.5, 14, 20), (1, 0.8, 12, 20)],
}


@pytest.mark.parametrize("hold", list(HOLDS))
def test_fingers_on_the_raised_card(hold):
    focal, cam, table, raised = _scene(11, 400, 53.98)
    img, _ = _photo(11, [table, raised], cam, focal, HOLDS[hold])
    r, _, _ = cd.measure([img], 53.98)
    assert r.focal_px == pytest.approx(focal, rel=0.10)


def test_the_distance_does_not_depend_on_the_zoom():
    _, cam, table, raised = _scene(12, 400, 53.98)
    a, b = (cd.measure([_photo(12, [table, raised], cam, f)[0]], 53.98)[0]
            for f in (2000.0, 2900.0))
    assert b.focal_px / a.focal_px == pytest.approx(1.45, rel=0.05)
    assert b.dpi / a.dpi == pytest.approx(1.45, rel=0.02)
    assert b.distance_mm == pytest.approx(a.distance_mm, rel=0.05)


def test_two_photographs_of_a_fixed_camera():
    focal, cam, table, raised = _scene(5, 400, 85.6)
    a, _ = _photo(5, [table], cam, focal)
    b, _ = _photo(6, [raised], cam, focal)
    r, _, _ = cd.measure([a, b], 85.6)
    assert r.focal_px == pytest.approx(focal, rel=0.08)


@pytest.mark.parametrize("zoom", [1.0, 1.3])
def test_the_table_card_then_a_t_held_by_hand(zoom):
    """What the DPI dialog does, with a zoom change in between."""
    focal, cam, table, raised = _scene(8, 400, 53.98)
    raised[0][:2] = 5.0, -10.0
    a, quads = _photo(8, [table], cam, focal)
    b, _ = _photo(9, [raised], cam, focal * zoom,
                  HOLDS["thumb and finger on the short sides"])
    card = cd.scaled(cd.card_at(a, quads[0]), zoom, SIZE)
    live = cd.find_raised(b, card, fast=True)
    up = cd.find_raised(b, card)
    assert np.abs(live.quad - up.quad).max() < 4.0
    r = cd.fit(card, up, 53.98, SIZE)
    assert r.focal_px == pytest.approx(focal * zoom, rel=0.08)


def test_exact_corners_give_the_exact_camera():
    """Camera tilted by 8°: the plain ratio is far off, the fit is not."""
    cam, focal = np.array([400.0, 0.12, 0.08]), 2700.0
    quads = []
    for pose, h in ((np.array([-60.0, 10, 0.1, 0, 0]), 0.0),
                    (np.array([60.0, -10, 1.4, 0, 0]), 53.98)):
        p = cd.card_points(cam, pose, h)
        quads.append(focal * p[:, :2] / p[:, 2:] + np.array(SIZE) / 2.0)
    cards = [cd.Card(q, np.stack([q, np.roll(q, -1, axis=0)], axis=1), np.ones(4), 1.0)
             for q in quads]
    r = cd.fit(*cards, 53.98, SIZE)
    assert r.focal_px == pytest.approx(focal, rel=0.01)
    assert abs(r.ratio_distance_mm / 400 - 1) > 0.1


def test_the_command_writes_the_wireframe(tmp_path, capsys):
    focal, cam, table, raised = _scene(32, 400, 53.98)
    img, _ = _photo(32, [table, raised], cam, focal)
    photo, out = tmp_path / "photo.png", tmp_path / "wire.png"
    cv2.imwrite(str(photo), img)
    assert script.main([str(photo), "--overlay", str(out)]) == 0
    assert "camera_distance_mm" in capsys.readouterr().out
    assert cv2.absdiff(cv2.imread(str(out)), img).any()


def test_one_card_only_is_an_error(tmp_path, capsys):
    focal, cam, table, _ = _scene(7, 400, 53.98)
    img, _ = _photo(7, [table], cam, focal)
    p = tmp_path / "one.png"
    cv2.imwrite(str(p), img)
    assert script.main([str(p)]) == 1
    assert "2 needed" in capsys.readouterr().err
