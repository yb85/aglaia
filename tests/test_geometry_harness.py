# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The geometry harness itself (#251): `scripts/geometry_harness.py`.

The fast tests check that the harness measures what it claims — the renderer's
ground truth agrees with the camera, the score is ~0 for a perfect output and
large for an uncorrected one, a point survives the trip back through a real
step's stamped transform. The full synthetic run is opt-in
(`AGLAIA_GEOMETRY_HARNESS=1`): it runs the real trap + dewarp on 13 pages.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "geometry_harness.py"
_spec = importlib.util.spec_from_file_location("geometry_harness", _PATH)
gh = importlib.util.module_from_spec(_spec)
sys.modules["geometry_harness"] = gh
_spec.loader.exec_module(gh)

#: A small page at a low resolution: renders in a fraction of a second.
SMALL = dict(page_w=70.0, page_h=100.0, dpi=150.0, font_pt=10.0, offset_mm=(0.0, 0.0))


def _identity_score(sc):
    rend = gh.render(sc)
    return gh.score_geometry(rend, [], rend.image.shape[:2], step_px=3)


def test_truth_map_matches_the_camera():
    """A page point projected by the pinhole lands on a crop pixel whose
    truth reads that point back (flat page: u = x + W/2, v = y + H/2)."""
    sc = gh.Scene("t", pitch_deg=6, yaw_deg=3, **{**SMALL, "offset_mm": (30.0, 5.0)})
    rend = gh.render(sc)
    px_mm = sc.dpi / 25.4
    f = px_mm * sc.distance_mm
    R = gh._rotation(sc)
    T = np.array([*sc.offset_mm, sc.distance_mm])
    # crop origin: the projected outline's bbox minus the 2 mm border, as render() does
    pts = np.array([[-20.0, -30.0], [10.0, 0.0], [25.0, 40.0]])
    P = np.c_[pts, np.zeros(len(pts))] @ R.T + T
    uv = f * P[:, :2] / P[:, 2:3]
    W, H = sc.page_w, sc.page_h
    t = np.linspace(-0.5, 0.5, 200)
    edge = np.concatenate([np.stack([t * W, np.full_like(t, -H / 2)], 1),
                           np.stack([np.full_like(t, W / 2), t * H], 1),
                           np.stack([t[::-1] * W, np.full_like(t, H / 2)], 1),
                           np.stack([np.full_like(t, -W / 2), t[::-1] * H], 1)])
    E = np.c_[edge, np.zeros(len(edge))] @ R.T + T
    origin = (f * E[:, :2] / E[:, 2:3]).min(0) - 2.0 * px_mm
    crop = uv - origin
    u = gh._bilinear(rend.truth_u, crop)
    v = gh._bilinear(rend.truth_v, crop)
    np.testing.assert_allclose(u, pts[:, 0] + W / 2, atol=0.02)
    np.testing.assert_allclose(v, pts[:, 1] + H / 2, atol=0.02)


def test_curl_stretches_the_flat_width():
    """Arc length: a curled row is longer than its chord, by the integral
    of √(1 + z′²) — the flat page is wider than its projection's width."""
    sc = gh.Scene("c", lift_mm=10, lift_scale_mm=10, **SMALL)
    _, _, U = gh._arc_table(sc)
    x = np.linspace(0, sc.page_w, 20001)
    dz = 10 / 10 * np.exp(-x / 10)
    assert U[:, -1].max() == pytest.approx(np.trapezoid(np.sqrt(1 + dz ** 2), x), abs=0.01)
    assert U[:, -1].max() > sc.page_w + 0.3


def test_score_is_zero_for_a_perfect_output_and_large_for_a_tilted_one():
    """The renderer's own crop of a fronto-parallel flat page IS a similarity
    of the page — the score must be ~0. Pitch it 8° and leave it uncorrected:
    the keystone must show, mostly in y (the pitch foreshortens rows)."""
    flat = _identity_score(gh.Scene("flat", **SMALL))
    assert flat["all"]["rms"] < 0.02
    assert flat["coverage"] == pytest.approx(1.0, abs=0.05)
    tilted = _identity_score(gh.Scene("tilt", pitch_deg=8, **SMALL))
    assert tilted["all"]["max"] > 10 * flat["all"]["max"]
    assert tilted["all"]["rms"] > 0.1


def test_similarity_residuals_ignore_rotation_scale_and_shift():
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 100, (50, 2))
    th = math.radians(17)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    res, s = gh.similarity_residuals(a, 0.3 * a @ R.T + [5, -2])
    assert s == pytest.approx(0.3)
    assert np.abs(res).max() < 1e-9
    res, _ = gh.similarity_residuals(a, a * [1.0, 1.1])          # anisotropic = error
    assert np.abs(res).max() > 1.0


def test_trace_back_through_a_real_step():
    """Run the real pages_deskew SkewFinder on a page rolled 2°: the output
    traced back through its stamped rotation must land on the right page
    points — the score stays at the identity's floor, and the step did
    stamp a rotation."""
    sc = gh.Scene("roll", roll_deg=2.0, **{**SMALL, "dpi": 200.0})
    rend = gh.render(sc)
    steps = gh.pipeline_steps()
    buf, recs = gh.run_steps(rend.image, rend.dpi, sc.page_side, steps,
                             names=("pages_bw", "pages_deskew"))
    assert recs[-1].params and abs(recs[-1].params["angle_deg"]) > 1.0
    traced = gh.score_geometry(rend, recs, buf.buffer.shape[:2], step_px=4)
    untraced = gh.score_geometry(rend, [], buf.buffer.shape[:2], step_px=4)
    assert traced["all"]["rms"] < 0.1
    assert untraced.get("all", {}).get("rms", 99) > traced["all"]["rms"]


def test_pipeline_overrides_and_unknown_processor():
    steps = gh.pipeline_steps(overrides={"PageDewarper.slope_emphasis": 0.0})
    dew = next(s for s in steps if s["processor"] == "PageDewarper")
    assert dew["options"]["slope_emphasis"] == 0.0
    with pytest.raises(SystemExit):
        gh.pipeline_steps(overrides={"NoSuchStep.x": 1})


def test_margin_verticality():
    # stats rows: x, y, w, h, area — 8 lines, left margin leaning 1°.
    rows = []
    for i in range(8):
        y = 100 + 60 * i
        x = 50 + math.tan(math.radians(1.0)) * (y + 10)
        rows.append([x, y, 800, 20, 0])
    stats = np.array([[0, 0, 0, 0, 0], *rows], float)
    tilt = gh.margin_verticality(stats, list(range(1, 9)))
    assert tilt == pytest.approx(1.0, abs=0.05)
    assert gh.margin_verticality(stats, [1, 2, 3]) is None


def test_review_flags():
    good = {"trapezoid_success": True, "n_full_width": 12, "n_baselines": 30,
            "column_quad": [[0, 0], [100, 0], [100, 160], [0, 160]]}
    assert gh.review_flags(good, {}, 1.1) == []
    sheared = {**good, "column_quad": [[0, 0], [100, 0], [110, 160], [10, 160]]}
    assert gh.review_flags(sheared, {}, 1.1) == ["T1"]
    weak = {"trapezoid_success": False, "n_baselines": 4}
    clamped = {"replay_kind": "dewarp",
               "replay_params": {"params": [0] * 6 + [0.5, 0.0], "spine": None}}
    assert gh.review_flags(weak, clamped, 1.5) == ["D1", "D2"]
    assert gh.review_flags(good, {}, 2.6) == ["D3"]


def test_committed_stamps_replay_deterministically():
    stamps = json.loads(gh.STAMPS_FIXTURE.read_text())
    a = gh.stamps_digest(stamps)
    assert a == gh.stamps_digest(stamps)
    # PageRectifier (#257) is not in the committed fixture: its stamps are a
    # PageDewarper stamp (joint) or a trap + dewarp pair, replayed through
    # those same transforms.
    assert a["n"] == len(stamps) and \
        {s["processor"] for s in stamps} == set(gh.GEOMETRY) - {"PageRectifier"}


def test_scene_names_unique():
    names = [s.name for s in gh.default_scenes()]
    assert len(names) == len(set(names))
    assert all(dataclasses.is_dataclass(s) for s in gh.default_scenes())


@pytest.mark.skipif(os.environ.get("AGLAIA_GEOMETRY_HARNESS") != "1",
                    reason="opt-in: set AGLAIA_GEOMETRY_HARNESS=1 (runs trap + dewarp on 13 pages)")
def test_synthetic_suite_does_not_regress():
    """Loose gate on the committed scene set: every scene scored, every
    dewarp succeeded, and the mean error not above the recorded baseline
    (docs/development.md) by more than the slack. Tighten as #252 lands."""
    syn = gh.run_synthetic(gh.default_scenes(), gh.pipeline_steps(), log=lambda *_: None)
    s = gh.summarize_synthetic(syn)
    assert s["scored"] == s["scenes"]
    assert all(r["dewarp_ok"] for r in syn.values())
    assert s["rms_mean"] <= 0.491 * 1.10


def test_baseline_curvature_matches_the_legacy_metric():
    """The harness's vectorised curvature is the ab_pipeline number exactly —
    the fixture regression gate (0.923 px) must stay comparable."""
    sys.path.insert(0, str(_PATH.parent))
    import ab_pipeline
    sc = gh.Scene("c", lift_mm=8, pitch_deg=3, dpi=150.0)
    rend = gh.render(sc)
    img = np.where(np.isfinite(rend.truth_u), rend.image, 238).astype(np.uint8)  # no dark border
    legacy, n = ab_pipeline.baseline_curvature(img)
    assert n > 5
    assert gh.baseline_curvature(*gh.text_lines(img)) == pytest.approx(legacy, rel=1e-12)


def test_ab_reruns_raw_captures_read_only(tmp_path):
    """`--ab`: a stored raw capture through two pipelines, in memory. The
    shared steps run once, the project file is not touched."""
    import sqlite3

    import cv2

    sc = gh.Scene("ab", lift_mm=8, pitch_deg=4, page_w=100.0, page_h=150.0,
                  dpi=200.0, font_pt=10.0, offset_mm=(55.0, 0.0), distance_mm=300.0)
    rend = gh.render(sc)
    path = tmp_path / "p.agl"
    con = sqlite3.connect(path)
    con.executescript("""
        create table scans (id text, idx integer, deleted_at text);
        create table images (id text, width int, height int, dpi real, blob blob);
        create table nodes (id text, scan_id text, parent_id text, image_id text);
        insert into scans values ('s1', 1, null), ('s2', 2, '2026-01-01');
        insert into nodes values ('n1', 's1', null, 'i1'), ('n2', 's1', 'n1', 'i1'),
                                 ('n3', 's2', null, 'i1');""")
    h, w = rend.image.shape
    con.execute("insert into images values ('i1', ?, ?, ?, ?)",
                (w, h, sc.dpi, cv2.imencode(".png", rend.image)[1].tobytes()))
    con.commit()
    con.close()
    before = path.read_bytes()

    jobs = gh.sample_captures(path, 5)
    assert [(i, img) for _, i, img in jobs] == [(1, "i1")]      # live roots only
    names = ("pages_bw", "pages_trap", "pages_dewarp", "output_margin")
    a = [s for s in gh.pipeline_steps("book_curved_x2") if s["name"] in names]
    b = [s for s in gh.pipeline_steps("book_curved_x2", {"PageDewarper.slope_emphasis": 0.0})
         if s["name"] in names]
    (row,) = gh.ab_capture((jobs[0], {"A": a, "B": b}))
    assert row["page"] == "1.0"
    assert set(row["arms"]) == {"A", "B"}
    assert all(m["ok"] and m["curv"] == m["curv"] for m in row["arms"].values())
    assert path.read_bytes() == before

    gh.print_ab({"labels": ["A", "B"], "captures": 1, "pages": [row], "errors": []})
