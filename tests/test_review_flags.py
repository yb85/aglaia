# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""Review flags (#249).

Both geometric steps used to return SUCCESS on any fit that passed their
gates; every bad output of the Dec 2026 review set had status success, and only
the user's manual corrections revealed them. A step that doubts its output now
sets its node to REVIEW and adds a `"<step>:<check>"` reason to the page's
`review_reasons` — and changes nothing else: the pixels and replay stamps of a
flagged page are those it would have had unflagged.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from aglaia.Status import Status, flag_for_review

# ── the shared helper ───────────────────────────────────────────────────────

def test_a_step_replaces_only_its_own_reasons():
    meta = {"review_reasons": ["trap:shear", "dewarp:stretch_weak"]}
    merged = flag_for_review(meta, ["curl_railed"], owner="dewarp")
    assert merged == ["trap:shear", "dewarp:curl_railed"]
    assert meta["status"] == int(Status.REVIEW)


def test_no_reason_leaves_the_status_alone_and_drops_a_stale_own_reason():
    meta = {"status": int(Status.SUCCESS),
            "review_reasons": ["trap:shear", "dewarp:stretch_weak"]}
    flag_for_review(meta, [], owner="dewarp")
    assert meta == {"status": int(Status.SUCCESS),
                    "review_reasons": ["trap:shear"]}
    clean = {"status": 1}
    flag_for_review(clean, [], owner="dewarp")
    assert clean == {"status": 1}            # no empty list on a clean page


def test_a_fresh_output_merges_the_inputs_list():
    inp = {"review_reasons": ["skew:x", "trap:shear"]}
    out: dict = {}
    flag_for_review(out, ["side_ratio"], owner="trap", inherited=inp)
    assert out["review_reasons"] == ["skew:x", "trap:side_ratio"]
    assert inp["review_reasons"] == ["skew:x", "trap:shear"]    # input untouched


# ── TrapezoidalCorrection ──────────────────────────────────────────────────

from aglaia.processors.TrapezoidalCorrection import (
    TrapezoidalCorrection,
    TrapezoidalOption,
)
from tests.processors.test_trap_keystone_gate import _centred_page
from tests.processors.test_trapezoidal_processor import (
    _make_text_page,
    _perspective_warp,
    _wrap_bw,
)


def test_a_refused_keystone_flags_the_page():
    img = _centred_page()
    buf = _wrap_bw(img)
    buf.meta["review_reasons"] = ["upstream:x"]
    out = TrapezoidalCorrection(TrapezoidalOption()).run(buf)
    assert out.meta["status"] == int(Status.REVIEW)
    reasons = out.meta["review_reasons"]
    assert reasons[0] == "upstream:x"
    assert {"trap:convergence", "trap:side_ratio"} <= set(reasons)
    assert np.array_equal(out.buffer, img)          # still a passthrough


def test_a_real_keystone_is_not_flagged():
    warped, _ = _perspective_warp(_make_text_page(), tilt_deg=18.0)
    out = TrapezoidalCorrection(TrapezoidalOption()).run(_wrap_bw(warped))
    assert out.meta["status"] == int(Status.SUCCESS)
    assert not out.meta.get("review_reasons")


def test_a_kept_but_sheared_quad_is_rectified_and_flagged(monkeypatch):
    """Strong support + shear: the gate keeps the quad and only flags it.
    (A synthetic sheared image does not reach that branch — see
    test_trap_keystone_gate — so the gate's verdict is forced.)"""
    warped, _ = _perspective_warp(_make_text_page(), tilt_deg=18.0)
    trap = TrapezoidalCorrection(TrapezoidalOption())
    plain = trap.run(_wrap_bw(warped))
    real_gate = trap._keystone_gate

    def gate(quad, n_full):
        g = real_gate(quad, n_full)
        g["keystone_review"] = ["shear"]
        return g
    monkeypatch.setattr(trap, "_keystone_gate", gate)
    out = trap.run(_wrap_bw(warped))
    assert out.meta["trapezoid_success"] is True
    assert out.meta["status"] == int(Status.REVIEW)
    assert out.meta["review_reasons"] == ["trap:shear"]
    assert np.array_equal(out.buffer, plain.buffer)
    assert out.meta["replay_params"] == plain.meta["replay_params"]


# ── PageDewarper ───────────────────────────────────────────────────────────

from aglaia.processors.PageDewarper import _stretch_ratio


def test_stretch_ratio_reads_a_non_uniform_horizontal_scale():
    ys, xs = np.mgrid[0:40, 0:60].astype(np.float32)
    assert _stretch_ratio(xs * 3.0, ys) == pytest.approx(1.0)   # uniform: 1
    # The right half sampled at 2× the left's density: ratio 2.
    bent = np.where(xs < 30, xs, 30 + (xs - 30) * 2.0)
    assert _stretch_ratio(bent, ys) == pytest.approx(2.0)
    assert _stretch_ratio(np.zeros((4, 2)), np.zeros((4, 2))) is None


def _dewarper(**kw):
    from aglaia.processors.PageDewarper import DewarpOption, PageDewarper
    from tests.processors.test_dewarp_lm_backend import BASE
    return PageDewarper(DewarpOption(**{**BASE, "backend": "lm", **kw}))


def test_a_dense_page_is_not_flagged_and_records_its_stretch():
    from tests.processors.test_dewarp_lm_backend import _buf
    out = _dewarper().process(_buf("left"))
    assert out.meta["status"] == int(Status.SUCCESS)
    assert not out.meta.get("review_reasons")
    assert 1.0 <= out.meta["dewarp_jx"] < 2.5


def test_a_flag_changes_the_status_and_nothing_else():
    """Thresholds forced so the fixture page trips `stretch_extreme`: same
    pixels, same stamp, an upstream reason kept."""
    from tests.processors.test_dewarp_lm_backend import _buf
    plain = _dewarper().process(_buf("left"))
    b = _buf("left")
    b.meta["review_reasons"] = ["trap:shear"]
    out = _dewarper(review_max_stretch=1.0).process(b)
    assert out.meta["status"] == int(Status.REVIEW)
    assert out.meta["review_reasons"] == ["trap:shear", "dewarp:stretch_extreme"]
    assert np.array_equal(out.buffer, plain.buffer)
    assert out.meta["replay_params"] == plain.meta["replay_params"]
    off = _dewarper(review_max_stretch=1.0, review_flags=False).process(_buf("left"))
    assert off.meta["status"] == int(Status.SUCCESS)


class _Ctx:
    def __init__(self, weak, manual_curl=None):
        self.weak, self.manual_curl = weak, manual_curl


@pytest.mark.parametrize("weak, curl, jx, expected", [
    (True, 0.48, 1.1, ["curl_railed"]),
    (False, 0.48, 1.1, []),                          # railed but dense: G2-like
    (True, 0.10, 1.5, ["stretch_weak"]),
    (False, 0.10, 1.5, []),                          # G4-like: 1.47, not weak
    (False, 0.10, 2.7, ["stretch_extreme"]),
    (True, -0.46, 2.7, ["curl_railed", "stretch_weak", "stretch_extreme"]),
    (True, 0.10, None, []),
])
def test_dewarp_review_checks(weak, curl, jx, expected):
    d = _dewarper()
    params = np.zeros(10, np.float32)
    params[7] = curl
    assert d._review_checks(params, _Ctx(weak), jx) == expected


def test_a_hand_set_curl_is_never_flagged():
    params = np.zeros(10, np.float32)
    params[6] = 0.5
    assert _dewarper()._review_checks(params, _Ctx(True, (0.5, 0, 0)), 9.0) == []


# ── page level: replay trail, project query ─────────────────────────────────

def test_the_replay_node_gathers_the_trails_reasons():
    from aglaia.workers.Replay import trail_review_reasons
    nodes = [{"meta": {}}, {"meta": {"review_reasons": ["trap:shear"]}},
             {"meta": {"review_reasons": ["trap:shear", "dewarp:curl_railed"]}},
             {"meta": None}]
    assert trail_review_reasons(nodes) == ["trap:shear", "dewarp:curl_railed"]


def test_review_pages_lists_flagged_live_layouts(tmp_path):
    from aglaia.storage.db import open_db
    from aglaia.storage.repo import (
        BranchRepo,
        NodeRepo,
        PipelineRepo,
        ProjectRepo,
        ScanRepo,
    )
    conn = open_db(tmp_path / "p.agl")
    ProjectRepo(conn).init("T", "t")
    pid = PipelineRepo(conn).upsert("name: s\npipeline: []\n", "s", step_count=0)
    nodes, scans, branches = NodeRepo(conn), ScanRepo(conn), BranchRepo(conn)

    def scan(layouts):
        sid = scans.create("import", pid)
        root = nodes.insert(scan_id=sid, parent_id=None, pipeline_version_id=pid,
                            step_idx=0, step_name="raw", processor_name=None,
                            branch_label=None, depth=0, filestem=f"s{sid}",
                            image_id=None)
        scans.set_root(sid, root)
        for label, steps in layouts.items():
            parent = root
            for i, (status, reasons) in enumerate(steps, start=1):
                meta = {"review_reasons": reasons} if reasons is not None else None
                parent = nodes.insert(
                    scan_id=sid, parent_id=parent, pipeline_version_id=pid,
                    step_idx=i, step_name=f"{i:02d}_x", processor_name="X",
                    branch_label=label, depth=i, filestem=f"s{sid}_{label}",
                    image_id=None, status_int=status, meta=meta)
            branches.upsert(sid, label, parent)
        return sid

    ok, rv = int(Status.SUCCESS), int(Status.REVIEW)
    s1 = scan({"A": [(rv, ["trap:shear"]), (ok, ["trap:shear"]),
                     (rv, ["trap:shear", "dewarp:curl_railed"])],
               "B": [(rv, None), (ok, None)]})       # passthrough, no reason
    s2 = scan({"A": [(rv, ["trap:side_ratio"])]})
    s3 = scan({"A": [(rv, ["dewarp:stretch_extreme"])]})
    conn.execute("UPDATE branches SET trashed_at = '2026-01-01' WHERE scan_id = ?", (s2,))
    scans.soft_delete(s3)
    pages = branches.review_pages()
    conn.close()
    assert pages == [{"scan_id": s1, "idx": pages[0]["idx"], "branch_path": "A",
                      "filestem": f"s{s1}_A",
                      "reasons": ["trap:shear", "dewarp:curl_railed"]}]


def test_restored_cards_get_the_review_slice_only():
    pytest.importorskip("PySide6")
    from aglaia.gui.MainWindow import _restored_review_meta
    row = {"status_int": 4,
           "meta_json": json.dumps({"review_reasons": ["trap:shear"], "H": [1]})}
    assert _restored_review_meta(row) == {"status": 4,
                                          "review_reasons": ["trap:shear"]}
    assert _restored_review_meta({"status_int": 1, "meta_json": "{}"}) is None
