# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""#211: the debug viewer reruns from the EARLIEST edited step of a branch."""

from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

from aglaia.gui.DebugViewerTab import DebugViewerWidget


def _viewer(steps):
    return SimpleNamespace(_row_steps=list(steps), _pending_edit={})


def _mark(v, scan, branch, row):
    DebugViewerWidget._mark_pending(v, scan, branch, row)
    return v._pending_edit


def test_one_edit_records_its_step():
    v = _viewer([0, 1, 2, 3, 4, 5, 6, 7, 8])
    assert _mark(v, 1, "A", 8) == {"scan_id": 1, "branch_path": "A", "step_idx": 8}


def test_edits_pile_up_to_the_earliest_step():
    v = _viewer([0, 1, 2, 3, 4, 5, 6, 7, 8])
    _mark(v, 1, "A", 8)
    _mark(v, 1, "A", 6)
    assert _mark(v, 1, "A", 7)["step_idx"] == 6


def test_an_edit_on_another_branch_resumes_from_the_split():
    v = _viewer([0, 1, 2, 3, 4, 5, 6, 7, 8])
    _mark(v, 1, "A", 8)
    assert _mark(v, 1, "B", 7)["step_idx"] is None


def test_an_unknown_step_wins():
    v = _viewer([0, 1, 2, 3, 4, 5, 6, 7, 8])
    _mark(v, 1, "A", 8)
    assert _mark(v, 1, "A", None)["step_idx"] is None
    assert _mark(v, 1, "A", 7)["step_idx"] is None
