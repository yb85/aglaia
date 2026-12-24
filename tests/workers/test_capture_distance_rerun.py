# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The camera distance of a capture survives a rerun, and a DPI fix (#391)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from aglaia.storage.repo import ScanRepo
from aglaia.workers.ImportHelpers import (
    _persist_raw, catchup_active_scans, reprocess_active_scans)

META = {"camera_distance_mm": 400.0, "camera_distance_measured": True}


class _Chain:
    def __init__(self):
        self.bufs = []

    def enqueue(self, buf):
        self.bufs.append(buf)


@pytest.fixture
def project(seeded_db, tmp_path):
    conn, pid = seeded_db
    path = str(tmp_path / "proj.sqlite")
    ids = []
    for k, meta in enumerate((META, None)):
        scan, root, *_ = _persist_raw(path, pid, "s", np.full((40, 30, 3), 200 + k, np.uint8),
                                      200.0, source="capture", source_ref=str(k))
        if meta:
            conn.execute("UPDATE nodes SET meta_json = ? WHERE id = ?",
                         (json.dumps(meta), root))
        ids.append(scan)
    conn.commit()
    return conn, path, pid, ids


@pytest.mark.parametrize("rerun", [reprocess_active_scans, catchup_active_scans])
def test_a_rerun_keeps_the_distance(project, rerun):
    _conn, path, pid, (with_it, without) = project
    chain = _Chain()
    assert rerun(db_path=path, pipeline_version_id=pid, chain=chain) == 2
    meta = {b.scan_id: b.meta for b in chain.bufs}
    assert META.items() <= meta[with_it].items()
    assert "camera_distance_mm" not in meta[without]


def test_a_dpi_fix_corrects_the_distance(project, monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from aglaia.gui.ScansDpiTab import COL_DPI, ScansDpiTab
    app = QApplication.instance() or QApplication([])  # noqa: F841
    conn, path, _pid, ids = project
    done = []
    tab = ScansDpiTab(path, lambda *_: None, done.append)
    for r in range(tab.table.rowCount()):
        tab.table.item(r, COL_DPI).setData(Qt.ItemDataRole.EditRole, 160.0)
    tab._on_apply()
    assert done == [set(ids)]
    roots = [conn.execute("SELECT meta_json FROM nodes WHERE id = ?",
                          (ScanRepo(conn).get(i)["root_node_id"],)).fetchone()[0]
             for i in ids]
    assert json.loads(roots[0])["camera_distance_mm"] == pytest.approx(500.0)
    assert "camera_distance_mm" not in (roots[1] or "")
