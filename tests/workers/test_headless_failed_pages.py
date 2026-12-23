# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""A run that lost a page says which one and exits with 1, after exporting
the pages it has."""
import numpy as np
import pytest

from aglaia.storage.db import open_db
from aglaia.storage.persister import Persister
from aglaia.storage.repo import BranchRepo, PipelineRepo, ProjectRepo, ScanRepo
from aglaia.workers import headless as H


class _Project:
    """Two scans, each a root split into pages A and B, both finished."""

    def __init__(self, path):
        self.path = path
        self.conn = open_db(path)
        ProjectRepo(self.conn).init("Test", "test")
        self.pid = PipelineRepo(self.conn).upsert(
            "name: stub\npipeline: []\n", "stub", step_count=2)
        self.persister = Persister(self.conn)
        self.img = self.persister.persist_image(
            np.full((20, 20, 3), 255, np.uint8), "COLOR", dpi=300.0)
        self.scans = [self._scan(k) for k in range(2)]

    def _node(self, scan, parent, step, label, stem):
        return self.persister.persist_node(
            scan_id=scan, parent_id=parent, pipeline_version_id=self.pid,
            step_idx=step, step_name=None, processor_name=None,
            branch_label=label, depth=step, filestem=stem, image_id=self.img)

    def _scan(self, k):
        scan = ScanRepo(self.conn).create("import", self.pid, capture_dpi=300.0)
        root = self._node(scan, None, 0, None, f"t{k}")
        ScanRepo(self.conn).set_root(scan, root)
        for label in "AB":
            page = self._node(scan, root, 1, label, f"t{k}_{label}")
            last = self._node(scan, page, 2, label, f"t{k}_{label}")
            BranchRepo(self.conn).upsert(scan, label, last)
        return scan


@pytest.fixture
def project(tmp_path):
    p = _Project(tmp_path / "p.agl")
    yield p
    p.conn.close()


def test_a_complete_project_has_no_failed_page(project, capsys):
    assert H._report_failed_pages(str(project.path)) == 0
    assert capsys.readouterr().err == ""


def test_one_failed_page_of_a_spread_is_reported(project, capsys):
    """The scan itself reads as finished: its other page is there."""
    project.conn.execute("DELETE FROM branches WHERE scan_id = ? AND branch_path = 'B'",
                         (project.scans[1],))
    project.conn.commit()
    assert H._report_failed_pages(str(project.path)) == 1
    err = capsys.readouterr().err
    assert "1 page(s) failed" in err
    assert err.rstrip().endswith(" B")


def test_a_scan_with_nothing_but_its_photo_is_reported(project):
    scan = ScanRepo(project.conn).create("import", project.pid, capture_dpi=300.0)
    ScanRepo(project.conn).set_root(scan, project._node(scan, None, 0, None, "t9"))
    project.conn.commit()
    pages = BranchRepo(project.conn).unfinished_pages()
    assert [p["label"] for p in pages] == [""]


def test_deleted_scans_and_trashed_pages_are_not_failures(project):
    project.conn.execute("UPDATE branches SET trashed_at = '2026-01-01' "
                         "WHERE scan_id = ?", (project.scans[0],))
    project.conn.execute("DELETE FROM branches WHERE scan_id = ?", (project.scans[1],))
    project.conn.execute("UPDATE scans SET deleted_at = '2026-01-01' WHERE id = ?",
                         (project.scans[1],))
    project.conn.commit()
    assert BranchRepo(project.conn).unfinished_pages() == []
