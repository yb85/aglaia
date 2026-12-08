# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The scale model for scanned PDFs (#217).

A scanned PDF often places its page images in a box sized at 72 points per
pixel, so a 3 000 px scan becomes a 104 cm page. Import must keep every native
pixel and stamp the TRUE DPI, and remember the factor k so the Fix-input-DPI
tab can render the page again.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from aglaia.storage.db import open_db
from aglaia.storage.repo import ImageRepo, NodeRepo, ScanRepo
from aglaia.workers import pdf_extract as PE
from aglaia.workers.ImportHelpers import enqueue_pdf_files, rerender_pdf_sources
from tests.text_pages import text_page

pytest.importorskip("pypdfium2")


def _scanned_pdf(path, pages, *, resolution=72.0):
    """PIL writes each image in a box of px / resolution inches."""
    ims = [Image.fromarray(p) for p in pages]
    ims[0].save(path, save_all=True, append_images=ims[1:], resolution=resolution)
    return path


@pytest.fixture
def big_scan(tmp_path):
    """3 000 × 4 200 px page images in a 72-pt-per-px box."""
    page = np.full((4200, 3000, 3), 230, np.uint8)
    page[1000:1100, 500:2500] = 20
    return _scanned_pdf(tmp_path / "scan.pdf", [page, page])


@pytest.fixture
def born_digital(tmp_path):
    pikepdf = pytest.importorskip("pikepdf")
    p = tmp_path / "digital.pdf"
    doc = pikepdf.Pdf.new()
    doc.add_blank_page(page_size=(420, 595))   # A5
    doc.save(p)
    doc.close()
    return p


class _Chain:
    def __init__(self):
        self.bufs = []

    def enqueue(self, buf):
        self.bufs.append((buf.buffer.shape, buf.dpi))


def _db(tmp_path):
    db = tmp_path / "p.agl"
    conn = open_db(db)
    conn.execute(
        "INSERT INTO pipeline_versions (id, yaml_text, yaml_sha256, name, "
        "step_count, created_at, is_active) VALUES (1,'','h','p',1,'t',1)")
    conn.commit()
    conn.close()
    return db


def _scans(db):
    conn = open_db(db)
    try:
        out = []
        for s in ScanRepo(conn).list_active(newest_first=False):
            img = ImageRepo(conn).get(NodeRepo(conn).get(s["root_node_id"])["image_id"])
            out.append((dict(s), dict(img)))
        return out
    finally:
        conn.close()


# ── analysis ───────────────────────────────────────────────────────────

def test_a_72_pt_per_px_box_is_scanned_and_suspicious(big_scan):
    sc = PE.analyse_pdf(big_scan)
    assert sc.scanned and sc.suspicious
    assert sc.native_box_dpi == pytest.approx(72.0, abs=0.01)
    assert sc.native_px == (3000, 4200)
    w, h = sc.page_cm(400)
    assert (round(w, 1), round(h, 1)) == (19.1, 26.7)


def test_a_plausible_box_is_not_suspicious(tmp_path):
    p = _scanned_pdf(tmp_path / "ok.pdf", [np.full((2480, 1748, 3), 255, np.uint8)],
                     resolution=300)
    sc = PE.analyse_pdf(p)
    assert sc.scanned and not sc.suspicious
    assert sc.native_box_dpi == pytest.approx(300, abs=0.5)


@pytest.mark.parametrize("dens,page_in,susp", [
    (96.4, (6, 9), True),           # 96 dpi default
    (300, (2, 3), True),            # 5 cm wide: too small
    (300, (20, 24), True),          # 61 cm tall: too big
    (300, (6, 9), False),
])
def test_suspicious_rule(dens, page_in, susp):
    assert PE.PdfScale(1, dens, page_in).suspicious is susp


def test_a_born_digital_pdf_is_not_scanned(born_digital):
    sc = PE.analyse_pdf(born_digital)
    assert not sc.scanned and not sc.suspicious
    d = PE.decide_pdf_dpi(born_digital, given=400)
    assert d.how == "born-digital" and d.true_dpi is None and d.k is None


# ── import ─────────────────────────────────────────────────────────────

def test_measured_400_imports_native_pixels_stamped_400(tmp_path, big_scan):
    db = _db(tmp_path)
    chain = _Chain()
    enqueue_pdf_files(db_path=str(db), pipeline_version_id=1, slug="p",
                      chain=chain, pdf_paths=[big_scan],
                      pdf_dpi={str(big_scan): 400.0})
    assert chain.bufs == [((4200, 3000, 3), 400.0)] * 2
    for scan, img in _scans(db):
        assert (img["width"], img["height"], img["dpi"]) == (3000, 4200, 400.0)
        assert scan["capture_dpi"] == 400.0
        assert scan["source_scale"] == pytest.approx(400 / 72)


def test_a_born_digital_pdf_imports_as_before(tmp_path, born_digital):
    db = _db(tmp_path)
    chain = _Chain()
    enqueue_pdf_files(db_path=str(db), pipeline_version_id=1, slug="p",
                      chain=chain, pdf_paths=[born_digital], render_dpi=144.0,
                      pdf_dpi={str(born_digital): 400.0})
    [(scan, img)] = _scans(db)
    assert (img["width"], img["height"], img["dpi"]) == (840, 1190, 144.0)
    assert scan["source_scale"] is None


def test_a_suspicious_box_with_nothing_given_is_estimated(tmp_path):
    pdf = _scanned_pdf(tmp_path / "book.pdf", [text_page(300, seed=i) for i in range(3)])
    d = PE.decide_pdf_dpi(pdf)
    assert d.how == "estimated"
    assert abs(d.true_dpi - 300) / 300 <= 0.15
    assert d.k == pytest.approx(d.true_dpi / 72)


def test_a_suspicious_box_without_text_falls_back_to_the_box(tmp_path, big_scan):
    d = PE.decide_pdf_dpi(big_scan)
    assert d.how == "box" and d.warning and d.true_dpi == pytest.approx(72)
    assert d.k is None


# ── Fix input DPI ──────────────────────────────────────────────────────

def test_fix_input_dpi_restamps_the_native_pixels(tmp_path, big_scan):
    db = _db(tmp_path)
    enqueue_pdf_files(db_path=str(db), pipeline_version_id=1, slug="p",
                      chain=_Chain(), pdf_paths=[big_scan],
                      pdf_dpi={str(big_scan): 400.0})
    (scan, _), _ = _scans(db)
    report = rerender_pdf_sources(db_path=str(db), dpi_by_scan={scan["id"]: 300.0})
    assert report["rendered"] == [scan["id"]]
    after = {s["id"]: (s, i) for s, i in _scans(db)}[scan["id"]]
    s, img = after
    assert (img["width"], img["height"], img["dpi"]) == (3000, 4200, 300.0)
    assert s["source_scale"] == pytest.approx(300 / 72)
