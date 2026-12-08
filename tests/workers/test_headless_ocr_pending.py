# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""#195 — the headless CLI must not mark a truncated Cloud OCR page `done`,
and `run --input-dpi` must reach the PDF renderer."""

from __future__ import annotations

import cv2
import numpy as np
import pytest


def _ingest_images(tmp_path, monkeypatch, n: int) -> str:
    """Chain-free ingest of `n` images through `aglaia ocr`; returns the DB path."""
    monkeypatch.setenv("AGLAIA_APP_DATA_DIR", str(tmp_path / "appdata"))
    paths = []
    for i in range(n):
        p = tmp_path / f"page{i}.png"
        cv2.imwrite(str(p), np.full((60, 90, 3), 255, np.uint8))
        paths.append(p)

    from aglaia.cli.shared import ocr_config
    import aglaia.workers.headless as H

    captured: dict = {}

    def _stub(db_path, **_kw):
        captured["db"] = db_path
        return 0

    with monkeypatch.context() as m:
        m.setattr(H, "_run_ocr", _stub)
        cfg = ocr_config(paths, None, "auto", None, None, "trunc", tmp_path, None, False)
        assert H.run_ocr_only(cfg) == 0
    return captured["db"]


class _TruncatingEngine:
    """A whole-document engine whose provider kept only the first `keep` pages."""

    available = True

    def __init__(self, keep: int):
        self.keep = keep

    def configure(self, params):
        pass

    def warmup(self, languages):
        pass

    def recognize_rows(self, rows, languages):
        out = []
        for i, _ in enumerate(rows):
            if i < self.keep:
                out.append({"lines": [], "meta": {}})
            else:
                out.append({"lines": [], "meta": {"truncated": True,
                                                  "reason": "over 50 MB"}})
        return out


def _pending(db_path) -> int:
    from aglaia.storage.db import open_db
    from aglaia.storage.repo import OcrRepo

    conn = open_db(db_path)
    try:
        return len(OcrRepo(conn).branches_needing_ocr(include_stale=True))
    finally:
        conn.close()


def test_truncated_pages_stay_pending_and_exit_non_zero(tmp_path, monkeypatch, capsys):
    db = _ingest_images(tmp_path, monkeypatch, 3)
    import aglaia.workers.ocr as ocr_mod
    import aglaia.workers.headless as H

    monkeypatch.setattr(ocr_mod, "get_engine", lambda name: _TruncatingEngine(keep=1))

    rc = H._run_ocr(db, engine_name="fake", languages=[])

    assert rc != 0
    assert _pending(db) == 2  # the two truncated pages, not "done"
    err = capsys.readouterr().err
    assert "1 of 3 page(s) OCR'd" in err
    assert "Run OCR again" in err

    # A re-run picks up exactly the pages left pending.
    monkeypatch.setattr(ocr_mod, "get_engine", lambda name: _TruncatingEngine(keep=99))
    assert H._run_ocr(db, engine_name="fake", languages=[]) == 0
    assert _pending(db) == 0


def test_run_ocr_only_exit_code_follows_ocr(tmp_path, monkeypatch):
    monkeypatch.setenv("AGLAIA_APP_DATA_DIR", str(tmp_path / "appdata"))
    img = tmp_path / "page.png"
    cv2.imwrite(str(img), np.full((60, 90, 3), 255, np.uint8))

    from aglaia.cli.shared import ocr_config
    import aglaia.workers.headless as H

    monkeypatch.setattr(H, "_run_ocr", lambda db_path, **kw: 1)
    cfg = ocr_config([img], None, "auto", None, None, "rc", tmp_path, None, False)
    assert H.run_ocr_only(cfg) == 1


class _Stop(Exception):
    pass


class _FakeChain:
    def start(self):
        pass

    def stop(self):
        pass


def test_run_passes_input_dpi_to_the_pdf_renderer(tmp_path, monkeypatch):
    monkeypatch.setenv("AGLAIA_APP_DATA_DIR", str(tmp_path / "appdata"))
    import pikepdf

    pdf = tmp_path / "book.pdf"
    doc = pikepdf.new()
    doc.add_blank_page(page_size=(200, 300))
    doc.save(pdf)

    from aglaia.cli.shared import run_config
    import aglaia.workers.headless as H

    seen: dict = {}

    def _enqueue(**kw):
        seen.update(kw)
        raise _Stop

    monkeypatch.setattr(H, "create_processing_chain", lambda *a, **k: _FakeChain())
    monkeypatch.setattr(H, "enqueue_pdf_files", _enqueue)

    cfg = run_config([pdf], None, 1, False, None, "", None, None, "dpi",
                     tmp_path, "300", False)
    with pytest.raises(_Stop):
        H.run(cfg)
    assert seen["render_dpi"] == 300.0
