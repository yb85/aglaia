# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""`--input-dpi N|force:N|auto` on a scanned PDF (#217)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from aglaia.storage.db import open_db
from aglaia.workers.cli import _parse_input_dpi
from tests.text_pages import text_page

pytest.importorskip("pypdfium2")


@pytest.fixture
def suspicious_pdf(tmp_path):
    """Pages scanned at 300 dpi, boxed at 72 pt per px."""
    ims = [Image.fromarray(text_page(300, seed=i)) for i in range(3)]
    p = tmp_path / "book.pdf"
    ims[0].save(p, save_all=True, append_images=ims[1:], resolution=72.0)
    return p


def test_parse_values():
    assert _parse_input_dpi(None) == (None, False, False)
    assert _parse_input_dpi("400") == (400.0, False, False)
    assert _parse_input_dpi("force:300") == (300.0, True, False)
    assert _parse_input_dpi("AUTO") == (None, False, True)


@pytest.mark.parametrize("bad", ["foo", "0", "-5", "force:x", "inf", "nan"])
def test_invalid_values_say_what_is_expected(bad):
    with pytest.raises(SystemExit) as e:
        _parse_input_dpi(bad)
    assert "auto" in str(e.value) and repr(bad) in str(e.value)


def _ocr(tmp_path, monkeypatch, pdf, input_dpi):
    monkeypatch.setenv("AGLAIA_APP_DATA_DIR", str(tmp_path / "appdata"))
    from aglaia.cli.shared import ocr_config
    import aglaia.workers.headless as H

    monkeypatch.setattr(H, "_run_ocr", lambda db_path, **kw: 0)
    cfg = ocr_config([pdf], None, "auto", None, None, "bk", tmp_path,
                     input_dpi, False)
    assert H.run_ocr_only(cfg) == 0
    conn = open_db(next(tmp_path.glob("bk*.agl")))
    try:
        rows = conn.execute(
            "SELECT i.width, i.height, i.dpi, s.source_scale FROM scans s "
            "JOIN nodes n ON n.id = s.root_node_id "
            "JOIN images i ON i.id = n.image_id").fetchall()
    finally:
        conn.close()
    return cfg, [tuple(r) for r in rows]


def test_given_dpi_is_the_true_dpi_of_the_page_images(tmp_path, monkeypatch,
                                                       suspicious_pdf, capsys):
    cfg, rows = _ocr(tmp_path, monkeypatch, suspicious_pdf, "400")
    assert (cfg.input_dpi, cfg.input_dpi_auto) == (400.0, False)
    w, h = text_page(300).shape[1], text_page(300).shape[0]
    assert rows == [(w, h, 400.0, pytest.approx(400 / 72))] * 3
    out = capsys.readouterr().out
    assert "400 dpi (given)" in out and " cm" in out


def test_auto_estimates_the_true_dpi(tmp_path, monkeypatch, suspicious_pdf, capsys):
    cfg, rows = _ocr(tmp_path, monkeypatch, suspicious_pdf, "auto")
    assert cfg.input_dpi_auto and cfg.input_dpi is None
    dpis = {r[2] for r in rows}
    assert len(dpis) == 1
    (d,) = dpis
    assert abs(d - 300) / 300 <= 0.15
    assert "(estimated" in capsys.readouterr().out


def test_run_hands_the_decision_to_the_importer(tmp_path, monkeypatch, suspicious_pdf):
    monkeypatch.setenv("AGLAIA_APP_DATA_DIR", str(tmp_path / "appdata"))
    from aglaia.cli.shared import run_config
    import aglaia.workers.headless as H

    class _Stop(Exception):
        pass

    class _Chain:
        def start(self):
            pass

        def stop(self):
            pass

    seen: dict = {}

    def _enqueue(**kw):
        seen.update(kw)
        raise _Stop

    monkeypatch.setattr(H, "create_processing_chain", lambda *a, **k: _Chain())
    monkeypatch.setattr(H, "enqueue_pdf_files", _enqueue)
    cfg = run_config([suspicious_pdf], None, 1, False, None, "", None, None,
                     "bk", tmp_path, "400", False)
    with pytest.raises(_Stop):
        H.run(cfg)
    d = seen["decisions"][str(suspicious_pdf)]
    assert (d.true_dpi, d.how) == (400.0, "given")


def test_images_auto_uses_the_estimate(tmp_path):
    from aglaia.workers.cli import CliConfig
    from aglaia.workers.headless import _image_default_dpi
    paths = []
    for i in range(2):
        p = tmp_path / f"{i}.png"
        Image.fromarray(text_page(200, seed=i)).save(p)
        paths.append(p)
    cfg = CliConfig(inputs=paths, source="images", input_dpi_auto=True)
    assert abs(_image_default_dpi(cfg) - 200) / 200 <= 0.15
    blank = tmp_path / "b.png"
    Image.fromarray(np.full((300, 200, 3), 255, np.uint8)).save(blank)
    assert _image_default_dpi(CliConfig(inputs=[blank], input_dpi_auto=True)) == 120.0
