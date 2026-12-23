"""A batch job is billed once created: it must be in the project before the
next upload starts, whatever happens to that upload."""
import io
from types import SimpleNamespace as NS

import pytest
from PIL import Image

from aglaia.storage.db import open_db
from aglaia.storage.repo import MistralBatchRepo
from aglaia.workers.ocr import mistral_batch, mistral_cloud


def _row():
    buf = io.BytesIO()
    Image.new("1", (90, 120), 1).save(buf, format="PNG")
    return {"blob": buf.getvalue(), "dpi": 300, "type": "BW", "format": "PNG",
            "width": 90, "height": 120}


class _Mistral:
    """Accepts uploads until `drop_at` PDFs were sent, then loses the network."""

    def __init__(self, drop_at=None):
        self.pdfs, self.drop_at = 0, drop_at
        self.files = NS(upload=self._upload,
                        get_signed_url=lambda file_id: NS(url="https://x"))
        self.batch = NS(jobs=NS(create=lambda **k: NS(id=f"job-{self.pdfs}")))

    def _upload(self, file, purpose):
        if purpose == "ocr":
            if self.pdfs == self.drop_at:
                raise ConnectionError("network lost")
            self.pdfs += 1
        return NS(id=f"file-{self.pdfs}")


def test_jobs_sent_before_a_lost_connection_are_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(mistral_cloud, "MAX_PAGES", 2)       # 2 pages a job
    monkeypatch.setattr(mistral_batch, "_client", lambda key: _Mistral(drop_at=2))
    path = tmp_path / "p.agl"
    conn = open_db(str(path))
    with pytest.raises(ConnectionError):
        mistral_batch.submit("k", [_row()] * 6, [1, 2, 3, 4, 5, 6], str(path),
                             on_job=MistralBatchRepo(conn).add_submitted)
    conn.close()
    kept = MistralBatchRepo(open_db(str(path))).list_all()
    assert {r["job_id"]: MistralBatchRepo.run_ids_of(r) for r in kept} == {
        "job-1": [1, 2], "job-2": [3, 4]}
