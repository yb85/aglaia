"""#243: the downloaders' ``progress`` signal carries byte counts. Past 2 GiB
a C++ ``int`` overflows (libshiboken ``OverflowError``) and the bar stops
moving — a Surya snapshot is bigger than that. The signal must carry
Python ints unchanged."""

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QCoreApplication

from aglaia.gui.ModelDownloaderTab import DownloadWorker, SuryaWorker

BIG = 5 * 1024**3  # 5 GiB, well past 2**31 - 1


@pytest.mark.parametrize("cls", [DownloadWorker, SuryaWorker])
def test_progress_carries_more_than_2gib(cls, tmp_path):
    _app = QCoreApplication.instance() or QCoreApplication([])
    w = cls("x", tmp_path / "dest")
    got: list[tuple[int, int, float]] = []
    w.progress.connect(lambda d, t, s: got.append((d, t, s)))
    w.progress.emit(BIG - 1, BIG, 1.5)
    assert got == [(BIG - 1, BIG, 1.5)]
