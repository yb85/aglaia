"""The step cards of the project window: main parameters edited in place (#376)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QComboBox, QSpinBox

from aglaia.gui.sidebar.widgets.PipelineTimingView import PipelineTimingView

STEPS = [
    {"name": "skew", "processor": "SkewFinder", "options": {}},
    {"name": "pages", "processor": "PageDetector", "options": {"max_pages": 2}},
    {"name": "skew2", "processor": "SkewFinder", "options": {}},
    {"processor": "Replay"},
]
NAMES = ["01_skew", "02_pages", "03_skew2", "04_replay"]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def view(app):
    v = PipelineTimingView()
    v.set_steps(NAMES, STEPS)
    yield v
    v.deleteLater()


def _editor(row, label, kind):
    return next(w for w in row._form.findChildren(kind) if w.accessibleName() == label)


def test_two_steps_of_one_type_have_two_cards(view):
    assert list(view._rows) == NAMES
    assert [r._num.text() for r in view._rows.values()] == ["01", "02", "03", "04"]


def test_set_sends_only_what_changed(view):
    row, got = view._rows["02_pages"], []
    view.options_set.connect(lambda *a: got.append(a))
    row.set_open(True)
    assert not row._set_btn.isEnabled()
    pages = _editor(row, "Pages per photo", QSpinBox)
    pages.setValue(1)
    assert row._set_btn.isEnabled()
    pages.setValue(2)
    assert not row._set_btn.isEnabled()
    pages.setValue(1)
    row._set_btn.click()
    assert got == [("02_pages", {"max_pages": 1}, False)]


def test_the_fields_follow_the_method(app):
    v = PipelineTimingView()
    v.set_steps(["01_bw"], [{"processor": "Binarizer", "options": {"method": "wolf"}}])
    row = v._rows["01_bw"]
    row.set_open(True)
    shown = lambda: [s for c, s in row._cells if c.isVisibleTo(row._form)]
    before = shown()
    _editor(row, "Method", QComboBox).setCurrentText("sauvola")
    assert len(shown()) == len(before) and shown() != before
    v.deleteLater()


def test_a_card_stays_open_after_set_and_shows_the_new_value(view):
    row = view._rows["02_pages"]
    row.set_open(True)
    new = [dict(s) for s in STEPS]
    new[1]["options"] = {"max_pages": 1}
    view.set_steps(NAMES, new)
    assert view._rows["02_pages"] is row and row._form is not None
    assert _editor(row, "Pages per photo", QSpinBox).value() == 1
    row.set_open(False)
    assert "Pages per photo 1" in row._desc_lbl.text()


def test_the_final_pass_has_nothing_to_edit(view):
    assert view._rows["04_replay"]._toggle.isHidden()


def test_timing_goes_to_the_card_of_its_step(view):
    view.record("03_skew2", 12.0, True)
    assert view._samples["03_skew2"] and not view._samples.get("01_skew")


def test_a_switch_set_before_it_is_shown_has_its_thumb_inside(app):
    from aglaia.gui.widgets import Switch
    s = Switch()
    s.setChecked(True)
    s.resize(44, 24)
    s.show()
    assert s.offset == 22
    s.deleteLater()


def test_locked_cards_are_gray_and_say_why(view):
    row = view._rows["02_pages"]
    row.set_open(True)
    pages = _editor(row, "Pages per photo", QSpinBox)
    pages.setValue(1)
    view.set_locked(True)
    assert not view._lock_lbl.isHidden()
    assert not pages.isEnabled() and not row._set_btn.isEnabled()
    view.set_steps(NAMES + ["05_new"], STEPS + [STEPS[0]])  # the editor applies
    assert not any(r.isEnabled() for r in view._rows.values())
    view.set_locked(False)
    assert view._lock_lbl.isHidden()
    assert all(r.isEnabled() for r in view._rows.values())


def _dpi_steps(low, method="wolf++"):
    return [{"name": "in", "processor": "DPIfixer", "options": {"min_dpi": 100}},
            {"name": "out", "processor": "DPIfixer", "options": {"min_dpi": low}},
            {"name": "bw", "processor": "Binarizer", "options": {"method": method}},
            {"name": "end", "processor": "DPIfixer", "options": {"min_dpi": 100}}]


def _warned(view):
    return [n for n, r in view._rows.items() if r._dpi_lbl.isVisibleTo(r)]


def test_a_low_resolution_before_black_and_white_is_signalled(view):
    names = ["01_in", "02_out", "03_bw", "04_end"]
    view.set_steps(names, _dpi_steps(100))
    assert _warned(view) == ["02_out"]
    row = view._rows["02_out"]
    row.set_open(True)
    _editor(row, "Lowest dpi", QSpinBox).setValue(300)
    assert _warned(view) == []
    row.set_open(False)                 # the edit was not set
    assert _warned(view) == ["02_out"]
    view.set_steps(names, _dpi_steps(300))
    assert _warned(view) == []
    view.set_steps(names, _dpi_steps(100, "gray"))
    assert _warned(view) == []


def test_no_shipped_pipeline_is_signalled(view):
    from pathlib import Path

    import yaml

    import aglaia
    for path in (Path(aglaia.__file__).parent / "config/pipelines").glob("*.yaml"):
        steps = yaml.safe_load(path.read_text(encoding="utf-8"))["pipeline"]
        view.set_steps([f"{i:02d}" for i in range(len(steps))], steps)
        assert _warned(view) == [], path.name
