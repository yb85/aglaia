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
    shown = lambda: [s for c, s, *_ in row._cells if c.isVisibleTo(row._form)]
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


def _pages_card(view, **options):
    """The card of a "Find pages" step whose saved pipeline has two pages."""
    saved = {"name": "p", "processor": "PageDetector", "options": {"max_pages": 2}}
    step = {**saved, "options": {**saved["options"], **options}}
    view.set_steps(["01_p"], [step], [saved])
    return view._rows["01_p"]


def test_a_modified_card_says_what_was_changed(view):
    row = _pages_card(view)
    assert row._mod_lbl.isHidden() and "border-left" not in row.styleSheet()
    row = _pages_card(view, max_pages=1)
    assert not row._mod_lbl.isHidden() and "border-left" in row.styleSheet()
    assert "Pages per photo" in row._mod_lbl.text()
    assert "1 (saved pipeline: 2)" in row._mod_lbl.toolTip()
    # A value written out that equals the processor's default is no change.
    assert _pages_card(view, min_contrast=None)._mod_lbl.isHidden()


def test_reset_puts_back_every_saved_value(view):
    row = _pages_card(view, max_pages=1, rescale_threshold=0.5)
    got = []
    view.options_set.connect(lambda *a: got.append(a))
    row.set_open(True)
    row._redo.setChecked(True)
    row._reset_btn.click()
    assert _editor(row, "Pages per photo", QSpinBox).value() == 2
    assert row._reset_btn.isHidden() and row._redo.isChecked()
    assert got == []                        # only "Set" applies
    row._set_btn.click()
    (name, changes, redo), = got
    assert (name, redo) == ("01_p", True)
    assert changes["max_pages"] == 2 and set(changes) == {"max_pages", "rescale_threshold"}
    assert changes["rescale_threshold"] != 0.5


def test_a_step_without_a_saved_one_has_no_reset(view):
    row = view._rows["02_pages"]
    row.set_open(True)
    assert row._reset_btn.isHidden() and row._mod_lbl.isHidden()


def test_the_saved_pipeline_is_found_by_its_name(tmp_path):
    from aglaia.gui.step_defaults import default_steps
    (tmp_path / "bad.yaml").write_text("name: [", encoding="utf-8")
    (tmp_path / "x.yaml").write_text(
        "name: mine\npipeline:\n"
        "- {processor: SkewFinder, options: {max_angle: 5}}\n"
        "- {processor: SkewFinder, options: {max_angle: 9}}\n", encoding="utf-8")
    doc = {"name": "mine", "pipeline": [
        {"processor": "SkewFinder"}, {"name": "new", "processor": "Binarizer"},
        {"processor": "SkewFinder"}]}
    a, b, c = default_steps(doc, [tmp_path])
    assert (a["options"]["max_angle"], b, c["options"]["max_angle"]) == (5, None, 9)
    assert default_steps({**doc, "name": "other"}, [tmp_path]) == [None] * 3
