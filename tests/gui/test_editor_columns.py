"""The pipeline editor: main parameters first, all of them on demand (#376)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from aglaia.gui.PipelineEditorWidget import PipelineEditorWidget, StepParamsForm
from aglaia.processors import registry


@pytest.fixture
def editor(monkeypatch):
    app = QApplication.instance() or QApplication([])  # noqa: F841 — keep it alive
    monkeypatch.setattr(StepParamsForm, "_show_all_pref", False)
    w = PipelineEditorWidget(
        "name: t\npipeline:\n- processor: SkewFinder\n- processor: PageDetector\n")
    yield w
    w.deleteLater()


def _shown(form):
    return [k for k, (cell, *_r) in form._cells.items() if cell.isVisibleTo(form)]


def test_only_the_main_parameters_until_all_are_asked_for(editor):
    editor.select_step(1)
    form = editor._params_form
    assert _shown(form) == list(registry.main_options("PageDetector"))
    form._all_switch.setChecked(True)
    assert len(_shown(form)) > 8
    editor.select_step(0)
    assert form._all_switch.isChecked()


def test_no_step_left_leaves_no_field(editor):
    editor.select_step(0)
    editor._remove_step()
    editor._remove_step()
    assert not editor._params_form._cells
    assert editor.to_doc()["pipeline"] == []


def test_no_switch_for_a_step_that_has_main_parameters_only(editor):
    form = editor._params_form
    editor._add_step("DPIfixer")
    assert form._all_switch.isHidden() and form._all_lbl.isHidden()
    editor.select_step(1)
    assert not form._all_switch.isHidden() and not form._all_lbl.isHidden()
