""""Set" on a step card changes the pipeline of this project (#376)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
import yaml

from aglaia.gui.MainWindow import MainWindow, _pipeline_rows

DOC = """\
name: t
pipeline:
- {name: skew, processor: SkewFinder, options: {max_angle: 5}}
- {name: Two pages, processor: PageDetector}
"""


def _window(tmp_path, *, idle=True, editor=None):
    path = tmp_path / "session.yaml"
    path.write_text(DOC)
    w = SimpleNamespace(
        applied=[], toasts=[], pipeline_yaml_path=path, tr=lambda s: s,
        pipeline_steps=_pipeline_rows(yaml.safe_load(DOC))[0],
        tabs=SimpleNamespace(setCurrentWidget=lambda _w: None),
        _pipeline_editor_tab=editor, _pipeline_idle_callback=lambda: idle)
    w.toast = w.toasts.append
    w._on_pipeline_tab_apply = lambda text, redo: w.applied.append(
        (yaml.safe_load(text), redo))
    return w


def test_the_rows_have_the_names_of_the_chain(monkeypatch):
    monkeypatch.delenv("AGLAIA_NO_REPLAY", raising=False)
    names, steps = _pipeline_rows(yaml.safe_load(DOC))
    assert names == ["01_skew", "02_two_pages", "03_replay"]
    assert steps[-1] == {"processor": "Replay"}
    assert _pipeline_rows({**yaml.safe_load(DOC), "replay": False})[0] == names[:2]
    assert _pipeline_rows(None) == ([], [])


def test_set_changes_one_step_and_keeps_the_rest(tmp_path):
    w = _window(tmp_path)
    MainWindow._on_step_options_set(w, "02_two_pages", {"max_pages": 1}, True)
    (doc, redo), = w.applied
    assert redo and doc["pipeline"][1]["options"] == {"max_pages": 1}
    assert doc["pipeline"][0] == yaml.safe_load(DOC)["pipeline"][0]


@pytest.mark.parametrize("state", [{"idle": False}, {"editor": object()}])
def test_set_waits_for_the_pages_and_for_the_editor(tmp_path, state):
    w = _window(tmp_path, **state)
    MainWindow._on_step_options_set(w, "01_skew", {"max_angle": 9}, False)
    assert not w.applied and len(w.toasts) == 1
