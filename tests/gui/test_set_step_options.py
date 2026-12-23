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


def _window(tmp_path, *, idle=True):
    path = tmp_path / "session.yaml"
    path.write_text(DOC)
    w = SimpleNamespace(
        applied=[], toasts=[], pipeline_yaml_path=path, tr=lambda s: s,
        pipeline_steps=_pipeline_rows(yaml.safe_load(DOC))[0],
        _pipeline_idle_callback=lambda: idle)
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


def test_set_waits_for_the_pages_in_progress(tmp_path):
    w = _window(tmp_path, idle=False)
    MainWindow._on_step_options_set(w, "01_skew", {"max_angle": 9}, False)
    assert not w.applied and len(w.toasts) == 1


def test_the_cards_are_locked_while_the_editor_is_open():
    locks = []
    w = SimpleNamespace(_pipeline_tab=SimpleNamespace(
        timing_view=SimpleNamespace(set_locked=locks.append)))
    MainWindow._set_pipeline_editor_tab(w, object())
    MainWindow._set_pipeline_editor_tab(w, None)
    assert locks == [True, False] and w._pipeline_editor_tab is None
