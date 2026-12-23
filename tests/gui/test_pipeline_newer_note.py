"""Where the user sees that the app has a newer version of a pipeline they
changed (#368)."""
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QLabel, QMessageBox  # noqa: E402

from aglaia.gui import PipelineEditorWidget as pew  # noqa: E402

NOTE = "A newer version may exist"
CHANGED = "name: Mine\npipeline: []\n"


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def user(monkeypatch, tmp_path):
    monkeypatch.setenv("AGLAIA_APP_DATA_DIR", str(tmp_path))
    from aglaia.app_data import seed_pipelines
    folder = tmp_path / "pipelines"
    folder.mkdir()
    (folder / pew.DEFAULT_PIPELINE_PATH.name).write_text(CHANGED)
    monkeypatch.setattr(pew, "PIPELINES_DIR", folder)
    monkeypatch.setattr(pew, "DEFAULT_PIPELINE_PATH",
                        folder / pew.DEFAULT_PIPELINE_PATH.name)
    return seed_pipelines()


def _notes(widget):
    return [lb for lb in widget.findChildren(QLabel) if NOTE in lb.text()]


def test_the_saved_pipelines_list_marks_the_changed_copy_only(app, user):
    view = pew._SavedPipelinesListView("")
    (note,) = _notes(view)
    assert pew.DEFAULT_PIPELINE_PATH.name in note.toolTip()


def test_the_new_project_page_marks_the_changed_copy_only(app, user):
    from aglaia.gui.ModePicker import ModePickerPanel
    panel = ModePickerPanel()
    assert len(_notes(panel)) == 1
    assert [k for k, c in panel._cards.items() if c.toolTip()] == ["book_curved_joint"]


def test_restore_defaults_reads_the_app_file(app, user, monkeypatch):
    """It read the user's copy, so a changed default was "restored" to itself."""
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: QMessageBox.StandardButton.Yes)
    editor = pew.PipelineEditorWidget(CHANGED)
    editor.restore_defaults()
    assert len(editor.to_doc()["pipeline"]) > 3
