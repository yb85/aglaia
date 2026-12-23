"""The pipeline editor writes the file that is open (#375)."""
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from aglaia.gui import PipelineEditorWidget as pew  # noqa: E402

DOC = "name: {}\npipeline: []\nreplay: true\n"


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def folder(monkeypatch, tmp_path):
    monkeypatch.setattr(pew, "PIPELINES_DIR", tmp_path)
    monkeypatch.setattr(QMessageBox, "question", _never)
    return tmp_path


def _never(*_a, **_k):
    raise AssertionError("asked for nothing to replace")


def _answer(monkeypatch, button):
    asked = []
    monkeypatch.setattr(QMessageBox, "question",
                        lambda _p, _t, text, *a: asked.append(text) or button)
    return asked


def _files(folder):
    return sorted(p.name for p in folder.iterdir())


def test_update_writes_the_file_with_an_underscore(app, folder):
    f = folder / "my_book_x2.yaml"
    f.write_text(DOC.format("my_book_x2"))
    editor = pew.PipelineEditorWidget(f.read_text())
    editor._on_replay_toggled(False)
    editor.save_current()
    assert _files(folder) == ["my_book_x2.yaml"]
    assert pew.parse_yaml(f.read_text())["replay"] is False


def test_update_leaves_the_second_file_of_the_old_defect(app, folder):
    f, second = folder / "my_book.yaml", folder / "my-book.yaml"
    f.write_text(DOC.format("my_book"))
    second.write_text(DOC.format("my_book") + "# mine\n")
    editor = pew.PipelineEditorWidget(DOC.format("my_book"))
    editor._on_replay_toggled(False)
    editor.save_current()
    assert "# mine" in second.read_text()
    assert pew.parse_yaml(f.read_text())["replay"] is False


def test_update_writes_the_open_file_whatever_its_file_name(app, folder):
    f = folder / "other.yaml"
    f.write_text(DOC.format("A Name"))
    editor = pew.PipelineEditorWidget(DOC.format("x"))
    editor._on_saved_selected(str(f))
    editor.save_current()
    assert _files(folder) == ["other.yaml"]


def test_a_new_name_makes_a_safe_file_and_updates_it_again(app, folder):
    editor = pew.PipelineEditorWidget(DOC.format("x"))
    assert editor.save_under("../Été: my/book_1")
    (name,) = _files(folder)
    assert name == "ete-my-book-1.yaml"
    editor.save_current()
    assert _files(folder) == [name]


@pytest.mark.parametrize("yes", [True, False])
def test_save_as_asks_before_it_replaces(app, folder, monkeypatch, yes):
    f = folder / "my_book.yaml"
    f.write_text("name: my_book\npipeline: []\n# mine\n")
    b = QMessageBox.StandardButton
    asked = _answer(monkeypatch, b.Yes if yes else b.No)
    editor = pew.PipelineEditorWidget(DOC.format("x"))
    assert editor.save_under("my_book") is yes
    assert len(asked) == 1 and "my_book.yaml" in asked[0]
    assert ("# mine" in f.read_text()) is not yes
    assert editor.to_doc()["name"] == ("my_book" if yes else "x")


def test_update_asks_before_it_replaces_another_pipeline(app, folder, monkeypatch):
    f = folder / "my-book.yaml"
    f.write_text("name: my book\npipeline: []\n# mine\n")
    asked = _answer(monkeypatch, QMessageBox.StandardButton.No)
    pew.PipelineEditorWidget(DOC.format("my_book")).save_current()
    assert asked and "# mine" in f.read_text()
