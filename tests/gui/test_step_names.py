"""Plain names of the processing blocks (#337): what the GUI shows, while
files keep the technical ones."""
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

from aglaia.app_data.modes import MODES  # noqa: E402
from aglaia.gui import step_names as sn  # noqa: E402
from aglaia.processors import registry  # noqa: E402

I18N = Path(sn.__file__).parents[1] / "i18n"


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def picker(app, monkeypatch, tmp_path):
    monkeypatch.setenv("AGLAIA_APP_DATA_DIR", str(tmp_path / "appdata"))
    from aglaia.app_data import seed_pipelines
    from aglaia.gui.ModePicker import ModePickerPanel
    seed_pipelines()
    w = ModePickerPanel()
    yield w
    w.deleteLater()


def _built_in():
    return [c for c in registry.processor_classes().values()
            if c.__module__.startswith("aglaia.processors.")]


def test_every_built_in_block_has_its_own_name():
    names = {c.__name__: c.LABEL for c in _built_in()}
    assert all(names.values()), names
    assert len(set(names.values())) == len(names)


@pytest.mark.parametrize("locale", ["fr_FR", "zh_CN"])
def test_names_are_translated(locale):
    done = {(c.findtext("name"), m.findtext("source"))
            for c in ET.parse(I18N / f"aglaia_{locale}.ts").findall("context")
            for m in c.findall("message")
            if m.findtext("translation")
            and m.find("translation").get("type") is None}
    want = {("ProcessingBlock", t) for c in _built_in()
            for t in (c.LABEL, c.SUMMARY)}
    want |= {("ProcessingBlock", t) for pair in sn._EXTRA.values()
             for t in pair if t}
    want |= {("PipelineMode", t) for m in MODES
             for t in (m.name, m.description, m.note) if t}
    assert not want - done


def test_a_block_without_a_name_shows_its_class(monkeypatch):
    info = registry.get_processor("SkewFinder")
    monkeypatch.setattr(info.processor_cls, "LABEL", "")
    assert sn.block_name("SkewFinder") == "SkewFinder"
    assert sn.block_name("NotInstalled") == "NotInstalled"


def test_a_step_keeps_the_name_the_user_gave_it():
    title = sn.step_title
    assert title({"name": "pages_deskew", "processor": "SkewFinder"}) == "Straighten"
    assert title({"name": "SkewFinder", "processor": "SkewFinder"}) == "Straighten"
    assert title({"processor": "SkewFinder"}) == "Straighten"
    assert title({"name": "my turn", "processor": "SkewFinder"}) == "my turn"
    # a shipped name on another block is the user's
    assert title({"name": "pages_deskew", "processor": "Binarizer"}) == "pages_deskew"


def test_stored_steps_and_preview_frames():
    assert sn.stored_step_title("03_pages_2ppf") == "03 Find pages"
    assert sn.stored_step_title("02_skewfinder") == "02 Straighten"
    assert sn.stored_step_title("09_replay") == "09 Sharp final image"
    assert sn.stored_step_title("02_my_turn") == "02 my_turn"
    assert sn.stored_step_title("raw") == "Original photo"
    assert sn.frame_title("07_PageRectifier · A ★") == "07 Flatten page · A ★"
    assert sn.frame_title("00_source") == "00 Original photo"


def test_the_new_project_picker_speaks_plainly(picker):
    text = " ".join(w.text() for w in picker.findChildren(QLabel)
                    if not picker._steps.isAncestorOf(w))
    assert "What are you scanning?" in text
    assert "_" not in text and "Rectifier" not in text and "dpi" not in text
    assert picker._steps.isHidden()
    picker._details_btn.click()
    assert not picker._steps.isHidden()


def test_the_older_method_is_behind_more(picker):
    card = picker._cards["book_curved_x2"]
    assert card.isHidden() and not picker._more_card.isHidden()
    picker._select("book_curved_x2")
    assert not card.isHidden() and picker._more_card.isHidden()
    assert "book_curved_x2" in picker.current_yaml()


def test_the_editor_writes_technical_names(app):
    from aglaia.gui.PipelineEditorWidget import PipelineEditorWidget
    w = PipelineEditorWidget(
        "name: t\npipeline:\n- name: pages_deskew\n  processor: SkewFinder\n")
    item = w._steps_list.item(0)
    assert item.text() == "Straighten"
    w._on_step_renamed(item)  # the name field opened and closed
    assert w.to_doc()["pipeline"][0]["name"] == "pages_deskew"
    item.setText("my turn")
    step = w.to_doc()["pipeline"][0]
    assert (step["name"], step["processor"]) == ("my turn", "SkewFinder")
    w._add_step("Binarizer")
    assert w._steps_list.item(1).text() == "Black & white"
    assert w.to_doc()["pipeline"][1]["processor"] == "Binarizer"
    w.deleteLater()
