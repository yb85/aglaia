"""#244: the OpenAI-compatible engine is set up through the generic plugin
settings dialog, opened from its OCR card."""
import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QPushButton


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("AGLAIA_APP_DATA_DIR", str(tmp_path))
    return QApplication.instance() or QApplication([])


def test_dialog_saves_settings_that_make_the_engine_available(app):
    from aglaia.gui.PluginsTab import PluginSettingsDialog
    from aglaia.workers.ocr.openai_endpoint import OpenAiEndpointOcr

    eng = OpenAiEndpointOcr()
    assert not eng.available
    dlg = PluginSettingsDialog(eng)
    _f, url_box, _s = dlg._widgets["base_url"]
    _f, model_box, _s = dlg._widgets["model"]
    _f, key_box, is_secret = dlg._widgets["api_key"]
    assert isinstance(url_box, QLineEdit) and is_secret
    url_box.setText("http://localhost:8000/v1")
    model_box.setText("zai-org/GLM-OCR")
    key_box.setText("sk-abc")
    dlg._on_save()

    fresh = OpenAiEndpointOcr()
    assert fresh.available
    assert fresh.setting("model") == "zai-org/GLM-OCR"
    assert fresh.secret("api_key") == "sk-abc"
    assert fresh.ctx.config.get("api_key") is None  # the key is not in the config


def test_ocr_card_offers_settings_and_says_not_set_up(app):
    from aglaia.gui.sidebar.tabs.OcrTab import OcrTab

    tab = OcrTab()
    assert "openai" in tab.engine_group.keys()
    card = tab.engine_group._cards["openai"]
    texts = [w.text() for cls in (QLabel, QPushButton)
             for w in card.frame.findChildren(cls)]
    assert "Not set up" in texts and "Settings…" in texts
    assert not any("(missing)" in t for t in texts)
