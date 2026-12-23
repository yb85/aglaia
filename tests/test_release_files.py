"""The release workflow and the files it packages (#357, #364, #365)."""

import configparser
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RELEASE = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8"))


def test_no_publish_step_adds_the_notes_again():
    steps = [s for job in RELEASE["jobs"].values() for s in job["steps"]
             if s.get("uses", "").startswith("softprops/action-gh-release@")]
    assert len(steps) == 3
    assert not any("generate_release_notes" in s["with"] for s in steps)


def test_linux_metadata_matches_the_desktop_file():
    app = ET.parse(ROOT / "packaging/cc.bibli.aglaia.appdata.xml").getroot()
    (desktop,) = (ROOT / "packaging").glob("*.desktop")
    # appimagetool looks for <name of the .desktop>.appdata.xml.
    assert app.findtext("id") == desktop.stem
    assert app.findtext("launchable") == desktop.name
    entry = configparser.ConfigParser(interpolation=None)
    entry.read(desktop, encoding="utf-8")
    assert entry["Desktop Entry"]["Categories"] == "Graphics;Scanning;"   # one main category


def test_linux_metadata_lists_the_current_version():
    app = ET.parse(ROOT / "packaging/cc.bibli.aglaia.appdata.xml").getroot()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    newest = app.find("releases/release")
    assert newest is not None and newest.get("version") == project["version"]
