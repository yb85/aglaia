"""The release workflow and the files it packages (#357, #364, #365)."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RELEASE = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8"))


def test_no_publish_step_adds_the_notes_again():
    steps = [s for job in RELEASE["jobs"].values() for s in job["steps"]
             if s.get("uses", "").startswith("softprops/action-gh-release@")]
    assert len(steps) == 3
    assert not any("generate_release_notes" in s["with"] for s in steps)
