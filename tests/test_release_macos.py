"""scripts/release_macos.sh (#365), with every tool of the Mac replaced by a
stub: which steps run, in which order, and when nothing may be uploaded."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

if sys.platform == "win32":
    pytest.skip("a bash script for macOS", allow_module_level=True)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/release_macos.sh"
MAC = ["Aglaia-1.2.3.dmg", "Aglaia-macos-arm64.dmg", "SHA256SUMS.txt"]
OTHERS = ["Aglaia-windows-x64-setup.exe", "Aglaia-windows-x64.zip",
          "SHA256SUMS-windows.txt", "Aglaia-x86_64.AppImage", "SHA256SUMS-linux.txt"]

STUBS = {
    "uname": "echo Darwin arm64",
    "uv": """case "$*" in
  *pytest*)
    case "$AGLAIA_APP_DATA_DIR" in */build/*) ;; *) exit 8 ;; esac
    exit "${TESTS_EXIT:-0}" ;;
  *pyinstaller*)
    [ -z "$AGLAIA_SIGN_IDENTITY" ] || exit 9
    mkdir -p dist/Aglaia.app/Contents/MacOS
    printf '#!/bin/sh\\necho "check-bundle" >> "$LOG"\\n' > dist/Aglaia.app/Contents/MacOS/Aglaia
    chmod +x dist/Aglaia.app/Contents/MacOS/Aglaia ;;
esac""",
    "otool": 'echo "    minos ${MINOS:-15.0}"',
    "shasum": 'if [ "$3" = -c ]; then exit 0; fi; echo "abc123  $3"',
    "gh": """case "$1 $2" in
  "api "*) git rev-parse HEAD ;;
  "release view")
    [ -f "$ASSETS" ] || { echo "release not found" >&2; exit 1; }
    cat "$ASSETS" ;;
  "release create") touch "$ASSETS" ;;
  "release upload") shift 3; for f; do case "$f" in dist/*) basename "$f" >> "$ASSETS" ;; esac; done ;;
esac""",
    "sign_and_notarize.sh": "",
    "build_dmg.sh": "echo dmg > dist/Aglaia-1.2.3.dmg",
    **dict.fromkeys(["xcrun", "codesign", "hdiutil", "osascript", "cargo"], ""),
}


class Mac:
    def __init__(self, tmp: Path):
        self.repo, self.log, self.assets = tmp / "repo", tmp / "log", tmp / "assets"
        bin_ = tmp / "bin"
        (self.repo / "scripts").mkdir(parents=True)
        bin_.mkdir()
        shutil.copy(SCRIPT, self.repo / "scripts")
        for name, body in STUBS.items():
            path = (self.repo / "scripts" if name.endswith(".sh") else bin_) / name
            path.write_text(f'#!/bin/bash\necho "{name} $*" >> "$LOG"\n{body}\n')
            path.chmod(0o755)
        (self.repo / ".gitignore").write_text("dist/\nbuild/\n")
        self.env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "LOG": str(self.log),
                    "ASSETS": str(self.assets), "AGLAIA_SIGN_IDENTITY": "test"}
        for cmd in (["init", "-q"], ["add", "-A"],
                    ["-c", "user.name=t", "-c", "user.email=t@example.com",
                     "-c", "commit.gpgsign=false", "commit", "-qm", "x"],
                    ["-c", "tag.gpgsign=false", "tag", "v1.2.3"]):
            subprocess.run(["git", *cmd], cwd=self.repo, check=True)

    def run(self, *args: str, answer: str | None = None, **env: str) -> tuple[int, str]:
        cmd = ["bash", "scripts/release_macos.sh", *args]
        if answer is None:
            p = subprocess.run(cmd, check=False, cwd=self.repo, text=True, env={**self.env, **env},
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=60)
            return p.returncode, p.stdout
        master, slave = os.openpty()   # the confirmation is asked on a terminal only
        try:
            os.write(master, (answer + "\n").encode())
            p = subprocess.run(cmd, check=False, cwd=self.repo, text=True, env={**self.env, **env},
                               stdin=slave, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=60)
        finally:
            os.close(master)
            os.close(slave)
        return p.returncode, p.stdout

    def calls(self) -> str:
        return self.log.read_text() if self.log.exists() else ""


@pytest.fixture()
def mac(tmp_path):
    return Mac(tmp_path)


def test_builds_in_order_and_uploads_once_confirmed(mac):
    mac.assets.write_text("\n".join(OTHERS) + "\n")
    code, out = mac.run("v1.2.3", answer="v1.2.3")
    assert code == 0, out
    steps = ["uv sync", "uv run pytest", "uv run pyinstaller", "check-bundle", "otool",
             "sign_and_notarize.sh", "build_dmg.sh", "gh release upload"]
    found = [mac.calls().index(s) for s in steps]
    assert found == sorted(found)
    assert 'sha256 "abc123"' in out
    assert "✓ complete" in out


@pytest.mark.parametrize("answer", [None, "", "y"])
def test_nothing_is_uploaded_without_the_confirmation(mac, answer):
    code, out = mac.run("v1.2.3", answer=answer)
    assert code != 0 and "nothing uploaded" in out
    assert "build_dmg.sh" in mac.calls()
    assert "gh release upload" not in mac.calls()
    assert "gh release create" not in mac.calls()


def test_upload_alone_takes_the_files_already_built(mac):
    mac.run("v1.2.3")
    before = mac.calls().count("uv ")
    code, out = mac.run("--upload", "v1.2.3", answer="v1.2.3")
    assert "gh release upload v1.2.3" in mac.calls(), out
    assert mac.calls().count("uv ") == before
    # Windows and Linux are not there: the release is not complete.
    assert code != 0 and "MISSING  Aglaia-x86_64.AppImage" in out


def test_does_not_replace_a_published_file_unless_told(mac):
    mac.assets.write_text("\n".join(MAC + OTHERS) + "\n")
    code, out = mac.run("v1.2.3", answer="v1.2.3")
    assert code != 0 and "already on the release page" in out
    assert "uv " not in mac.calls()
    code, out = mac.run("--replace", "v1.2.3", answer="v1.2.3")
    assert code == 0, out
    assert "gh release upload v1.2.3 --clobber" in mac.calls()


@pytest.mark.parametrize("env, last, never", [
    ({"TESTS_EXIT": "1"}, "uv run pytest", "pyinstaller"),
    ({"MINOS": "26.0"}, "otool", "sign_and_notarize.sh"),
])
def test_stops_at_the_first_failure(mac, env, last, never):
    code, _ = mac.run("v1.2.3", answer="v1.2.3", **env)
    assert code != 0
    assert last in mac.calls() and never not in mac.calls()


def test_refuses_a_checkout_that_is_not_the_tag(mac):
    (mac.repo / "stray.py").touch()
    code, out = mac.run("v1.2.3")
    assert code != 0 and "not clean" in out
    (mac.repo / "stray.py").unlink()
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c",
                    "commit.gpgsign=false", "commit", "-q", "--allow-empty", "-m", "y"],
                   cwd=mac.repo, check=True)
    code, out = mac.run("v1.2.3")
    assert code != 0 and "not on v1.2.3" in out
    assert "uv " not in mac.calls()


def test_check_sees_a_missing_dmg(mac):
    mac.assets.write_text("\n".join(OTHERS) + "\n")
    code, out = mac.run("--check", "v1.2.3")
    assert code != 0 and "MISSING  Aglaia-1.2.3.dmg" in out
    assert "--latest" not in out


def test_dry_run_changes_nothing(mac):
    code, out = mac.run("--dry-run", "v1.2.3")
    assert code == 0 and "+ gh release upload" in out
    assert "uv " not in mac.calls() and "gh release upload" not in mac.calls()


# ── the script and the workflow say the same thing ────────────────────

def test_same_build_as_the_job_kept_in_the_workflow():
    jobs = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text("utf-8"))["jobs"]
    build, script = jobs["build"], SCRIPT.read_text("utf-8")
    sync = next(s["run"] for s in build["steps"] if "uv sync" in s.get("run", ""))
    script_sync = script[script.index("run uv sync"):script.index('step "Tests"')]
    assert set(re.findall(r"--extra (\S+)", script_sync)) == set(re.findall(r"--extra (\S+)", sync))
    target = build["env"]["MACOSX_DEPLOYMENT_TARGET"]
    assert f"MACOSX_DEPLOYMENT_TARGET={target} " in script


def test_the_check_knows_every_published_file():
    jobs = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text("utf-8"))["jobs"]
    published = {Path(line).name for job in jobs.values() for s in job["steps"]
                 if s.get("uses", "").startswith("softprops/")
                 for line in s["with"]["files"].split()}
    # `Aglaia-*.dmg` covers the versioned name and the stable one.
    assert published == {"Aglaia-*.dmg", "SHA256SUMS.txt", *OTHERS}
    script = SCRIPT.read_text("utf-8")
    assert all(name in script for name in OTHERS)


def test_a_tag_starts_no_macos_build():
    jobs = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text("utf-8"))["jobs"]
    on_tag = {name: job["runs-on"] for name, job in jobs.items() if "'push'" in job["if"]}
    assert on_tag == {"build-windows": "windows-latest", "build-linux": "ubuntu-22.04"}
