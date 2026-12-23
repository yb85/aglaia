# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""The user's copies of the shipped pipelines after an upgrade (#368)."""
import json
import os
import subprocess
import sys

import pytest

from aglaia import app_data
from aglaia.app_data import pipeline_copies as pc

NAME = "book.yaml"
V1, V2 = b"name: book\npipeline: []\n", b"name: book\nreplay: true\npipeline: []\n"
MINE = b"name: book\nreplay: false\npipeline: []\n"


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    """An app that shipped V1, then V2; the user's folder is empty."""
    bundled, data = tmp_path / "bundled", tmp_path / "data"
    bundled.mkdir()
    (bundled / NAME).write_bytes(V2)
    hashes = tmp_path / "hashes.json"
    hashes.write_text(json.dumps({NAME: [pc.content_hash(V1), pc.content_hash(V2)]}))
    monkeypatch.setattr(pc, "HASHES_FILE", hashes)
    monkeypatch.setattr(app_data, "_BUNDLED_PIPELINES", bundled)
    monkeypatch.setenv("AGLAIA_APP_DATA_DIR", str(data))
    user = data / "pipelines"
    user.mkdir(parents=True)
    return bundled, user


def test_every_shipped_pipeline_is_in_the_hash_list():
    known = pc.shipped_hashes()
    missing = [p.name for p in app_data.bundled_pipelines_dir().glob("*.yaml")
               if pc.content_hash(p.read_bytes()) not in known.get(p.name, ())]
    assert not missing, (
        f"{missing} changed: run `uv run python scripts/update_pipeline_hashes.py`"
        " and commit aglaia/config/pipelines_shipped.json. Without it, a later"
        " version of the app takes this one for a change by the user.")


def test_a_missing_copy_is_created(dirs):
    _, user = dirs
    app_data.seed_pipelines()
    assert (user / NAME).read_bytes() == V2


@pytest.mark.parametrize("old", [V1, V1.replace(b"\n", b"\r\n")],
                         ids=["lf", "crlf"])
def test_an_unchanged_copy_becomes_the_shipped_version(dirs, old):
    _, user = dirs
    (user / NAME).write_bytes(old)
    app_data.seed_pipelines()
    assert (user / NAME).read_bytes() == V2
    assert pc.newer_shipped(user / NAME) is None


def test_a_changed_copy_is_kept_and_reported(dirs):
    _, user = dirs
    (user / NAME).write_bytes(MINE)
    app_data.seed_pipelines()
    assert (user / NAME).read_bytes() == MINE
    assert pc.newer_shipped(user / NAME) == "maybe"


def test_the_report_waits_for_a_newer_version(dirs):
    """A copy changed from the current version has nothing newer to offer."""
    bundled, user = dirs
    app_data.seed_pipelines()
    (user / NAME).write_bytes(MINE)
    app_data.seed_pipelines()
    assert pc.newer_shipped(user / NAME) is None

    v3 = V2 + b"# v3\nmargin: 1\n"
    (bundled / NAME).write_bytes(v3)
    known = pc.shipped_hashes()
    known[NAME].append(pc.content_hash(v3))
    pc.HASHES_FILE.write_text(json.dumps(known))
    app_data.seed_pipelines()
    assert (user / NAME).read_bytes() == MINE
    assert pc.newer_shipped(user / NAME) == "newer"


def test_an_older_app_leaves_a_newer_copy_alone(dirs):
    _, user = dirs
    v3 = V2 + b"margin: 1\n"
    (user / NAME).write_bytes(v3)
    (user / ".shipped.json").write_text(json.dumps({NAME: pc.content_hash(v3)}))
    app_data.seed_pipelines()
    assert (user / NAME).read_bytes() == v3
    assert pc.newer_shipped(user / NAME) is None


def test_a_copy_saved_without_a_change_is_not_reported(dirs):
    """The editor writes the same settings with other bytes."""
    _, user = dirs
    (user / NAME).write_bytes(b"replay: true\nname: book\npipeline: []\n")
    assert pc.newer_shipped(user / NAME) is None


def test_force_restores_the_shipped_version(dirs):
    _, user = dirs
    (user / NAME).write_bytes(MINE)
    app_data.seed_pipelines(force=True)
    assert (user / NAME).read_bytes() == V2


def test_the_users_own_files_are_left_alone(dirs):
    """Among them: the copy of a pipeline that is no longer shipped."""
    _, user = dirs
    (user / "retired.yaml").write_bytes(V1)
    app_data.seed_pipelines(force=True)
    assert (user / "retired.yaml").read_bytes() == V1
    assert pc.newer_shipped(user / "retired.yaml") is None


def test_no_copy_is_replaced_without_the_hash_list(dirs):
    _, user = dirs
    pc.HASHES_FILE.unlink()
    (user / NAME).write_bytes(V1)
    app_data.seed_pipelines()
    assert (user / NAME).read_bytes() == V1


@pytest.mark.skipif(os.name == "nt", reason="symbolic links need a privilege")
def test_a_symbolic_link_is_not_followed(dirs, tmp_path):
    _, user = dirs
    elsewhere = tmp_path / "elsewhere.yaml"
    elsewhere.write_bytes(V1)
    (user / NAME).symlink_to(elsewhere)
    app_data.seed_pipelines()
    assert (user / NAME).is_symlink() and elsewhere.read_bytes() == V1


def test_processes_that_start_together(tmp_path):
    """Real pipelines, real processes: whole files, no temporary file left."""
    env = {**os.environ, "AGLAIA_APP_DATA_DIR": str(tmp_path)}
    code = "from aglaia.app_data import seed_pipelines; seed_pipelines(force=True)"
    procs = [subprocess.Popen([sys.executable, "-c", code], env=env)
             for _ in range(6)]
    assert [p.wait(60) for p in procs] == [0] * 6
    bundled = {p.name: p.read_bytes()
               for p in app_data.bundled_pipelines_dir().glob("*.yaml")}
    found = {p.name: p.read_bytes() for p in (tmp_path / "pipelines").iterdir()}
    assert json.loads(found.pop(".shipped.json")).keys() == bundled.keys()
    assert found == bundled


def test_the_list_command_names_a_kept_copy(dirs, capsys):
    from aglaia.workers.cli import CliConfig, run_list_commands
    _, user = dirs
    (user / NAME).write_bytes(MINE)
    run_list_commands(CliConfig(list_pipelines=True))
    out = capsys.readouterr().out
    assert "changed by you" in out and str(user) in out
