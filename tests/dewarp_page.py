# Aglaïa — book scanner
# Copyright (c) 2026 Yann Barbotin <aglaia@bibli.cc>
# https://aglaia.bibli.cc
# SPDX-License-Identifier: LicenseRef-PolyForm-Shield-1.0.0
# Source-available under the PolyForm Shield License 1.0.0; any use except
# building a competing product. See LICENSE or https://polyformproject.org/licenses/shield/1.0.0/

"""A small synthetic curled page at the INPUT of the dewarp, for the manual
curl tests: the geometry harness's camera (`scripts/geometry_harness.py`)
photographs it, and the shipped pipeline's steps up to the keystone run on it
in-process. About half a second, once per session."""

from __future__ import annotations

import copy
import functools
import importlib.util
import sys
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "geometry_harness.py"


def harness():
    gh = sys.modules.get("geometry_harness")
    if gh is None:
        spec = importlib.util.spec_from_file_location("geometry_harness", _PATH)
        gh = importlib.util.module_from_spec(spec)
        sys.modules["geometry_harness"] = gh
        spec.loader.exec_module(gh)
    return gh


@functools.cache
def _built(binding: str):
    gh = harness()
    sc = gh.Scene("manual_curl", lift_mm=14, pitch_deg=4, yaw_deg=2,
                  binding=binding, page_w=100.0, page_h=150.0, dpi=150.0,
                  font_pt=10.0,
                  offset_mm=(50.0, 0.0) if binding == "left" else (-50.0, 0.0))
    rend = gh.render(sc)
    steps = gh.pipeline_steps()
    buf, _ = gh.run_steps(rend.image, rend.dpi, sc.page_side, steps,
                          names=("pages_bw", "pages_deskew", "pages_trap"))
    for k in ("replay_kind", "replay_params"):
        buf.meta.pop(k, None)
    step = next(s for s in steps if s.get("processor") == "PageDewarper")
    return buf, step


def dewarp_input(binding: str = "left", *, page_side: bool = True,
                 overrides: dict | None = None):
    """A fresh copy of the dewarp's input buffer. `page_side=False` makes it
    a single-page capture (no binding side upstream); `overrides` is the
    page's `manual_overrides` payload."""
    buf, _ = _built(binding)
    buf = copy.deepcopy(buf)
    if not page_side:
        buf.meta.pop("page_side", None)
    if overrides:
        buf.meta["manual_overrides"] = dict(overrides)
    return buf


def dewarper(**options):
    """The shipped pipeline's PageDewarper, built as the chain builds it."""
    _, step = _built("left")
    step = copy.deepcopy(step)
    step.setdefault("options", {}).update(options)
    return harness().build_processor(step)


def dewarp_project(path: str, *, overrides: dict | None = None) -> dict:
    """A project at `path` holding the synthetic page as two nodes — the
    keystone output and the dewarp of it — under the shipped pipeline, as a
    run would have stored them. Returns their ids."""
    from aglaia.assets import config_path
    from aglaia.storage.db import open_db
    from aglaia.storage.persister import encode_image
    from aglaia.storage.repo import (
        ImageRepo,
        ManualOverrideRepo,
        NodeRepo,
        PipelineRepo,
        ProjectRepo,
        ScanRepo,
    )

    yaml_text = Path(config_path("pipelines", "book_curved_x2.yaml")).read_text()
    gh = harness()
    names = [s.get("name") for s in gh.pipeline_steps()]
    trap_i, dew_i = names.index("pages_trap") + 1, names.index("pages_dewarp") + 1
    src = dewarp_input()
    out = dewarper().run(dewarp_input(overrides=overrides))
    conn = open_db(path)
    ProjectRepo(conn).init("T", "t")
    pid = PipelineRepo(conn).upsert(yaml_text, "book_curved_x2",
                                    step_count=len(names))
    sid = ScanRepo(conn).create("import", pid)
    ids = {"scan_id": sid}
    parent = None
    for idx, name, b in ((trap_i, "pages_trap", src),
                         (dew_i, "pages_dewarp", out)):
        blob, fmt, w, h = encode_image(b.buffer, b.type.name)
        iid = ImageRepo(conn).insert(blob, fmt, b.type.name, w, h, b.dpi)
        meta = {k: v for k, v in b.meta.items() if k != "manual_overrides"}
        parent = NodeRepo(conn).insert(
            scan_id=sid, parent_id=parent, pipeline_version_id=pid,
            step_idx=idx, step_name=f"{idx:02d}_{name}",
            processor_name=("TrapezoidalCorrection" if name == "pages_trap"
                            else "PageDewarper"),
            branch_label="A", depth=idx, filestem="p", image_id=iid,
            meta=meta)
        ids[name] = parent
    if overrides:
        ManualOverrideRepo(conn).set(sid, "A", overrides)
    conn.commit()
    conn.close()
    return ids
